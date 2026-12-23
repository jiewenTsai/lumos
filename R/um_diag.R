# 把只含自由元素的共變數放回全尺寸：固定的列與行是 0。idx 是自由元素在全尺寸裡的位置
um_embed_vcov <- function(V, idx, size) {
  if (is.null(V)) return(NULL)
  out <- matrix(0, size, size)
  out[idx, idx] <- V
  out
}

# 弱識別診斷：外層 Hessian（目標是負的對數邊際概似，參數在未受限尺度上）的特徵分解
# 不是正定時 lumos_fit 也會保留 H，所以沒有標準誤的擬合也能看。k 是要列出的最小特徵值個數
# 回傳：全部特徵值（由小到大）、條件數、每個最小方向的前幾個參數（載荷絕對值由大到小）
lumos_weak <- function(fit, k = 3L, top = 5L) {
  if (!inherits(fit, "lumos_fit")) stop("lumos: lumos_weak() needs an lumos_fit object", call. = FALSE)
  H <- fit$hessian
  if (is.null(H)) stop("lumos: lumos_weak() needs lumos_fit(se = TRUE)", call. = FALSE)
  if (!all(is.finite(H))) stop("lumos: the retained Hessian contains non-finite values", call. = FALSE)
  e <- eigen(0.5 * (H + t(H)), symmetric = TRUE)
  o <- order(e$values)
  val <- e$values[o]
  vec <- e$vectors[, o, drop = FALSE]
  nm <- rownames(H) %||% paste0("p", seq_len(nrow(H)))
  k <- min(as.integer(k), length(val))
  top <- as.integer(top)
  dirs <- lapply(seq_len(k), \(i) {
    v <- vec[, i]
    j <- order(-abs(v))[seq_len(min(top, length(v)))]
    data.frame(par = nm[j], loading = round(v[j], 3))
  })
  structure(list(values = val, condition = if (val[1L] > 0) max(val) / val[1L] else Inf, n_nonpositive = sum(val <= 0),
    directions = dirs, hessian_kind = fit$records$hessian %||% NA_character_,
    H_source = fit$records$H_source %||% NA_character_), class = "lumos_weak")
}

print.lumos_weak <- function(x, ...) {
  cat(sprintf("eigenvalues of the outer Hessian: %d, smallest %.3g, largest %.3g, condition %.3g, not above zero %d\n",
    length(x$values), x$values[1L], max(x$values), x$condition, x$n_nonpositive))
  for (i in seq_along(x$directions)) {
    cat(sprintf("direction %d (eigenvalue %.3g):\n", i, x$values[i]))
    print(x$directions[[i]], row.names = FALSE)
  }
  invisible(x)
}

# 剖面概似（Profile Likelihood）：固定單一外層參數元素在一組格點上，重新最佳化其餘自由參數
# 若 natural = TRUE 且模式帶 transform$to_unconstrained，grid 視為自然尺度；否則視為未受限尺度
# span = NULL：格點的半寬取 1.5 倍的 Wald 半寬（95% 時約 2.94 個 SE）。剖面比二次式寬時，剛好 2 個 SE 的格點碰不到門檻，區間會是 NA
lumos_profile <- function(fit, par, index = 1L, grid = NULL, n_points = 7L, span = NULL, level = 0.95,
                         natural = FALSE, maxit = 500L, threads = NULL) {
  if (!inherits(fit, "lumos_fit")) stop("lumos: lumos_profile() needs an lumos_fit object", call. = FALSE)
  if (!identical(fit$spec$embedding, "solved") || !identical(fit$spec$objective, "mml")) {
    stop("lumos: lumos_profile() is available with solved embeddings and objective = \"mml\" only", call. = FALSE)
  }
  psi <- fit$spec$psi
  th <- setdiff(names(fit$par), psi)
  # "b[2]"（summary() 與 coef() 印出來的寫法）等於 par = "b", index = 2
  if (is.character(par) && length(par) == 1L && !(par %in% th) && grepl("^.+\\[[0-9]+\\]$", par)) {
    index <- as.integer(sub("^.+\\[([0-9]+)\\]$", "\\1", par))
    par <- sub("\\[[0-9]+\\]$", "", par)
  }
  label_in <- NULL
  # "a[item08]"：元素用標籤命名時（因子當索引，或 coords），照名稱找到它是第幾個
  if (is.character(par) && length(par) == 1L && !(par %in% th) && grepl("^[^\\[]+\\[.+\\]$", par)) {
    nm_all <- fit$spec$module$transform$names %||% character()
    base <- sub("\\[.*$", "", par)
    sib <- nm_all[startsWith(nm_all, paste0(base, "["))]
    if (base %in% th && par %in% sib && length(sib) == fit$par[[base]]$numel()) {
      index <- match(par, sib)
      label_in <- par
      par <- base
    }
  }
  if (!is.character(par) || length(par) != 1L || !(par %in% th)) {
    stop(sprintf("lumos: `par` must name an outer parameter in the fit (one of %s)", paste(th, collapse = ", ")), call. = FALSE)
  }
  index <- as.integer(index)
  k_par <- fit$par[[par]]$numel()
  if (is.na(index) || index < 1L || index > k_par) {
    stop(sprintf("lumos: `index` for `%s` must be between 1 and %d", par, k_par), call. = FALSE)
  }
  if (!is.finite(level) || level <= 0 || level >= 1) stop("lumos: `level` must be in (0, 1)", call. = FALSE)

  x_mle <- lumos_pack(fit$par[th])
  at_par <- 0L
  for (nm in th) {
    if (identical(nm, par)) break
    at_par <- at_par + fit$par[[nm]]$numel()
  }
  pos_u <- at_par + index
  est_u <- x_mle[pos_u]
  md <- fit$spec$module
  tr <- um_tr(md)
  has_meta <- is.function(tr$to_unconstrained)
  if (is.null(grid)) {
    if (is.null(fit$vcov)) stop("lumos: `grid` is required when `fit` has no vcov", call. = FALSE)
    se_u <- sqrt(fit$vcov[pos_u, pos_u])
    if (!is.finite(se_u) || se_u <= 0) stop("lumos: selected parameter has non-positive SE; supply `grid` explicitly", call. = FALSE)
    n_points <- max(3L, as.integer(n_points))
    span <- span %||% (1.5 * stats::qnorm(0.5 + level / 2))
    if (!is.numeric(span) || length(span) != 1L || !is.finite(span) || span <= 0) stop("lumos: `span` must be a positive number", call. = FALSE)
    u_grid <- seq(est_u - span * se_u, est_u + span * se_u, length.out = n_points)
  } else {
    g_in <- as.numeric(grid)
    if (length(g_in) == 0L || any(!is.finite(g_in))) stop("lumos: `grid` must be finite numeric values", call. = FALSE)
    if (isTRUE(natural) && has_meta) {
      u_grid <- vapply(g_in, \(val) {
        tmp <- rep(NA_real_, k_par)
        tmp[index] <- val
        tr$to_unconstrained(stats::setNames(list(tmp), par))[[par]][index]
      }, numeric(1))
    } else {
      u_grid <- g_in
    }
  }
  # 格點夾在參數界限內（identity 尺度、有界的參數：[lo + 1e-7, hi - 1e-7]），避免跨過 0 或踏出支撐（P0-3）
  lo_p <- (md$lower %||% rep(-Inf, length(x_mle)))[pos_u]
  hi_p <- (md$upper %||% rep(Inf, length(x_mle)))[pos_u]
  if (is.null(lo_p) || is.na(lo_p)) lo_p <- -Inf
  if (is.null(hi_p) || is.na(hi_p)) hi_p <- Inf
  u_grid <- pmin(pmax(u_grid, lo_p + 1e-7), hi_p - 1e-7)
  u_grid <- sort(unique(u_grid))

  # 保留原始 fit 已經固定住的其他元素
  base_fixed <- list()
  if (!is.null(fit$records$fixed_mask) && any(fit$records$fixed_mask)) {
    fm_all <- as.logical(fit$records$fixed_mask)
    off <- 0L
    for (nm in th) {
      k_nm <- fit$par[[nm]]$numel()
      m_nm <- fm_all[off + seq_len(k_nm)]
      if (any(m_nm)) {
        v_nm <- rep(NA_real_, k_nm)
        v_nm[m_nm] <- as.numeric(fit$par[[nm]]$reshape(-1L))[m_nm]
        base_fixed[[nm]] <- v_nm
      }
      off <- off + k_nm
    }
  }

  # 準備單點擬合用的 spec 副本（不改動原本 fit$par）
  make_spec_from <- function(cur_par) {
    sp <- fit$spec
    # the nodes the fit ended with: every grid point on the same K (no node doubling per point)
    if (!is.null(fit$records$nodes_auto$K)) sp$K <- as.integer(fit$records$nodes_auto$K)
    if (um_is_fun_model(sp$module)) {
      sp$module <- fit$spec$module
      sp$module$par <- lapply(cur_par, \(t) t$detach()$clone())
    } else {
      lj_m <- um_functional(fit$module)
      pr_m <- um_functional_prior(fit$module)
      sp$module <- list(lj = lj_m, prior = pr_m, data = fit$data,
        par = lapply(cur_par, \(t) t$detach()$clone()))
    }
    sp
  }
  to_nat <- function(cur_par, u_val) {
    if (isTRUE(natural) && is.function(tr$to_natural)) {
      nv <- torch::with_no_grad(tr$to_natural(cur_par))
      if (!is.null(nv[[par]]) && nv[[par]]$numel() >= index) {
        return(as.numeric(nv[[par]]$reshape(-1L)[index]$item()))
      }
    }
    u_val
  }
  n_fixed_base <- sum(vapply(base_fixed, \(v) sum(!is.na(v)), 1L))
  only_one <- length(x_mle) - n_fixed_base - (if (is.null(base_fixed[[par]]) || is.na(base_fixed[[par]][index])) 1L else 0L) == 0L
  run_pt <- function(u_val, warm_par) {
    if (only_one && !is.null(fit$engine)) {
      # nothing else to optimize: the profile is the objective itself at this value
      cur <- fit$par
      v <- as.numeric(cur[[par]]$reshape(-1L))
      v[index] <- u_val
      cur[[par]] <- torch_tensor(v, dtype = dt64())$clone()$reshape(cur[[par]]$shape)
      r <- fit$engine$eval(cur, grad = FALSE)
      return(list(par = r$par %||% cur, value = r$f, conv = if (is.finite(r$f)) 0L else 1L, nat = to_nat(cur, u_val)))
    }
    fx_pt <- base_fixed
    v_nm <- if (!is.null(fx_pt[[par]])) fx_pt[[par]] else rep(NA_real_, k_par)
    v_nm[index] <- u_val
    fx_pt[[par]] <- v_nm
    sp_pt <- make_spec_from(warm_par)
    f_pt <- lumos_fit(sp_pt, data = fit$data, chunk = fit$chunk %||% 1000L, maxit = maxit,
      se = FALSE, units = FALSE, threads = threads, fixed = fx_pt)
    list(par = f_pt$par, value = f_pt$value, conv = f_pt$convergence, nat = to_nat(f_pt$par, u_val))
  }

  # 從 MLE 向右、向左依序暖啟動展開；若僅單一自由參數且無需內層最佳化，直接以 lumos_eval_batch 一次求完所有格點
  m_len <- length(u_grid)
  vals <- rep(NA_real_, m_len)
  convs <- rep(NA_integer_, m_len)
  nats <- rep(NA_real_, m_len)
  if (only_one && !is.null(fit$engine) && m_len > 1L) {
    par_mat <- matrix(rep(x_mle, each = m_len), nrow = m_len, ncol = length(x_mle))
    par_mat[, pos_u] <- u_grid
    bt <- lumos_eval_batch(fit$engine, par_mat, grad = FALSE, threads = threads, par = fit$par)
    vals <- bt$f
    convs <- ifelse(bt$ok, 0L, 1L)
    for (ii in seq_len(m_len)) {
      cur <- fit$par
      v <- as.numeric(cur[[par]]$reshape(-1L))
      v[index] <- u_grid[ii]
      cur[[par]] <- torch_tensor(v, dtype = dt64())$clone()$reshape(cur[[par]]$shape)
      nats[ii] <- to_nat(cur, u_grid[ii])
    }
  } else {
    right_i <- which(u_grid >= est_u)
    warm <- fit$par
    for (ii in right_i) {
      rp <- run_pt(u_grid[ii], warm)
      vals[ii] <- rp$value
      convs[ii] <- rp$conv
      nats[ii] <- rp$nat
      warm <- rp$par
    }
    left_i <- rev(which(u_grid < est_u))
    warm <- fit$par
    for (ii in left_i) {
      rp <- run_pt(u_grid[ii], warm)
      vals[ii] <- rp$value
      convs[ii] <- rp$conv
      nats[ii] <- rp$nat
      warm <- rp$par
    }
  }

  delta <- 2 * (vals - fit$value)
  cutoff <- stats::qchisq(level, df = 1)
  est_out <- to_nat(fit$par, est_u)
  x_axis <- if (isTRUE(natural)) nats else u_grid

  interp_side <- function(xs, ds) {
    if (length(xs) == 0L) return(NA_real_)
    hit <- which(ds >= cutoff)
    if (length(hit) == 0L) return(NA_real_)
    k_hit <- hit[1L]
    if (k_hit == 1L) return(xs[1L])
    # 在 sqrt(delta) 上內插：剖面是二次式時 sqrt(delta) 對參數是直線，內插沒有誤差
    d1 <- sqrt(max(ds[k_hit - 1L], 0))
    d2 <- sqrt(max(ds[k_hit], 0))
    if (!is.finite(d1) || !is.finite(d2) || d2 == d1) return(xs[k_hit])
    xs[k_hit - 1L] + (sqrt(cutoff) - d1) / (d2 - d1) * (xs[k_hit] - xs[k_hit - 1L])
  }
  ri_ord <- which(u_grid > est_u)
  li_ord <- rev(which(u_grid < est_u))
  ci_lo <- interp_side(c(est_out, x_axis[li_ord]), c(0, delta[li_ord]))
  ci_hi <- interp_side(c(est_out, x_axis[ri_ord]), c(0, delta[ri_ord]))
  if (is.finite(ci_lo) && is.finite(ci_hi) && ci_lo > ci_hi) {
    tmp <- ci_lo
    ci_lo <- ci_hi
    ci_hi <- tmp
  }
  par_label <- label_in %||% if (k_par == 1L) par else sprintf("%s[%d]", par, index)
  tab <- data.frame(u_value = u_grid, par_value = nats, value = vals, delta = delta, convergence = convs)
  structure(list(
    par = par_label,
    estimate = est_out,
    u_estimate = est_u,
    mle_value = fit$value,
    level = level,
    cutoff = cutoff,
    lower = ci_lo,
    upper = ci_hi,
    natural = isTRUE(natural),
    table = tab
  ), class = "lumos_profile")
}

print.lumos_profile <- function(x, digits = 4L, ...) {
  cat(sprintf("lumos_profile for %s (est = %.*f, %g%% CI = [%.*f, %.*f], cutoff = %.3f)\n",
    x$par, digits, x$estimate, 100 * x$level, digits, x$lower, digits, x$upper, x$cutoff))
  print(x$table, digits = digits, row.names = FALSE)
  miss <- c(if (is.na(x$lower)) "lower", if (is.na(x$upper)) "upper")
  if (length(miss) > 0L) {
    cat(sprintf("The %s bound is NA: the profile does not reach the cutoff on that side of the grid. Widen `span` or give `grid`.\n",
      paste(miss, collapse = " and ")))
  }
  invisible(x)
}

# 每個單位的後驗平均與標準差（經驗貝氏，參數代入估計值），逐塊算。一組節點（M = 1）
lumos_units <- function(lj, par, data, d, nodes, chunk = 2000L) {
  chunk <- um_chunk_size(chunk)
  um_check_data(data)
  n <- data[[1L]]$shape[1L]
  pu <- isTRUE(nodes$per_unit)
  if (!pu) {
    z <- nodes$z$reshape(c(nodes$K, d))
    lw <- nodes$logw$reshape(-1L)
  }
  mean <- torch_zeros(c(n, d), dtype = dt64())
  sd <- torch_zeros(c(n, d), dtype = dt64())
  is_laplace <- identical(nodes$objective, "laplace") || (identical(as.integer(nodes$K), 1L) && identical(as.integer(nodes$M), 1L))
  for (a in seq(1L, n, by = chunk)) {
    len <- min(chunk, n - a + 1L)
    dat <- lapply(data, \(t) t$narrow(1L, a, len))
    e <- with_enable_grad(um_solve(lj, par, torch_zeros(c(len, d), dtype = dt64()), dat, k = 0L))
    with_no_grad({
      if (is_laplace) {
        # Laplace（單節點）：後驗平均為眾數，插件標準差為局部曲率反矩陣 (-H)^{-1} = A A^T 對角線開根號（單點離散變異數恆為 0）
        mean[a:(a + len - 1L), ] <- e$c$detach()
        sd[a:(a + len - 1L), ] <- e$A$detach()$pow(2)$sum(dim = 3L)$clamp(min = 0)$sqrt()
      } else {
        if (pu) {
          # 每個單位各自的節點：取這一塊的
          nd <- if (isTRUE(nodes$lazy)) um_nodes_at(nodes, a:(a + len - 1L)) else list(z = nodes$z$narrow(1L, a, len), logw = nodes$logw$narrow(1L, a, len))
          x <- e$c$detach()$unsqueeze(2L) + torch_einsum("nsj,nkj->nsk", list(nd$z$reshape(c(len, nodes$K, d)), e$A$detach()))
          lw <- nd$logw$reshape(c(len, nodes$K))
        } else {
          x <- e$c$detach()$unsqueeze(2L) + torch_einsum("sj,nkj->nsk", list(z, e$A$detach()))
        }
        w <- nnf_softmax(lj(par, x, dat) + lw, dim = 2L)$unsqueeze(3L)
        m <- (w * x)$sum(dim = 2L)
        mean[a:(a + len - 1L), ] <- m
        sd[a:(a + len - 1L), ] <- (w * (x - m$unsqueeze(2L))$pow(2))$sum(dim = 2L)$sqrt()   # centred: no cancellation
      }
    })
  }
  list(mean = mean, sd = sd)
}

# 加上參數的不確定性：Var_i = 代入的後驗變異數 + J_i V J_iᵀ，J_i = d(後驗平均_i)/d(參數)，用中央差分
# names：vcov 的參數順序（par 裡的名稱）。2 × (參數個數) 次走訪
# nodes_jac：算 J_i 用的節點，預設和 nodes 相同。抽樣的節點下每個單位自己的後驗要比參數估計多很多節點才穩（實驗記錄 TE289），
#   但 J_i 是同一批節點上的差分，節點少也平滑，所以可以只有 base 用多的節點
# eng、eng_nodes：C++ 引擎（lumos_um_engine()）與它的節點。這次要用的節點就是 eng_nodes 時，那一趟改用 C++ 的
#   "unit_post" 模式（同一個演算法：眾數、L^-T 放節點、權重平均；塊之間多執行緒、沿用擬合時的眾數當起點）。
#   出錯時退回 lumos_units()
um_units_total <- function(lj, par, data, d, nodes, vcov, names, chunk = 2000L, h = 1e-4, nodes_jac = nodes,
                             lower = NULL, upper = NULL, eng = NULL, eng_nodes = NULL) {
  cpp <- um_units_cpp(eng, eng_nodes)
  post <- function(cur, nd) {
    if (!is.null(cpp) && identical(nd, eng_nodes)) {
      r <- tryCatch(cpp(cur), error = \(e) NULL)
      if (!is.null(r)) return(r)
      cpp <<- NULL
    }
    lumos_units(lj, cur, data, d, nd, chunk)
  }
  base <- post(par, nodes)
  x <- lumos_pack(par[names])
  P <- length(x)
  lo <- rep(-Inf, P)
  hi <- rep(Inf, P)
  if (length(lower)) lo[seq_len(min(P, length(lower)))] <- lower[seq_len(min(P, length(lower)))]
  if (length(upper)) hi[seq_len(min(P, length(upper)))] <- upper[seq_len(min(P, length(upper)))]
  one <- function(xx) {
    cur <- par
    cur[names] <- lumos_unpack(xx, par[names])
    post(cur, nodes_jac)$mean
  }
  # 固定的參數（vcov 那一列全 0）不必微分；靠近界限時改用單邊差分，不踏出 [lower, upper]（2026-12-20 審查 P0-3）
  vd <- diag(as.matrix(vcov))
  zero <- base$mean * 0
  m0 <- NULL
  Jm <- torch_stack(lapply(seq_len(P), \(i) {
    if (i <= length(vd) && vd[i] <= 0) return(zero)
    step <- h * (1 + abs(x[i]))
    up_ok <- x[i] + step < hi[i]
    dn_ok <- x[i] - step > lo[i]
    if (up_ok && dn_ok) return((one(replace(x, i, x[i] + step)) - one(replace(x, i, x[i] - step))) / (2 * step))
    if (is.null(m0)) m0 <<- one(x)
    if (up_ok) return((one(replace(x, i, x[i] + step)) - m0) / step)
    if (dn_ok) return((m0 - one(replace(x, i, x[i] - step))) / step)
    zero
  }), dim = 3L)
  extra <- torch_einsum("ndp,pq,ndq->nd", list(Jm, um_t(vcov), Jm))
  list(mean = base$mean, sd_plugin = base$sd, sd = (base$sd$pow(2) + extra$clamp(min = 0))$sqrt(), J = Jm)
}

# 一趟單位後驗的 C++ 版：function(par) -> list(mean, sd)，引擎不是 C++ 或沒有 "unit_post" 時是 NULL
um_units_cpp <- function(eng, nodes) {
  if (is.null(eng) || is.null(nodes) || !identical(eng$backend, "lumos_cpp") || !is.function(eng$um_fn) || !is.function(eng$vec)) return(NULL)
  # options(lumos.unit_cpp = FALSE)：一律走 R（測試兩條路徑相同用）
  if (!isTRUE(getOption("lumos.unit_cpp", TRUE)) || !("unit_post" %in% names(um_modes))) return(NULL)
  plug <- identical(nodes$objective, "laplace") || (identical(as.integer(nodes$K), 1L) && identical(as.integer(nodes$M), 1L))
  M <- if (plug) torch_tensor(1, dtype = dt64())
  th <- eng$th
  psi <- eng$psi
  function(par) {
    r <- eng$um_fn("unit_post", eng$vec(par[th]), if (length(psi)) eng$vec(par[psi]), M)
    list(mean = r[[1L]], sd = r[[2L]])
  }
}
