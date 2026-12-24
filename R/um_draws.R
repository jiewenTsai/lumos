# exp-advb：外層參數的 Preconditioned Batched MALA / ChEES-HMC 抽樣（2026-12-20）
#
# 接 lumos_chees_hmc()（預設）或 lumos_batched_mala()。只留這兩種（TE339，2026-12-21）：GHMC 與 MEADS 試過後移除。
#   1. 以 lumos_fit(se = TRUE) 的外層參數估計值為起點、vcov 為預條件矩陣（Cholesky 白化）。
#   2. 每條鏈各自維護獨立的眾數快取（避免多條鏈互相覆蓋 Comp::u 與 ψ 層暖啟動起點）。C++ 引擎只錄一次帶：
#      第 1 條鏈建引擎，其餘用 lumos_unit_marginal_clone() 複製（共用步驟與資料，各自一份快取）。
#   3. 引擎最小化負對數目標 f，傳給 MALA 時取反為對數後驗 lp = -f、梯度 grad = -g；跨出 lower/upper 邊界時回傳 -Inf 拒絕。
#   4. 單位層若需抽樣（units = TRUE），在抽出的外層參數上從每個單位的連續後驗抽一個值（um_draw_units()），不是抽求積節點。
#      有 ψ 層時先從條件後驗 ψ | φ ~ N(ψ̂(φ), H_ψ(φ)^{-1}) 抽 ψ（Cholesky），再在抽出的 ψ 上抽單位。

# 單位的抽樣。一維：眾數附近 25 點 z = sinh(-3.84, ..., 3.84) 上的對數密度，點間用受限的三次式內插，反 CDF（um_draw_grid()，
# C++ 的 draw_grid_inverse() 是同一套步驟）。二維以上：以眾數為中心、Laplace 尺度的 t（自由度 4）提議 K 個候選，
# 獨立 Metropolis 鏈走完 K 個，最後的狀態就是抽到的值。t 的尾比常態先驗厚，權重有上界，誤差隨 K 幾何下降
um_draw_z <- function() sinh(0.32 * (-12:12))
um_draw_k <- function(d) if (d <= 3L) 20L else 40L
# 亂數：一維 [n]（均勻），二維以上 [n, K, d + 1]（t 的候選與接受用的 log 均勻）
um_draw_random <- function(n, d) {
  if (d == 1L) return(torch_rand(n, dtype = dt64()))
  k <- um_draw_k(d)
  # 自由度 4 的卡方是 -2 log(u1 u2)
  chi <- torch_rand(c(n, k, 2L), dtype = dt64())$log()$sum(dim = 3L, keepdim = TRUE) * (-2)
  torch_cat(list(torch_randn(c(n, k, d), dtype = dt64()) * (4 / chi)$sqrt(), torch_rand(c(n, k, 1L), dtype = dt64())$log()), dim = 3L)
}
# lf [n, 25] 的對數密度與 n 個均勻數 -> z
um_draw_grid <- function(lf, u) {
  z <- um_draw_z()
  g <- length(z)
  n <- nrow(lf)
  parts <- 3L
  lf[!is.finite(lf)] <- -Inf
  v <- lf - apply(lf, 1L, max)
  j <- seq_len(g - 1L)
  s1 <- (v[, j + 1L, drop = FALSE] - v[, j, drop = FALSE]) / rep(diff(z), each = n)
  i <- 2:(g - 1L)
  D <- (s1[, i, drop = FALSE] - s1[, i - 1L, drop = FALSE]) / rep(z[i + 1L] - z[i - 1L], each = n)
  a <- D[, c(1L, 1:(g - 2L)), drop = FALSE]
  b <- D[, c(1:(g - 2L), g - 2L), drop = FALSE]
  off <- !is.finite(a) | !is.finite(b) | a * b <= 0
  a[off] <- 0
  b[off] <- 0
  cap <- 3 * pmin(abs(a), abs(b))
  za <- z[pmax(j - 1L, 1L)]
  zb <- z[pmin(j + 2L, g)]
  dead <- !is.finite(v[, j, drop = FALSE]) | !is.finite(v[, j + 1L, drop = FALSE]) | pmax(v[, j, drop = FALSE], v[, j + 1L, drop = FALSE]) < -40
  h <- diff(z) / parts
  at_s <- function(s) {
    if (s == parts) return(v[, j + 1L, drop = FALSE])
    x <- z[j] + h * s
    cc <- (a * rep(zb - x, each = n) + b * rep(x - za, each = n)) / rep(zb - za, each = n)
    cc <- pmin(pmax(cc, -cap), cap)
    v[, j, drop = FALSE] + (v[, j + 1L, drop = FALSE] - v[, j, drop = FALSE]) * s / parts + rep((x - z[j]) * (x - z[j + 1L]), each = n) * cc
  }
  M <- E <- array(0, c(n, g - 1L, parts))
  l0 <- v[, j, drop = FALSE]
  for (s in seq_len(parts)) {
    l1 <- at_s(s)
    e <- l1 - l0
    m <- rep(h, each = n) * exp(l0) * ifelse(abs(e) < 1e-8, 1 + 0.5 * e, expm1(e) / e)
    m[dead] <- 0
    e[dead] <- 0
    M[, , s] <- m
    E[, , s] <- e
    l0 <- l1
  }
  vapply(seq_len(n), function(r) {
    m <- as.numeric(t(M[r, , ]))
    if (!all(is.finite(m)) || sum(m) <= 0) return(NA_real_)
    cs <- cumsum(m)
    want <- u[r] * cs[length(cs)]
    k <- which(cs >= want & m > 0)[1L]
    if (is.na(k)) k <- max(which(m > 0))
    f <- min(max((want - (cs[k] - m[k])) / m[k], 0), 1)
    cell <- (k - 1L) %/% parts + 1L
    s <- (k - 1L) %% parts
    e <- E[r, cell, s + 1L]
    z[cell] + h[cell] * (s + if (abs(e) < 1e-8) f else log1p(f * expm1(e)) / e)
  }, numeric(1))
}
# R 引擎的一批單位：e 是 um_solve() 的結果（c 眾數、A 尺度），M 是 um_draw_random() 的那一批
um_draw_units <- function(lj, par, e, dat, M) with_no_grad({
  cc <- e$c$detach()
  A <- e$A$detach()
  n <- cc$shape[1L]
  d <- cc$shape[2L]
  if (d == 1L) {
    z <- um_t(um_draw_z())
    x <- cc$unsqueeze(2L) + z$reshape(c(1L, -1L, 1L)) * A$reshape(c(n, 1L, 1L))
    lf <- as.matrix(lj(par, x, dat)$cpu())
    step <- um_draw_grid(matrix(lf, n), as.numeric(M))
    return(list(draw = matrix(as.numeric(cc) + step * as.numeric(A), n), accept = rep(1, n)))
  }
  k <- M$shape[2L]
  z <- M$narrow(3L, 1L, d)
  x <- cc$unsqueeze(2L) + torch_einsum("nsj,nkj->nsk", list(z, A))
  lw <- as.matrix((lj(par, x, dat) + (z$pow(2)$sum(dim = 3L) / 4)$log1p() * (0.5 * (4 + d)))$cpu())
  lu <- matrix(as.numeric(M$narrow(3L, d + 1L, 1L)$reshape(c(n, k))$cpu()), n)
  xs <- as.array(x$cpu())
  cur <- rep(1L, n)
  acc <- numeric(n)
  for (s in seq_len(k)[-1L]) {
    now <- lw[cbind(seq_len(n), cur)]
    ok <- is.finite(lw[, s]) & (!is.finite(now) | lu[, s] < lw[, s] - now)
    cur[ok] <- s
    acc <- acc + ok
  }
  list(draw = matrix(xs[cbind(rep(seq_len(n), d), rep(cur, d), rep(seq_len(d), each = n))], n), accept = acc / (k - 1L))
})

lumos_draws <- function(fit, sampler = c("chees_hmc", "mala"), n_chains = 16L, n_warmup = 100L, n_samples = 100L,
                      step_size = 0.25, target_accept = NULL, precond = NULL, init_sd = 0.2,
                      seed = 1L, threads = NULL, natural = TRUE, units = FALSE, unit_draws = 100L, trace = FALSE, ...) {
  if (!inherits(fit, "lumos_fit")) stop("lumos_draws: `fit` must be an lumos_fit object from lumos_fit()", call. = FALSE)
  if (identical(sampler, "ghmc") || identical(sampler, "meads")) {
    stop("lumos_draws: sampler = \"", sampler, "\" was removed in lumos 0.7.2; use \"chees_hmc\" (default) or \"mala\"", call. = FALSE)
  }
  sampler <- match.arg(sampler)
  sampler_fn <- switch(sampler, mala = lumos_batched_mala, chees_hmc = lumos_chees_hmc)
  spec <- fit$spec
  psi <- spec$psi
  th <- setdiff(names(fit$par), psi)
  x0_full <- lumos_pack(fit$par[th])
  n_full <- length(x0_full)
  free_mask <- if (!is.null(fit$records$fixed_mask) && length(fit$records$fixed_mask) == n_full) {
    !as.logical(fit$records$fixed_mask)
  } else {
    rep(TRUE, n_full)
  }
  i_free <- which(free_mask)
  D <- length(i_free)
  if (D == 0L) stop("lumos_draws: no free outer parameters to sample", call. = FALSE)
  x0 <- x0_full[i_free]
  full_x <- function(zf) replace(x0_full, i_free, zf)

  # 取出模式與資料，並重建與 fit 相同節點設定的獨立每鏈引擎
  if (um_is_fun_model(spec$module)) {
    lj <- spec$module$lj
    prior <- um_prior_f64(spec$module$prior)
    data <- fit$data %||% spec$module$data   # the data the fit used (lumos_fit(spec, data = ) may differ from the module's)
    lo <- spec$module$lower
    hi <- spec$module$upper
  } else {
    m <- fit$module
    lj <- um_functional(m)
    prior <- um_prior_f64(um_functional_prior(m))
    data <- fit$data
    lo <- NULL
    hi <- NULL
  }
  if (is.null(data) && spec$d > 0L) stop("lumos_draws: `fit` does not retain `data`; refit with a current lumos_fit()", call. = FALSE)
  if (is.null(prior) && spec$d > 0L) warning("lumos_draws: the model has no prior(); sampling the likelihood under a flat prior", call. = FALSE)
  data <- if (length(data) > 0L) lapply(data, \(x) if (inherits(x, "torch_tensor")) x else um_t(x)) else list()
  n <- if (length(data) > 0L) data[[1L]]$shape[1L] else as.integer(spec$module$n_unit %||% 0L)
  threads <- as.integer(threads %||% um_cores())
  chunk <- fit$chunk %||% 1000L
  if (threads > 1L && n > 0L) chunk <- max(1L, min(chunk, as.integer(ceiling(n / threads))))

  if (spec$d == 0L) {
    nd <- list(M = 1L, K = 1L, d = 0L)
  } else {
    node_kind <- if (spec$nodes != "auto") spec$nodes else if (spec$d >= 4L && !isTRUE(spec$points_given)) "halton" else "grid"
    halton_mml <- node_kind == "halton" && spec$objective == "mml"
    K_used <- if (!is.null(fit$records$nodes_auto)) as.integer(fit$records$nodes_auto$K) else as.integer(spec$K %||% (if (halton_mml) 256L else 1L))
    nd <- if (halton_mml) {
      tmp <- lumos_nodes(spec$d, "iwae", K = K_used, M = 1L, seed = spec$seed, per_unit = n, kind = "halton", scale = spec$node_scale %||% 1.3)
      tmp$objective <- "mml"
      tmp
    } else {
      lumos_nodes(spec$d, spec$objective, points = spec$points, K = K_used, M = spec$M, seed = spec$seed)
    }
  }

  # 預條件矩陣：預設取 fit$vcov 的自由外層參數區塊（Cholesky 白化）
  pc <- precond
  if (is.null(pc) && !is.null(fit$vcov)) {
    pc <- fit$vcov[i_free, i_free, drop = FALSE]
  } else if (!is.null(pc) && nrow(pc) == n_full && ncol(pc) == n_full && D < n_full) {
    pc <- pc[i_free, i_free, drop = FALSE]
  }
  par_names <- unlist(lapply(th, \(nm) {
    k <- fit$par[[nm]]$numel()
    if (k == 1L) nm else sprintf("%s[%d]", nm, seq_len(k))
  }))[i_free]
  n_chains <- as.integer(n_chains)

  # 每條鏈獨立引擎：各自持有 Comp::u 與 ψ 層暖啟動起點，互不干擾
  # 僅在鏈數足夠填滿多核時啟用跨鏈平行，少鏈時改由單鏈內切塊平行
  use_batch <- spec$d > 0L && identical(fit$backend, "cpp") && n_chains > 1L && threads > 1L &&
    n_chains >= max(2L, as.integer(ceiling(threads / 2))) &&
    exists("lumos_unit_marginal_batch", envir = asNamespace("lumos"), inherits = FALSE)
  make_one <- function(batch = NULL) {
    ub <- batch %||% use_batch
    if (spec$d == 0L) {
      eng <- um_engine_d0(lj = lj, data = data, prior = prior, n_unit = n)
      if (length(psi)) return(um_psi(eng, psi, hess = "exact"))
      return(list(eval = function(par, grad = TRUE) {
        r <- eng$eval(par, grad = grad)
        list(f = r$f, g = if (grad) lumos_pack(r$g_par))
      }))
    }
    if (identical(fit$backend, "cpp")) {
      # 跨鏈平行時，每條鏈內部用單執行緒與連續大塊（用未被 threads 切碎的 chunk_orig），並對所有 d >= 1 套用單位×節點記憶體上限
      ck <- if (ub) min(max(fit$chunk_orig %||% 2000L, 1L), n) else chunk
      thr_one <- if (ub) 1L else threads
      if (spec$d > 0L && !is.null(nd$K) && !is.null(nd$M)) {
        cell_cap <- if (isTRUE(nd$per_unit)) {
          if (thr_one > 1L) 32768L else 65536L
        } else {
          if (thr_one > 1L) 65536L else 131072L
        }
        ck <- max(1L, min(ck, as.integer(cell_cap %/% max(1L, as.integer(nd$K * nd$M)))))
      }
      e <- tryCatch(lumos_um_engine(lj, data, spec$d, nd, fit$par, psi = psi, chunk = ck, prior = prior, threads = thr_one, n_class = spec$n_class %||% 1L), error = \(e) NULL)
      if (!is.null(e)) return(e)
    }
    eng <- um_engine(lj, data, n, spec$d, nd, chunk = chunk, prior = prior)
    if (length(psi)) return(um_psi(eng, psi))
    list(eval = function(par, grad = TRUE) {
      r <- eng$eval(par, grad = grad)
      list(f = r$f, g = if (grad) lumos_pack(r$g_par))
    })
  }
  eng1 <- make_one()
  chain_eng <- c(list(eng1), lapply(seq_len(n_chains - 1L), \(i) if (is.function(eng1$clone)) eng1$clone() else make_one()))
  chain_par <- lapply(seq_len(n_chains), \(i) lapply(fit$par, \(t) t$detach()$clone()))
  if (use_batch && !all(vapply(chain_eng, \(e) is.function(e$um_fn), logical(1)))) use_batch <- FALSE

  # 邊界（只對自由外層參數檢查）
  lo_v <- if (!is.null(lo) && length(lo) == n_full) as.numeric(lo)[i_free] else rep(-Inf, D)
  hi_v <- if (!is.null(hi) && length(hi) == n_full) as.numeric(hi)[i_free] else rep(Inf, D)

  if (use_batch) {
    um_fns <- lapply(chain_eng, `[[`, "um_fn")
    vec_fn <- chain_eng[[1L]]$vec
    like_s <- chain_eng[[1L]]$like_s
    q_psi <- length(lumos_pack(like_s))
    # 零解包（zero-unpack）快路徑：直接在向量張量上操作，避免每步每鏈重複 lumos_unpack + torch_cat
    s_cache <- if (q_psi > 0L) {
      s0_t <- vec_fn(fit$par[psi])$detach()
      lapply(seq_len(n_chains), \(c) s0_t)
    }
    p_fixed_t <- if (D < n_full) torch_tensor(x0_full, dtype = dt64())$clone() else NULL
    # values and gradients of all chains in two conversions to R instead of two per chain (TE344)
    take_fg <- function(res_b, n_min) {
      ok <- vapply(res_b, \(rk) !is.null(rk) && length(rk) >= n_min, logical(1))
      if (!any(ok)) return(list(ok = ok))
      f <- rep(NA_real_, length(ok))
      f[ok] <- as.numeric(torch_stack(lapply(res_b[ok], \(rk) rk[[1L]]$reshape(-1L)[1L]))$detach())
      gm <- as.matrix(torch_stack(lapply(res_b[ok], \(rk) rk[[2L]]$reshape(-1L)))$detach())
      g <- matrix(NA_real_, length(ok), ncol(gm))
      g[ok, ] <- gm
      list(ok = ok, f = f, g = g)
    }
    val_grad_fn <- function(z_mat) {
      C <- nrow(z_mat)
      lp <- rep(-Inf, C)
      gr <- matrix(0, C, D)
      valid <- rep(FALSE, C)
      for (c in seq_len(C)) {
        zc <- z_mat[c, ]
        if (any(!is.finite(zc)) || any(zc < lo_v) || any(zc > hi_v)) next
        valid[c] <- TRUE
      }
      idx <- which(valid)
      if (length(idx) == 0L) return(list(lp = lp, grad = gr))

      if (is.null(p_fixed_t)) {
        z_t <- torch_tensor(if (length(idx) == C) z_mat else z_mat[idx, , drop = FALSE], dtype = dt64())$clone()   # 1 chain or 1 parameter: an n x 1 matrix is borrowed, not copied
        p_list <- torch::torch_unbind(z_t, 1L)
      } else {
        p_list <- lapply(idx, \(c) torch_tensor(full_x(z_mat[c, ]), dtype = dt64())$clone())
      }

      if (q_psi == 0L) {
        res_b <- lumos_unit_marginal_batch(um_fns[idx], "fgp", p_list, threads = threads)
        fg <- take_fg(res_b, 2L)
        for (k in which(fg$ok)) {
          c <- idx[k]
          fv <- fg$f[k]
          gv <- fg$g[k, i_free]
          if (!is.finite(fv) || any(!is.finite(gv))) next
          lp[c] <- -fv
          gr[c, ] <- -gv
        }
        return(list(lp = lp, grad = gr))
      }

      # ψ 層：每條鏈在 C++ 獨立完成阻尼 Newton + 回溯線搜尋 + outer + cross（零解包、無 R 鎖步等待）
      s_list <- s_cache[idx]
      res_b <- lumos_unit_marginal_batch(um_fns[idx], "laplace_psi", p_list, s_list, threads = threads)
      fg <- take_fg(res_b, 3L)
      for (k in which(fg$ok)) {
        c <- idx[k]
        fv <- fg$f[k]
        gv <- fg$g[k, i_free]
        if (!is.finite(fv) || any(!is.finite(gv))) next
        lp[c] <- -fv
        gr[c, ] <- -gv
        s_cache[[c]] <- res_b[[k]][[3L]]$detach()
      }
      list(lp = lp, grad = gr)
    }
  } else {
    val_grad_fn <- function(z_mat) {
      C <- nrow(z_mat)
      lp <- rep(-Inf, C)
      gr <- matrix(0, C, D)
      for (c in seq_len(C)) {
        zc <- as.numeric(z_mat[c, ])
        if (any(!is.finite(zc)) || any(zc < lo_v) || any(zc > hi_v)) next
        cur <- chain_par[[c]]
        cur[th] <- lumos_unpack(full_x(zc), fit$par[th])
        r <- tryCatch(chain_eng[[c]]$eval(cur, grad = TRUE), error = \(e) NULL)
        if (is.null(r) || !is.finite(r$f) || any(!is.finite(r$g[i_free]))) next
        lp[c] <- -as.numeric(r$f)
        gr[c, ] <- -as.numeric(r$g)[i_free]
        if (!is.null(r$par)) chain_par[[c]] <- r$par else chain_par[[c]] <- cur
      }
      list(lp = lp, grad = gr)
    }
  }

  old_rng <- torch::torch_get_rng_state()
  on.exit(torch::torch_set_rng_state(old_rng), add = TRUE)
  args <- list(
    log_prob_fn = NULL,
    init = x0,
    n_chains = n_chains,
    n_warmup = as.integer(n_warmup),
    n_samples = as.integer(n_samples),
    step_size = step_size,
    precond = pc,
    init_sd = init_sd,
    par_names = par_names,
    seed = as.integer(seed),
    val_grad_fn = val_grad_fn,
    trace = trace
  )
  if (!is.null(target_accept)) args$target_accept <- target_accept
  extra_dots <- list(...)
  if (length(extra_dots) > 0L) args <- utils::modifyList(args, extra_dots)
  res <- do.call(sampler_fn, args)

  # 摘要表欄位統一成 (par, mean, sd, q025, q500, q975, rhat, ess)
  tidy_summ <- function(tab) {
    names(tab)[names(tab) == "param"] <- "par"
    names(tab)[names(tab) == "q50"] <- "q500"
    rownames(tab) <- NULL
    tab
  }
  res$summary <- tidy_summ(res$summary)

  # 自然尺度轉換（若有 natural(par)）：全部抽樣一次批次算（vmap 不行時逐抽，但只在張量上做），
  # 常數與重複的衍生項（lkj_corr 的對角 1、對稱矩陣的上三角）不列，rhat／ess 用 lumos 的診斷
  nat_out <- NULL
  tr <- um_tr(spec$module)
  if (isTRUE(natural) && is.function(tr$to_natural)) {
    nat_fn <- tr$to_natural
    S <- dim(res$draws)[1L]
    C <- dim(res$draws)[2L]
    flat_u <- matrix(res$draws, nrow = S * C, ncol = D)
    full_mat <- matrix(x0_full, nrow = S * C, ncol = n_full, byrow = TRUE)
    full_mat[, i_free] <- flat_u
    nat_one <- function(xv) {
      cur <- fit$par
      at <- 0L
      for (nm in th) {
        k <- cur[[nm]]$numel()
        cur[[nm]] <- xv[(at + 1L):(at + k)]$reshape(cur[[nm]]$shape)  # a slice: vmap has no batching rule for narrow(Tensor start)
        at <- at + k
      }
      torch_cat(lapply(unname(nat_fn(cur)), \(t) t$reshape(-1L)))
    }
    X <- um_t(full_mat)
    Y <- torch::with_no_grad(tryCatch(lumos_vmap(nat_one)(X), error = \(e) NULL))
    if (is.null(Y)) Y <- torch::with_no_grad(torch_stack(lapply(seq_len(S * C), \(i) nat_one(X[i, ]))))
    Ym <- as.matrix(Y$cpu())
    K_nat <- ncol(Ym)
    nm_nat <- if (length(tr$names) == K_nat) tr$names else paste0("nat", seq_len(K_nat))
    kind_nat <- if (length(tr$kinds) == K_nat) tr$kinds else rep("outer", K_nat)
    const <- apply(Ym, 2L, \(v) all(v == v[1L]))
    key <- apply(Ym, 2L, \(v) paste(signif(v, 12), collapse = " "))
    keep <- !(kind_nat == "derived" & (const | duplicated(key)))
    nat_draws <- array(Ym[, keep, drop = FALSE], dim = c(S, C, sum(keep)))
    nat_out <- list(
      draws = nat_draws,
      summary = tidy_summ(mcmc_diagnostics(nat_draws, par_names = nm_nat[keep]))
    )
  }

  # 單位層後驗抽樣：在抽出的外層參數上從每個單位的連續後驗抽一個值；有 ψ 層時先解條件眾數 ψ̂(φ)
  unit_out <- NULL
  if (isTRUE(units)) {
    if (spec$d == 0L) stop("lumos_draws: units = TRUE requires unit-level latent variables (d >= 1)", call. = FALSE)
    if (!is.function(lj)) stop("lumos_draws: units = TRUE is not available with latent classes yet", call. = FALSE)
    if (nd$M != 1L) stop("lumos_draws: units = TRUE needs one node set (M = 1)", call. = FALSE)
    S <- dim(res$draws)[1L]
    C <- dim(res$draws)[2L]
    flat <- matrix(res$draws, nrow = S * C, ncol = D)
    M_u <- min(as.integer(unit_draws), nrow(flat))
    pick <- unique(as.integer(round(seq(1, nrow(flat), length.out = M_u))))
    M_u <- length(pick)
    u_draws <- array(NA_real_, dim = c(M_u, n, spec$d))
    has_psi <- length(psi) > 0L
    q_psi_u <- if (has_psi) length(lumos_pack(fit$par[psi])) else 0L
    psi_draws <- if (has_psi) matrix(NA_real_, nrow = M_u, ncol = q_psi_u) else NULL
    accept <- numeric(n)
    n_ok <- 0L
    e1 <- chain_eng[[1L]]
    # the chains ran one thread each (cross-chain batch); the unit loop is one engine at a time, so it gets the threads
    if (use_batch && identical(e1$backend, "lumos_cpp")) e1 <- make_one(batch = FALSE)
    draw_cpp <- if (identical(e1$backend, "lumos_cpp") && is.function(e1$um_fn) && is.function(e1$vec) && isTRUE(getOption("lumos.unit_cpp", TRUE))) {
      function(cur, U) e1$um_fn("unit_draw", e1$vec(cur[e1$th]), if (length(e1$psi)) e1$vec(cur[e1$psi]), U)
    }
    um_with_seed(as.integer(seed) + 777L, {
      torch::torch_manual_seed(as.integer(seed) + 777L)
      psi_cur <- if (has_psi) lapply(fit$par[psi], \(t) t$detach()$clone()) else NULL
      n_bad_psi <- 0L
      for (idx_m in seq_len(M_u)) {
        cur <- fit$par
        cur[th] <- lumos_unpack(full_x(flat[pick[idx_m], ]), fit$par[th])
        if (has_psi) {
          # ψ | φ ~ N(ψ̂(φ), H^{-1})：H 是 ψ 的條件負對數 Hessian，H = L Lᵀ，ψ = ψ̂ + L^{-T} ε。
          # 解不出 ψ̂ 或 H 不正定的那一抽記 NA（不沿用上一抽）；psi_cur 只當下一次 Newton 的暖啟動起點
          cur[psi] <- psi_cur
          r_psi <- tryCatch(e1$eval(cur, grad = FALSE), error = \(e) NULL)
          ok <- !is.null(r_psi) && !is.null(r_psi$par) && is.finite(r_psi$f) && !is.null(r_psi$H)
          if (ok) {
            psi_cur <- lapply(r_psi$par[psi], \(t) t$detach()$clone())
            H <- r_psi$H$to(dtype = dt64())
            H <- 0.5 * (H + H$t())
            ch <- torch::linalg_cholesky_ex(H)
            ok <- as.integer(ch$info$item()) == 0L
          }
          if (!ok) {
            n_bad_psi <- n_bad_psi + 1L
            next
          }
          eps <- torch_randn(c(q_psi_u, 1L), dtype = dt64())
          delta <- torch::linalg_solve_triangular(ch$L$t(), eps, upper = TRUE)$reshape(-1L)
          psi_vec <- lumos_pack(r_psi$par[psi]) + as.numeric(delta)
          if (any(!is.finite(psi_vec))) {
            n_bad_psi <- n_bad_psi + 1L
            next
          }
          cur[psi] <- lumos_unpack(psi_vec, fit$par[psi])
          psi_draws[idx_m, ] <- psi_vec
        }
        # C++ 引擎在多執行緒裡解每個單位的眾數並抽樣（"unit_draw"）。亂數先抽好，R 路徑用同一批，所以兩邊抽到的值相同；
        # 出錯時退回 R
        U <- um_draw_random(n, spec$d)
        if (!is.null(draw_cpp)) {
          r_cpp <- tryCatch(draw_cpp(cur, U), error = \(e) NULL)
          if (!is.null(r_cpp)) {
            u_draws[idx_m, , ] <- as.matrix(r_cpp[[1L]]$cpu())
            accept <- accept + as.numeric(r_cpp[[2L]]$cpu())
            n_ok <- n_ok + 1L
            next
          }
          draw_cpp <- NULL
          warning("lumos_draws: the C++ unit draws failed; using the R path", call. = FALSE)
        }
        for (a in seq(1L, n, by = chunk)) {
          len <- min(chunk, n - a + 1L)
          r <- a:(a + len - 1L)
          dat_c <- lapply(data, \(t) t$narrow(1L, a, len))
          e <- with_enable_grad(um_solve(lj, cur, torch_zeros(c(len, spec$d), dtype = dt64()), dat_c, k = 0L))
          dw <- um_draw_units(lj, cur, e, dat_c, U$narrow(1L, a, len))
          u_draws[idx_m, r, ] <- dw$draw
          accept[r] <- accept[r] + dw$accept
        }
        n_ok <- n_ok + 1L
      }
    })
    accept <- accept / max(n_ok, 1L)
    if (any(accept < 0.1)) {
      warning(sprintf(paste0("lumos_draws: for %d of %d units the unit draws accepted less than 10%% of their proposals ",
        "(lowest %.2f). Their posterior is far from the normal shape around its mode, for example it has two modes, and their ",
        "draws may be inaccurate; see `$units$accept`"), sum(accept < 0.1), n, min(accept)), call. = FALSE)
    }
    if (has_psi && n_bad_psi > 0L) {
      warning(sprintf("lumos_draws: %d of %d psi draws failed (no conditional mode or Hessian not positive definite); they are NA",
        n_bad_psi, M_u), call. = FALSE)
    }
    unit_out <- list(
      draws = u_draws,
      mean = apply(u_draws, c(2L, 3L), mean, na.rm = TRUE),
      sd = apply(u_draws, c(2L, 3L), stats::sd, na.rm = TRUE),
      accept = accept
    )
    if (has_psi) {
      psi_nm <- unlist(lapply(psi, \(nm) {
        k <- fit$par[[nm]]$numel()
        if (k == 1L) nm else sprintf("%s[%d]", nm, seq_len(k))
      }))
      colnames(psi_draws) <- psi_nm
      unit_out$psi_draws <- psi_draws
      unit_out$psi_mean <- stats::setNames(colMeans(psi_draws, na.rm = TRUE), psi_nm)
      unit_out$psi_sd <- stats::setNames(apply(psi_draws, 2L, stats::sd, na.rm = TRUE), psi_nm)
    }
  }

  structure(list(
    mcmc = res,
    draws = res$draws,
    summary = res$summary,
    natural = nat_out,
    units = unit_out,
    accept_rate = res$accept_rate,
    step_size = res$step_size,
    elapsed = res$elapsed,
    sampler = sampler,
    par_names = par_names
  ), class = "lumos_draws")
}

print.lumos_draws <- function(x, digits = 3L, ...) {
  cat(sprintf("lumos_draws (%s): %d chains x %d draws | accept %.2f | step %.4g | %.2f s\n",
    x$sampler, dim(x$draws)[2L], dim(x$draws)[1L], x$accept_rate, x$step_size, x$elapsed))
  tab <- if (!is.null(x$natural)) x$natural$summary else x$summary
  print(tab, digits = digits, row.names = FALSE)
  invisible(x)
}

summary.lumos_draws <- function(object, natural = TRUE, ...) {
  if (isTRUE(natural) && !is.null(object$natural)) object$natural$summary else object$summary
}
