# exp-advb 引擎原型（R torch，2026-12-18）
#
# 一個目標函數的家族。每個單位 i 有一個 embedding（中心 c_i、尺度矩陣 A_i），節點是 u = c_i + A_i z：
#
#   obj_i = Σ_m wm[m] · logsumexp_k { log p(y_i, c_i + A_i z[m, k]) + logw[m, k] } + log|A_i|
#
#   K（log 裡面的節點數）、M（log 外面的組數）決定它是什麼：
#     mml      M = 1，K = Q^d 個 Gauss-Hermite 節點
#     laplace  M = 1，K = 1，z = 0
#     elbo     K = 1，M = Q^d 組（權重是 Gauss-Hermite 權重），或 M 組固定抽樣
#     iwae     M 組，每組 K 個固定抽樣
#   embedding 怎麼來：
#     solved   c_i 是眾數，A_i = L_i^{-T}，L_i L_i^T = −Hessian。每次求值重解，對解的過程求導
#     learned  c_i、A_i 是參數（A_i 下三角，對角取 exp），和模式參數一起最佳化
#
# 引擎只認一個函數 lj(par, u, dat)：par 是具名的張量 list，u 是 [n, S, d]，dat 是這 n 個單位的資料（每個張量第一維是單位），
# 回傳 [n, S] 的 log p(y_i, u)。資料是輸入，不是常數：同一個函數給每一塊用，沒有任何東西是每塊各存一份的。
# 單位逐塊處理，每塊算完就放掉。留住的只有資料和 [N, d] 的眾數。

# clone()：torch_tensor() 可能直接用 R 物件的記憶體。R 回收那個暫存物件之後張量的值會變（2026-12-18 遇到：logw 在求值之間改變）
# R 的 NA 不能進張量：整數的 NA 會變成一個很大的負數，之後算出有限的垃圾數字（對抗審查 C2）
um_t <- function(x) {
  if (!inherits(x, "torch_tensor") && anyNA(x)) stop("lumos: missing values (NA) cannot go into a tensor; fill them with any finite number and pass a mask", call. = FALSE)
  torch_tensor(x, dtype = dt64())$clone()
}

# 標準常態的 Gauss-Hermite：Σ w f(z) ≈ E_φ[f(z)]
um_gh <- function(q) {
  if (q == 1L) return(list(z = 0, w = 1))
  jac <- matrix(0, q, q)
  off <- sqrt(seq_len(q - 1L))
  jac[cbind(1:(q - 1L), 2:q)] <- off
  jac[cbind(2:q, 1:(q - 1L))] <- off
  e <- eigen(jac, symmetric = TRUE)
  list(z = e$values, w = e$vectors[1L, ]^2)
}
um_grid <- function(d, q) {
  g <- um_gh(q)
  idx <- as.matrix(expand.grid(rep(list(seq_len(q)), d)))
  list(z = matrix(g$z[idx], ncol = d), w = apply(matrix(g$w[idx], ncol = d), 1L, prod))
}
log_phi <- function(z) -0.5 * rowSums(z^2) - 0.5 * ncol(z) * log(2 * pi)

# 平移的節點表在一段單位上的實際節點（r：單位的編號，或 NULL 表示全部）。z [n, M, K, d]、logw [n, M, K]
# qnorm 用 erfinv 寫，和 lumos 副本裡的算法相同；scale > 1 放寬提議常態尺度，避免二元模式尾端權重暴衝
um_nodes_at <- function(nodes, r = NULL) {
  if (!isTRUE(nodes$lazy)) return(nodes)
  sh <- if (is.null(r)) nodes$shift else nodes$shift[r, , drop = FALSE]
  n <- sh$shape[1L]
  u <- (nodes$base$unsqueeze(1L) + sh$unsqueeze(2L))$frac()$clamp(1e-12, 1 - 1e-12)
  z_std <- torch_erfinv(2 * u - 1) * sqrt(2)
  sc <- nodes$scale %||% 1
  z <- if (sc == 1) z_std else z_std * sc
  out <- nodes
  out$z <- z$reshape(c(n, nodes$M, nodes$K, nodes$d))
  out$logw <- (-log(nodes$K) + 0.5 * z_std$pow(2)$sum(dim = 3L) + 0.5 * nodes$d * log(2 * pi) +
    if (sc == 1) 0 else nodes$d * log(sc))$reshape(c(n, nodes$M, nodes$K))
  out$lazy <- FALSE
  out
}

# 節點表：z [M, K, d]、logw [M, K]、wm [M]
# per_unit = n（只給 iwae）：每個單位各自的節點，z [n, M, K, d]、logw [n, M, K]。共用節點時抽樣誤差不會隨單位數平均掉（實驗記錄 TE276）
# kind："rnorm" 或 "halton"（Halton 序列，每個單位各自隨機平移並打亂順序）
um_nodes_n <- function(nodes) if (isTRUE(nodes$lazy)) nodes$shift$shape[1L] else nodes$z$shape[1L]
um_halton <- function(q, d) lumos_halton(q, d)
um_with_seed <- function(seed, expr) {
  old <- if (exists(".Random.seed", envir = globalenv())) get(".Random.seed", envir = globalenv())
  on.exit(if (is.null(old)) rm(".Random.seed", envir = globalenv()) else assign(".Random.seed", old, envir = globalenv()))
  set.seed(seed)
  expr
}
lumos_nodes <- function(d, objective = c("mml", "laplace", "elbo", "iwae"), points = 9L, K = 1L, M = 1L, seed = 1L, per_unit = NULL,
                       kind = c("rnorm", "halton"), scale = 1) {
  objective <- match.arg(objective)
  kind <- match.arg(kind)
  if (!is.null(per_unit) && objective != "iwae") stop("lumos: per-unit nodes are for objective = \"iwae\" (M sets of K sampled nodes)", call. = FALSE)
  # 每個單位各自的 Halton 節點：只存點集 base [Q, d]（0 到 1 之間）與每個單位的平移 shift [N, d]。常態節點在每塊要用的時候才算（um_nodes_at()），
  # 所以留住的量是 N × d，不是 N × Q × d。M 組時照序列的順序每 K 個一組
  if (!is.null(per_unit) && kind == "halton") {
    n <- as.integer(per_unit)
    sh <- um_with_seed(seed, matrix(runif(n * d), n))
    return(list(base = um_t(um_halton(M * K, d)), shift = um_t(sh), wm = um_t(rep(1 / M, M)), M = as.integer(M), K = as.integer(K), d = d,
      objective = objective, per_unit = TRUE, lazy = TRUE, seed = seed, scale = as.numeric(scale)))
  }
  if (!isTRUE(all.equal(as.numeric(scale), 1))) {
    stop("lumos: lumos_nodes(scale = ) applies to per-unit Halton nodes (per_unit = , kind = \"halton\") only", call. = FALSE)
  }
  if (!is.null(per_unit) || (objective == "iwae" && kind == "halton")) {
    n <- if (is.null(per_unit)) 1L else as.integer(per_unit)
    q <- M * K
    zz <- um_with_seed(seed, if (kind == "rnorm") {
      array(rnorm(n * q * d), c(n, q, d))
    } else {
      h <- um_halton(q, d)
      u <- array(0, c(n, q, d))
      # 每個單位：整個序列加一個隨機平移（mod 1），再把點的順序打亂（哪些點落在同一組是隨機的）
      ord <- t(apply(matrix(runif(n * q), n), 1L, order))
      for (k in seq_len(d)) u[, , k] <- matrix((h[as.integer(ord), k] + rep(runif(n), q)) %% 1, n)
      qnorm(pmin(pmax(u, 1e-12), 1 - 1e-12))
    })
    lw <- -log(K) + 0.5 * apply(zz^2, c(1L, 2L), sum) + 0.5 * d * log(2 * pi)
    z <- um_t(zz)$reshape(c(n, M, K, d))
    logw <- um_t(lw)$reshape(c(n, M, K))
    if (is.null(per_unit)) {
      z <- z$squeeze(1L)
      logw <- logw$squeeze(1L)
    }
    return(list(z = z, logw = logw, wm = um_t(rep(1 / M, M)), M = as.integer(M), K = as.integer(K), d = d, objective = objective, per_unit = !is.null(per_unit)))
  }
  if (objective == "mml") {
    g <- um_grid(d, points)
    z <- array(g$z, c(1L, nrow(g$z), d))
    logw <- matrix(log(g$w) - log_phi(g$z), 1L)
    wm <- 1
  } else if (objective == "laplace") {
    z <- array(0, c(1L, 1L, d))
    logw <- matrix(0.5 * d * log(2 * pi), 1L, 1L)
    wm <- 1
  } else if (objective == "elbo") {
    g <- um_grid(d, points)
    z <- array(g$z, c(nrow(g$z), 1L, d))
    logw <- matrix(-log_phi(g$z), ncol = 1L)
    wm <- g$w
  } else {
    zz <- um_with_seed(seed, matrix(rnorm(M * K * d), ncol = d))
    z <- array(zz, c(M, K, d))
    logw <- matrix(-log(K) - log_phi(zz), M, K)
    wm <- rep(1 / M, M)
  }
  list(z = um_t(z), logw = um_t(logw), wm = um_t(wm), M = dim(z)[1L], K = dim(z)[2L], d = d, objective = objective)
}

um_grad <- function(y, x, graph = FALSE) {
  # y 不在圖上（例如常數的 Hessian 元素）時導數是 0
  if (!y$requires_grad) return(lapply(x, torch_zeros_like))
  g <- autograd_grad(y, x, create_graph = graph, retain_graph = TRUE, allow_unused = TRUE)
  Map(\(gi, xi) if (is_undefined_tensor(gi)) torch_zeros_like(xi) else gi, g, x)
}

# lj 在 S = 1 的梯度與 Hessian（對 u）
um_gh_u <- function(lj, par, u, dat, graph) {
  d <- u$shape[2L]
  g <- um_grad(lj(par, u$unsqueeze(2L), dat)$sum(), list(u), graph = TRUE)[[1L]]
  H <- torch_stack(lapply(seq_len(d), \(j) um_grad(g[, j]$sum(), list(u), graph = graph)[[1L]]), dim = 3L)
  list(g = g, H = H)
}

# 解的 embedding：不帶圖的 Newton 到收斂，再走 k 步帶圖的 Newton（k 步後前 2^k − 1 階導數正確）
um_solve <- function(lj, par, u0, dat, k = 2L, tol = 1e-8, max_iter = 50L, tol_g = 1e-5) {
  par0 <- lapply(par, \(t) t$detach())
  u <- u0$detach()
  f_at <- \(u) with_no_grad(lj(par0, u$unsqueeze(2L), dat)$squeeze(2L))
  gh <- \(u) with_enable_grad(um_gh_u(lj, par0, u$detach()$requires_grad_(TRUE), dat, FALSE))
  kicks <- 0L
  for (it in seq_len(max_iter)) {
    s <- gh(u)
    # 不是凹的地方：把 -H 的特徵值換成絕對值（和 lumos 的 solve_mode 同一條規則），方向一定是上升方向
    A_neg <- -0.5 * (s$H$detach() + s$H$detach()$transpose(2L, 3L))
    eg <- linalg_eigh(A_neg)
    lam <- eg[[1L]]$abs()$clamp(min = 1e-8)
    step <- torch_matmul(eg[[2L]], torch_matmul(eg[[2L]]$transpose(2L, 3L), s$g$detach()$unsqueeze(3L)) / lam$unsqueeze(3L))$squeeze(3L)
    f0 <- f_at(u)
    al <- torch_ones(c(u$shape[1L], 1L), dtype = dt64())
    for (h in 1:30) {
      ok <- (f_at(u + al * step) >= f0 - 1e-12)$unsqueeze(2L)
      if (as.logical(ok$all()$item())) break
      al <- torch_where(ok, al, al * 0.5)
    }
    # 縮了 30 次還是變差的單位不動
    al <- torch_where(ok, al, al * 0)
    u <- u + al * step
    big <- as.numeric(step$abs()$max()$item())
    dec <- as.numeric((s$g$detach() * step)$sum(dim = 2L)$abs()$max()$item())
    if (big < tol && dec < 1e-8) {
      # 駐點但不是極大值（對稱雙峰的鞍點）：沿最大正曲率特徵向量跳離，對齊 C++ solve_mode 的 kicks 規則
      bad <- eg[[1L]][, 1L] <= 0
      if (as.logical(bad$any()$item()) && kicks < 3L) {
        v <- eg[[2L]][, , 1L]
        idx_m <- v$abs()$argmax(dim = 2L, keepdim = TRUE)
        v <- v * v$gather(2L, idx_m)$sign()
        base_f <- f_at(u)
        moved <- torch_zeros_like(bad)
        hh <- 0.5
        while (hh > 1e-4) {
          tr <- u + hh * v
          ok_k <- bad & (!moved) & (f_at(tr) > base_f)
          u <- torch_where(ok_k$unsqueeze(2L), tr, u)
          moved <- moved | ok_k
          hh <- hh * 0.5
        }
        kicks <- kicks + 1L
        if (as.logical(moved$any()$item())) next
      }
      break
    }
  }
  # 結束時每個單位都要是駐點：逐單位比較 |g_i| 與自身曲率 |H_i|（避免同塊內高曲率單位掩護未收斂單位，維持不依賴塊大小）
  s_end <- gh(u)
  g_u <- s_end$g$detach()$abs()$max(dim = 2L)[[1L]]
  h_u <- s_end$H$detach()$abs()$amax(dim = c(2L, 3L))
  bad_g <- (!torch_isfinite(g_u)) | (g_u > (h_u + 1) * tol_g)
  if (as.logical(bad_g$any()$item())) {
    g_max <- as.numeric(g_u$max()$item())
    stop(sprintf("lumos: the mode search did not converge for some units (max |gradient| %.2e)", g_max), call. = FALSE)
  }
  u_hat <- u$detach()
  u <- u_hat$clone()$requires_grad_(TRUE)
  for (i in seq_len(k)) {
    s <- um_gh_u(lj, par, u, dat, TRUE)
    u <- u - linalg_solve(s$H, s$g$unsqueeze(3L))$squeeze(3L)
  }
  H <- um_gh_u(lj, par, u, dat, k > 0L)$H
  ch <- linalg_cholesky_ex(-0.5 * (H + H$transpose(2L, 3L)))
  if (as.integer((ch$info != 0L)$sum()$item()) > 0L) stop("lumos: the point found is not a maximum for some units", call. = FALSE)
  eye <- torch_eye(u$shape[2L], dtype = dt64())$unsqueeze(1L)$expand_as(ch$L)
  A <- linalg_solve_triangular(ch$L, eye, upper = FALSE)$transpose(2L, 3L)
  list(c = u, A = A, logdet = -torch_diagonal(ch$L, dim1 = 2L, dim2 = 3L)$log()$sum(dim = 2L), u_hat = u_hat)
}

# 學的 embedding：m [n, d]，s [n, d, d]（下三角，對角是 log 尺度）
um_learned <- function(m, s) {
  dg <- torch_diagonal(s, dim1 = 2L, dim2 = 3L)
  A <- torch_tril(s, diagonal = -1L) + torch_diag_embed(dg$exp())
  list(c = m, A = A, logdet = dg$sum(dim = 2L))
}

# 一塊單位各自的值 [n]：Σ_m wm·logsumexp_k{...} + log|A|
um_unit <- function(lj, par, emb, dat, nodes) {
  n <- emb$c$shape[1L]
  if (isTRUE(nodes$per_unit)) {
    u <- emb$c$unsqueeze(2L) + torch_einsum("nsj,nkj->nsk", list(nodes$z$reshape(c(n, nodes$M * nodes$K, nodes$d)), emb$A))
    v <- lj(par, u, dat)$reshape(c(n, nodes$M, nodes$K)) + nodes$logw
  } else {
    z <- nodes$z$reshape(c(nodes$M * nodes$K, nodes$d))
    u <- emb$c$unsqueeze(2L) + torch_einsum("sj,nkj->nsk", list(z, emb$A))
    v <- lj(par, u, dat)$reshape(c(n, nodes$M, nodes$K)) + nodes$logw$unsqueeze(1L)
  }
  (torch_logsumexp(v, dim = 3L) * nodes$wm$unsqueeze(1L))$sum(dim = 2L) + emb$logdet
}

# 學的 embedding 沒有上界的組合（對抗審查 C4）：log 裡面有多個節點而組數少；或組數不超過維度（含 Laplace），
# 這時有方向可以把尺度無限放大
um_guard_learned <- function(nodes, allow_unbounded = FALSE) {
  if (allow_unbounded) return(invisible())
  if (nodes$M <= nodes$d) {
    stop("lumos: with learned scales the objective has no upper bound unless there are more node sets than dimensions (M ",
      nodes$M, ", d ", nodes$d, "); use embed = \"solved\" or more sets", call. = FALSE)
  }
  if (nodes$K > 1L && nodes$M < 30L) {
    stop("lumos: with learned scales and several nodes inside the log, the objective has no upper bound unless many ",
      "sets are averaged (M >= 30); use embed = \"solved\" or objective = \"elbo\"", call. = FALSE)
  }
}
# 資料不能有 NA、NaN、Inf：遺漏值要用遮罩（對抗審查 C2：NaN 會算出有限的垃圾數字而不報錯）
# 塊的大小要是正整數：小數會讓各塊重疊或漏掉單位而不報錯（第二次審查，缺陷 1）
um_chunk_size <- function(chunk) {
  if (length(chunk) != 1L || !is.finite(chunk) || chunk < 1 || chunk != round(chunk)) stop("lumos: chunk must be one positive whole number", call. = FALSE)
  as.integer(chunk)
}
um_check_data <- function(data, n_unit = NULL) {
  # 每個張量的第一維都是單位：列數不同時會靜靜只算前面的單位（第二次審查，缺陷 2）
  rows <- vapply(data, \(t) t$shape[1L], 0)
  if (length(unique(c(rows, n_unit))) > 1L) stop("lumos: every data tensor needs one row per unit; got ", paste(sprintf("%s: %d", names(data), rows), collapse = ", "),
    if (!is.null(n_unit)) sprintf(" (n_unit %d)", n_unit), call. = FALSE)
  for (nm in names(data)) {
    t <- data[[nm]]
    # R 的整數 NA 進到整數張量是一個很大的負數（第二次審查，缺陷 6）
    if (!t$is_floating_point() && t$dtype != torch_bool() && t$numel() > 0L && !isTRUE(as.numeric(t$to(dtype = dt64())$min()$item()) > -2147483648)) {
      stop("lumos: data `", nm, "` has missing values (an integer NA); fill them with any whole number and pass a mask", call. = FALSE)
    }
    if (t$is_floating_point() && !as.logical(torch_isfinite(t)$all()$item())) {
      stop("lumos: data `", nm, "` has missing or non-finite values; fill them with any finite number and pass a mask", call. = FALSE)
    }
  }
}
# 取一塊單位（用 narrow：只剩一個單位時不會丟掉維度，對抗審查 M1）
take <- function(t, r) t$narrow(1L, r[1L], length(r))

# 引擎：data 是張量的 list（第一維是單位），prior(par) 是不屬於單位的項（回傳要加到目標上的純量，例如負的對數先驗）
# lj 也可以是函數的 list，一個潛在類別一個（各自含類別機率的對數）：每個類別各自解眾數、各自放節點，
# 單位的值是各類別的 logsumexp（混合）。只給解的 embedding
um_engine <- function(lj, data, n_unit, d, nodes, embed = c("solved", "learned"), chunk = 1000L, prior = NULL,
                        allow_unbounded = FALSE) {
  embed <- match.arg(embed)
  if (embed == "learned") um_guard_learned(nodes, allow_unbounded)
  chunk <- um_chunk_size(chunk)
  um_check_data(data, n_unit)
  ljs <- if (is.function(lj)) list(lj) else lj
  nc <- length(ljs)
  lj <- ljs[[1L]]
  # 學的 embedding 配潛在類別：每個單位每個類別各有一組中心與尺度。m 是 [N, nc × d]，s 是 [N, nc × d, d]（一個類別接一個類別）
  # 每個類別各自的 ELBO，再對類別 logsumexp。它仍然是邊際對數概似的下界
  learned_unit <- function(p, m, s, dat, nodes) {
    if (nc == 1L) return(um_unit(lj, p, um_learned(m, s), dat, nodes))
    torch_stack(lapply(seq_len(nc), \(i) um_unit(ljs[[i]], p, um_learned(m$narrow(2L, (i - 1L) * d + 1L, d), s$narrow(2L, (i - 1L) * d + 1L, d)), dat, nodes)),
      dim = 2L)$logsumexp(2L)
  }
  # 每個單位各自的節點：每塊取自己的那一段
  nodes_all <- nodes
  nd_of <- function(r) {
    if (!isTRUE(nodes_all$per_unit)) return(nodes_all)
    if (isTRUE(nodes_all$lazy)) return(um_nodes_at(nodes_all, r))
    out <- nodes_all
    out$z <- take(nodes_all$z, r)
    out$logw <- take(nodes_all$logw, r)
    out
  }
  if (isTRUE(nodes$per_unit) && um_nodes_n(nodes) != n_unit) stop("lumos: per-unit nodes were made for ", um_nodes_n(nodes), " units, the data have ", n_unit, call. = FALSE)
  st <- new.env(parent = emptyenv())
  st$u <- torch_zeros(c(n_unit, d), dtype = dt64())
  # 第 2 個類別起的眾數（第 1 個類別的在 st$u）
  st$uc <- lapply(seq_len(nc - 1L), \(i) torch_zeros(c(n_unit, d), dtype = dt64()))
  # 解的：一塊單位的目標（帶圖）。有類別時每個類別各解一次，再對類別 logsumexp。回傳 list(y, e)，e 是第 1 個類別的 embedding
  solved <- function(p, r, dat, k) {
    nodes <- nd_of(r)
    e <- um_solve(lj, p, take(st$u, r), dat, k = k)
    st$u[r, ] <- e$u_hat
    if (nc == 1L) {
      v <- um_unit(lj, p, e, dat, nodes)
      return(list(y = -v$sum(), e = e, v = v))
    }
    vals <- list(um_unit(lj, p, e, dat, nodes))
    for (i in seq_len(nc - 1L)) {
      ei <- um_solve(ljs[[i + 1L]], p, take(st$uc[[i]], r), dat, k = k)
      st$uc[[i]][r, ] <- ei$u_hat
      vals[[i + 1L]] <- um_unit(ljs[[i + 1L]], p, ei, dat, nodes)
    }
    v <- torch_stack(vals, dim = 2L)$logsumexp(2L)
    list(y = -v$sum(), e = e, v = v)
  }
  # 每個單位對目標的貢獻（負的對數值，長度 N，不含先驗）。給三明治標準誤用
  unit_values <- function(par) {
    if (embed != "solved") stop("lumos: unit_values() is for solved embeddings", call. = FALSE)
    p <- lapply(par, \(t) t$detach())
    out <- numeric(n_unit)
    for (a in starts) {
      tidy(a)
      out[rows(a)] <- -as.numeric(with_enable_grad(solved(p, rows(a), slice(a), 0L))$v$detach())
    }
    out
  }
  starts <- seq(1L, n_unit, by = chunk)
  slice <- function(a) lapply(data, \(t) t$narrow(1L, a, min(chunk, n_unit - a + 1L)))
  rows <- function(a) a:min(n_unit, a + chunk - 1L)
  req <- function(par) lapply(par, \(t) t$detach()$requires_grad_(TRUE))
  # R 不知道 torch 張量佔多少記憶體，不會主動回收。每 gc_every 塊叫一次 gc()（環境變數 ADVB_GC_EVERY，預設 10，0 是不叫。實驗記錄 TE256）
  gc_every <- as.integer(Sys.getenv("ADVB_GC_EVERY", "10"))
  # 計數跨呼叫累積：單塊的 eval 不會每次都 gc
  gc_n <- new.env()
  gc_n$k <- 0L
  tidy <- function(a) {
    if (gc_every <= 0L) return(invisible())
    gc_n$k <- gc_n$k + 1L
    if (gc_n$k %% gc_every == 0L) gc(FALSE)
  }
  # emb：learned 時是 list(m, s)
  eval <- function(par, emb = NULL, grad = TRUE) {
    f <- 0
    g_par <- lapply(par, \(t) torch_zeros_like(t))
    g_emb <- if (grad && embed == "learned") lapply(emb, \(t) torch_zeros_like(t))
    for (a in starts) {
      tidy(a)
      dat <- slice(a)
      r <- rows(a)
      p <- if (grad) req(par) else lapply(par, \(t) t$detach())
      if (embed == "solved") {
        # one graph Newton step gives the first derivatives (2^1 - 1), as the C++ engine's gradient modes
        y <- with_enable_grad(solved(p, r, dat, if (grad) 1L else 0L))$y
        if (grad) g_par <- Map(`+`, g_par, lapply(um_grad(y, unname(p)), \(t) t$detach()))
      } else {
        m <- take(emb$m, r)$detach()$requires_grad_(grad)
        s <- take(emb$s, r)$detach()$requires_grad_(grad)
        y <- if (grad) with_enable_grad(-learned_unit(p, m, s, dat, nd_of(r))$sum()) else
          with_no_grad(-learned_unit(p, m, s, dat, nd_of(r))$sum())
        if (grad) {
          gg <- um_grad(y, c(unname(p), list(m, s)))
          k <- length(p)
          g_par <- Map(`+`, g_par, lapply(gg[seq_len(k)], \(t) t$detach()))
          g_emb$m[r, ] <- gg[[k + 1L]]$detach()
          g_emb$s[r, , ] <- gg[[k + 2L]]$detach()
        }
      }
      f <- f + as.numeric(y$item())
      y <- NULL
    }
    if (!is.null(prior)) {
      p <- if (grad) req(par) else par
      y <- with_enable_grad(prior(p))
      f <- f + as.numeric(y$item())
      if (grad) g_par <- Map(`+`, g_par, lapply(um_grad(y, unname(p)), \(t) t$detach()))
    }
    names(g_par) <- names(par)
    list(f = f, g_par = if (grad) g_par, g_emb = g_emb)
  }
  # 目標對參數的二階導數（觀察訊息矩陣），逐塊用自動微分算，不用有限差分。只給解的 embedding
  # 每塊：梯度帶圖，再對梯度的每個元素各做一次反向。兩步帶圖的 Newton 讓二階導數正確
  # 列與行的順序和 lumos_pack() 相同
  hess <- function(par) {
    if (embed != "solved") stop("lumos: hess() is for solved embeddings", call. = FALSE)
    np <- sum(vapply(par, \(t) t$numel(), 0))
    H <- torch_zeros(c(np, np), dtype = dt64())
    flat <- function(g) torch_cat(lapply(g, \(t) t$reshape(-1L)))
    add <- function(y, p) {
      g <- flat(um_grad(y, unname(p), graph = TRUE))
      for (i in seq_len(np)) H[i, ] <- H[i, ] + flat(um_grad(g[i], unname(p)))$detach()
    }
    for (a in starts) {
      tidy(a)
      dat <- slice(a)
      p <- req(par)
      with_enable_grad(add(solved(p, rows(a), dat, 2L)$y, p))
    }
    if (!is.null(prior)) {
      p <- req(par)
      with_enable_grad(add(prior(p), p))
    }
    0.5 * (H + H$t())
  }
  # 學的 embedding 的共變數（線性反應）：把每個單位的中心與尺度消掉之後的 Hessian 的反矩陣
  #   H = H_θθ − Σ_i H_θe,i H_ee,i⁻¹ H_eθ,i，e_i 是單位 i 的中心與尺度（單位之間互不相干，所以逐塊、逐單位消）
  # 全部用自動微分。s 的上三角不進目標，那幾個方向的 Hessian 是 0，用 pinv 消掉
  # 這是「embedding 跟著參數重新最佳化」的目標的曲率。目標是 ELBO 時它不是邊際概似的訊息矩陣
  lr_hess <- function(par, emb) {
    if (embed != "learned") stop("lumos: lr_hess() is for learned embeddings", call. = FALSE)
    np <- sum(vapply(par, \(t) t$numel(), 0))
    H <- torch_zeros(c(np, np), dtype = dt64())
    flat <- function(g) torch_cat(lapply(g, \(t) t$reshape(-1L)))
    for (a in starts) {
      tidy(a)
      dat <- slice(a)
      r <- rows(a)
      n <- length(r)
      p <- req(par)
      m <- take(emb$m, r)$detach()$requires_grad_(TRUE)
      s <- take(emb$s, r)$detach()$requires_grad_(TRUE)
      with_enable_grad({
        y <- -learned_unit(p, m, s, dat, nd_of(r))$sum()
        gg <- um_grad(y, c(unname(p), list(m, s)), graph = TRUE)
        k <- length(p)
        g_th <- flat(gg[seq_len(k)])
        g_e <- torch_cat(list(gg[[k + 1L]]$reshape(c(n, -1L)), gg[[k + 2L]]$reshape(c(n, -1L))), dim = 2L)
        q <- g_e$shape[2L]
        Hte <- torch_zeros(c(np, n, q), dtype = dt64())
        for (i in seq_len(np)) {
          h <- um_grad(g_th[i], c(unname(p), list(m, s)), graph = FALSE)
          H[i, ] <- H[i, ] + flat(h[seq_len(k)])$detach()
          Hte[i, , ] <- torch_cat(list(h[[k + 1L]]$reshape(c(n, -1L)), h[[k + 2L]]$reshape(c(n, -1L))), dim = 2L)$detach()
        }
        Hee <- torch_zeros(c(n, q, q), dtype = dt64())
        for (j in seq_len(q)) {
          h <- um_grad(g_e[, j]$sum(), list(m, s), graph = FALSE)
          Hee[, j, ] <- torch_cat(list(h[[1L]]$reshape(c(n, -1L)), h[[2L]]$reshape(c(n, -1L))), dim = 2L)$detach()
        }
      })
      B <- Hte$permute(c(2L, 3L, 1L))
      Hs <- 0.5 * (Hee + Hee$transpose(2L, 3L))
      # 只取有效變分參數子空間（中心 m 與 s 的下三角）檢驗正定性，避免未收斂單位的負特徵值反方向放大資訊矩陣
      ev_e <- linalg_eigvalsh(Hs)
      if (as.logical((ev_e$min()$item() < -1e-6 * max(1, as.numeric(ev_e$abs()$max()$item()))))) {
        stop("lumos: unit variational Hessian is not positive semidefinite (learned embeddings may not have converged)", call. = FALSE)
      }
      H <- H - torch_matmul(B$transpose(2L, 3L), torch_matmul(linalg_pinv(Hs, hermitian = TRUE), B))$sum(dim = 1L)
    }
    if (!is.null(prior)) {
      p <- req(par)
      with_enable_grad({
        g <- flat(um_grad(prior(p), unname(p), graph = TRUE))
        for (i in seq_len(np)) H[i, ] <- H[i, ] + flat(um_grad(g[i], unname(p)))$detach()
      })
    }
    0.5 * (H + H$t())
  }
  # 通用的逐塊走訪：每塊建好帶圖的目標 y（兩步帶圖 Newton，前三階導數正確），呼叫 fun(y, p)
  # fun 回傳張量的 list，各塊相加。先驗項也會走一次（cx 是 NULL）。給 ψ 層用
  pass <- function(par, fun) {
    if (embed != "solved") stop("lumos: pass() is for solved embeddings", call. = FALSE)
    acc <- NULL
    add <- function(r) acc <<- if (is.null(acc)) r else Map(`+`, acc, r)
    for (a in starts) {
      tidy(a)
      dat <- slice(a)
      p <- req(par)
      sv <- with_enable_grad(solved(p, rows(a), dat, 2L))
      e <- sv$e
      # cx：這一塊的節點（帶圖，跟著參數移動）、節點的對數權重、以及在任意節點上算 lj 的函數。給固定節點的算法用
      # 有類別時不給（cx 是 NULL），ψ 層就走逐元素的 Hessian
      cx <- if (nc == 1L && !isTRUE(nodes$per_unit)) list(dat = dat, e = e, ell = function(pp, x) lj(pp, x, dat),
        x = function() e$c$unsqueeze(2L) + torch_einsum("sj,nkj->nsk", list(nodes$z$reshape(c(nodes$M * nodes$K, nodes$d)), e$A)),
        lw = nodes$logw$reshape(-1L))
      add(lapply(with_enable_grad(fun(sv$y, p, cx)), \(t) t$detach()))
    }
    if (!is.null(prior)) {
      p <- req(par)
      add(lapply(with_enable_grad(fun(prior(p), p, NULL)), \(t) t$detach()))
    }
    acc
  }
  list(eval = eval, hess = hess, lr_hess = lr_hess, pass = pass, unit_values = unit_values, state = st, embed = embed, nodes = nodes, n_unit = n_unit, d = d, objective = nodes$objective, n_class = nc)
}

# 把具名張量 list 和向量互轉，給 optim() 用
# reshape(-1)：照 torch 的列優先順序攤平，和 lumos_unpack() 的 reshape 一致（as.numeric() 對矩陣是行優先）
lumos_pack <- function(lst) unlist(lapply(lst, \(t) as.numeric(t$detach()$reshape(-1L)$cpu())), use.names = FALSE)
lumos_unpack <- function(x, like) {
  out <- list()
  at <- 0L
  for (nm in names(like)) {
    n <- like[[nm]]$numel()
    out[[nm]] <- um_t(x[at + seq_len(n)])$reshape(like[[nm]]$shape)
    at <- at + n
  }
  out
}
# on_eval(f, n_eval)：每次求值之後呼叫，給流程層的 callback 用；支援參數下界 lower 與上界 upper
# 外層最佳化器：optim 的 L-BFGS-B（預設）或 nlminb（PORT）。兩者都收界。回傳 optim 的欄位格式
# E06（2026-12-21）：nlminb 在 DSEM、旗艦型 c 快 19 到 33%，簡單模式慢約 1.8 倍，終點目標值相同
# parscale：參數的典型尺度（optim 的意義），NULL 是全部 1
um_run_optim <- function(x0, fn, gr, lo, hi, maxit, optimizer = "lbfgsb", parscale = NULL) {
  optimizer <- match.arg(optimizer, c("lbfgsb", "nlminb"))
  ps <- parscale %||% rep(1, length(x0))
  if (optimizer == "lbfgsb") {
    return(optim(x0, fn, gr, method = "L-BFGS-B", lower = lo, upper = hi, control = list(maxit = maxit, factr = 1e5, parscale = ps)))
  }
  o <- stats::nlminb(x0, fn, gr, scale = 1 / ps, lower = lo, upper = hi, control = list(iter.max = maxit, eval.max = 2L * maxit))
  list(par = o$par, value = o$objective, convergence = o$convergence, message = o$message,
    counts = c("function" = o$evaluations[[1L]], gradient = o$evaluations[[2L]]))
}

um_optim <- function(eng, par, emb = NULL, maxit = 500L, on_eval = NULL, lower = -Inf, upper = Inf, optimizer = "lbfgsb") {
  like <- c(par, if (eng$embed == "learned") emb)
  k <- length(par)
  last <- new.env()
  both <- function(x) {
    if (!identical(x, last$x)) {
      al <- lumos_unpack(x, like)
      # 試探步出錯或不是有限值：大懲罰值、零梯度，讓 L-BFGS-B 縮步長（同 um_optim_cpp()）
      r <- tryCatch(eng$eval(al[seq_len(k)], if (eng$embed == "learned") al[-seq_len(k)], grad = TRUE), error = \(e) NULL)
      g <- if (!is.null(r)) lumos_pack(c(r$g_par, r$g_emb))
      if (is.null(r) || !is.finite(r$f) || length(g) != length(x) || any(!is.finite(g))) {
        last$x <- x
        last$f <- um_penalty
        last$g <- numeric(length(x))
        return(last)
      }
      last$x <- x
      last$f <- r$f
      last$g <- g
      last$n <- (if (is.null(last$n)) 0L else last$n) + 1L
      if (!is.null(on_eval)) on_eval(r$f, last$n)
    }
    last
  }
  x0 <- lumos_pack(like)
  np <- length(lumos_pack(par))
  ne <- length(x0) - np
  lo_p <- if (is.null(lower) || length(lower) == 0L) rep(-Inf, np) else rep_len(as.numeric(lower), np)
  hi_p <- if (is.null(upper) || length(upper) == 0L) rep(Inf, np) else rep_len(as.numeric(upper), np)
  lo <- c(lo_p, rep(-Inf, ne))
  hi <- c(hi_p, rep(Inf, ne))
  x0 <- pmin(pmax(x0, lo), hi)
  # 學的 embedding：外層參數的梯度與曲率約和單位數 N 成正比，每個單位的 embedding 是 O(1)。不調尺度時
  # L-BFGS-B 在大 N 會停在錯的點（E10：N = 20000 一題的 a 壓到 0、回報收斂）。外層參數的尺度設成 1 / sqrt(N)
  # （曲率的 -1/2 次方，對角前置條件），embedding 維持 1（E28）
  ps <- NULL
  if (eng$embed == "learned" && ne > 0L) {
    n_u <- tryCatch(as.integer(emb[[1L]]$size(1L)), error = \(e) NA_integer_)
    if (!is.na(n_u) && n_u > 1L) ps <- c(rep(1 / sqrt(n_u), np), rep(1, ne))
  }
  o <- um_run_optim(x0, \(x) both(x)$f, \(x) both(x)$g, lo, hi, maxit, optimizer, ps)
  if (identical(both(o$par)$f, um_penalty)) {
    stop("lumos: the outer optimizer ended at a point where the objective cannot be evaluated", call. = FALSE)
  }
  al <- lumos_unpack(o$par, like)
  list(par = al[seq_len(k)], emb = if (eng$embed == "learned") al[-seq_len(k)], value = o$value, convergence = o$convergence,
    counts = o$counts)
}

# 三明治標準誤：V = H⁻¹ B H⁻¹，B = Σ_i g_i g_iᵀ，g_i 是單位 i 的貢獻對參數的梯度。目標不是邊際概似（Laplace、ELBO、IWAE）時用它（對抗審查 M5）
# g_i 用每個單位的值做中央差分：2 × (參數個數) 次不帶梯度的求值，不需要每個單位各做一次反向
# eng 要有 unit_values(par)（R 引擎）。H 是目標的 Hessian（含先驗），矩陣。回傳的 g_sum 是 Σ_i g_i，可以和引擎的梯度對照
um_sandwich <- function(eng, par, H, h = 1e-4, lower = -Inf, upper = Inf) {
  if (!is.function(eng$unit_values)) stop("lumos: the sandwich needs an engine with unit_values() (the R engine)", call. = FALSE)
  x <- lumos_pack(par)
  lo <- rep_len(as.numeric(lower), length(x))
  up <- rep_len(as.numeric(upper), length(x))
  n_u <- as.integer(eng$n_unit %||% length(eng$unit_values(par)))
  # central differences; one-sided where a step would leave the bounds
  G <- matrix(vapply(seq_along(x), \(i) {
    hi <- h * (1 + abs(x[i]))
    a <- min(x[i] + hi, up[i])
    b <- max(x[i] - hi, lo[i])
    (eng$unit_values(lumos_unpack(replace(x, i, a), par)) - eng$unit_values(lumos_unpack(replace(x, i, b), par))) / (a - b)
  }, numeric(n_u)), nrow = n_u)
  B <- crossprod(G)
  Hi <- solve(as.matrix(H))
  V <- Hi %*% B %*% Hi
  list(vcov = V, se = sqrt(diag(V)), B = B, g_sum = colSums(G), se_naive = sqrt(diag(Hi)))
}


# d = 0 引擎（無單位層潛在變項）：涵蓋純外層 MLE/MAP、純 laplace()（透過 pass() 接 um_psi），
# 以及純離散潛在類別 enumerate()（lj 為類別函數 list，各回傳 [n_unit, 1]）。
# 除錯：LUMOS_DEBUG_MEM 設了就印目前與峰值的常駐記憶體（Linux /proc）
um_dbg_mem <- function(tag) {
  if (!nzchar(Sys.getenv("LUMOS_DEBUG_MEM")) || !file.exists("/proc/self/status")) return(invisible())
  s <- readLines("/proc/self/status")
  g <- function(k) as.numeric(gsub("[^0-9]", "", grep(k, s, value = TRUE))) / 1024
  message(sprintf("[mem] %-26s rss %6.0f MB  peak %6.0f MB", tag, g("^VmRSS"), g("^VmHWM")))
}

um_engine_d0 <- function(lj = NULL, data = list(), prior = NULL, n_unit = 0L, nz_pattern = NULL) {
  ljs <- if (is.null(lj)) NULL else if (is.function(lj)) list(lj) else lj
  has_cls <- !is.null(ljs) && length(ljs) > 0L
  if (has_cls) {
    if (is.null(n_unit) || n_unit < 1L) n_unit <- data[[1L]]$shape[1L]
    um_check_data(data, n_unit)
  }
  zero_u <- if (has_cls) torch_zeros(c(as.integer(n_unit), 1L, 1L), dtype = dt64()) else NULL

  eval_t <- function(p) {
    val <- if (has_cls) {
      if (length(ljs) == 1L) {
        out1 <- ljs[[1L]](p, zero_u, data)
        if (out1$ndim == 3L) {
          torch_logsumexp(out1$squeeze(3L), dim = 2L)$sum()$neg()
        } else if (out1$ndim == 2L && out1$shape[2L] > 1L) {
          torch_logsumexp(out1, dim = 2L)$sum()$neg()
        } else {
          out1$squeeze(2L)$sum()$neg()
        }
      } else {
        cls <- torch_stack(lapply(ljs, \(f) f(p, zero_u, data)$squeeze(2L)), dim = 2L)
        torch_logsumexp(cls, dim = 2L)$sum()$neg()
      }
    } else {
      torch_zeros(1L, dtype = dt64())$squeeze(1L)
    }
    if (!is.null(prior)) val <- val + prior(p)
    val$reshape(integer(0))
  }

  pass <- function(par, fn) {
    p <- lapply(par, \(t) t$detach()$clone()$requires_grad_(TRUE))
    y <- with_enable_grad(eval_t(p))
    with_enable_grad(fn(y, p, NULL))
  }

  eval <- function(par, emb = NULL, grad = TRUE) {
    if (!grad) {
      f <- with_no_grad(as.numeric(eval_t(par)$item()))
      return(list(f = f, g_par = NULL, g_emb = NULL))
    }
    p <- lapply(par, \(t) t$detach()$clone()$requires_grad_(TRUE))
    y <- with_enable_grad(eval_t(p))
    gp <- um_grad(y, unname(p))
    list(f = as.numeric(y$detach()$item()), g_par = stats::setNames(gp, names(par)), g_emb = NULL)
  }

  hess <- function(par, of = names(par)) {
    p_of <- par[of]
    x0 <- torch_cat(lapply(unname(p_of), \(t) t$detach()$reshape(-1L)))
    if (x0$numel() == 0L) return(torch_zeros(c(0L, 0L), dtype = dt64()))
    if (requireNamespace("lumos", quietly = TRUE) && isTRUE(lumos_ad_available())) {
      f_of <- function(x) {
        cur <- lapply(par, \(t) t$detach())
        at <- 0L
        for (nm in of) {
          k <- cur[[nm]]$numel()
          cur[[nm]] <- x$narrow(1L, at + 1L, k)$reshape(cur[[nm]]$shape)
          at <- at + k
        }
        eval_t(cur)
      }
      H <- tryCatch(lumos_hessian(f_of)(x0), error = \(e) NULL)
      if (!is.null(H)) return(0.5 * (H + H$t()))
    }
    p <- lapply(par, \(t) t$detach()$clone()$requires_grad_(TRUE))
    y <- with_enable_grad(eval_t(p))
    of_p <- unname(p[of])
    g <- torch_cat(lapply(um_grad(y, of_p, graph = TRUE), \(t) t$reshape(-1L)))
    np <- g$numel()
    H <- torch_zeros(c(np, np), dtype = dt64())
    for (i in seq_len(np)) {
      gi <- um_grad(g[i], of_p)
      H[i, ] <- torch_cat(lapply(gi, \(t) t$reshape(-1L)))
    }
    0.5 * (H + H$t())
  }

  # 延遲錄製 (th, psi) -> scalar 的 lumos_tape：供高維 d = 0 + psi 的二階與三階導數在 C++ 一次完成
  tape_cache <- new.env(parent = emptyenv())
  get_tape <- function(par, th_nm, psi_nm) {
    if (!requireNamespace("lumos", quietly = TRUE) || !isTRUE(lumos_ad_available())) return(NULL)
    key <- paste(c(th_nm, "|", psi_nm), collapse = ",")
    if (exists(key, envir = tape_cache, inherits = FALSE)) return(get(key, envir = tape_cache, inherits = FALSE))
    th0 <- if (length(th_nm)) torch_cat(lapply(unname(par[th_nm]), \(t) t$detach()$reshape(-1L))) else torch_zeros(0L, dtype = dt64())
    ps0 <- if (length(psi_nm)) torch_cat(lapply(unname(par[psi_nm]), \(t) t$detach()$reshape(-1L))) else torch_zeros(0L, dtype = dt64())
    like_par <- lapply(par, \(t) t$detach())
    f_tp <- function(th_v, ps_v) {
      cur <- like_par
      at <- 0L
      for (nm in th_nm) {
        k <- cur[[nm]]$numel()
        cur[[nm]] <- th_v$narrow(1L, at + 1L, k)$reshape(cur[[nm]]$shape)
        at <- at + k
      }
      at <- 0L
      for (nm in psi_nm) {
        k <- cur[[nm]]$numel()
        cur[[nm]] <- ps_v$narrow(1L, at + 1L, k)$reshape(cur[[nm]]$shape)
        at <- at + k
      }
      eval_t(cur)
    }
    um_dbg_mem("tape: before")
    tp <- tryCatch(
      lumos_tape(f_tp, list(th0$clone()$requires_grad_(TRUE), ps0$clone()$requires_grad_(TRUE)), check = TRUE),
      error = \(e) NULL
    )
    um_dbg_mem("tape: recorded")
    assign(key, tp, envir = tape_cache)
    tp
  }

  fgh_psi <- function(par, psi_nm) {
    th_nm <- setdiff(names(par), psi_nm)
    tp <- get_tape(par, th_nm, psi_nm)
    if (!is.null(tp)) {
      th_v <- if (length(th_nm)) torch_cat(lapply(unname(par[th_nm]), \(t) t$detach()$reshape(-1L))) else torch_zeros(0L, dtype = dt64())
      ps_v <- torch_cat(lapply(unname(par[psi_nm]), \(t) t$detach()$reshape(-1L)))
      ps_r <- ps_v$clone()$requires_grad_(TRUE)
      y <- with_enable_grad(tp(th_v, ps_r))
      g <- um_grad(y, list(ps_r))[[1L]]
      H <- hess_psi(tp, th_v, ps_v, paste(c(th_nm, "|", psi_nm), collapse = ","))
      return(list(f = y$detach(), g = g$detach(), H = H))
    }
    p <- lapply(par, \(t) t$detach()$clone()$requires_grad_(TRUE))
    y <- with_enable_grad(eval_t(p))
    g <- torch_cat(lapply(um_grad(y, unname(p[psi_nm])), \(t) t$reshape(-1L)))
    H <- hess(par, of = psi_nm)
    list(f = y$detach(), g = g$detach(), H = H$detach())
  }

  # ½ tr(W ∂H) 只需要 H 的非零元素。H 在 ψ 上通常很稀疏（golden 的 d = 0 案例中位數 2% 非零，多數是對角），
  # 所以用 H 的稀疏型樣把欄著色（Curtis-Powell-Reid：同色的欄沒有共同的非零列），每色一次帶圖的 Hessian 乘向量，
  # 取代對每個 ψ 元素各一次的稠密 Hessian。稠密的欄（共用的 ψ 被所有資料讀到）各自一色，它們所在的列不參與著色，
  # 該處元素由對稱性從稠密欄取得（權重加倍）。第一次使用時和稠密算法比對，不一致或顏色數超過 q / 2 就不用
  colour_cache <- new.env(parent = emptyenv())
  lg_checked <- new.env(parent = emptyenv())
  n_dense_probe <- 0L
  resolve_nz_pattern <- function(pat, q) {
    if (is.null(pat) || q < 1L) return(NULL)
    if (is.matrix(pat) && nrow(pat) == q && ncol(pat) == q) {
      nz <- (pat != 0)
      nz[is.na(nz)] <- FALSE
      nz <- nz | t(nz)
      diag(nz) <- TRUE
      return(nz)
    }
    if (inherits(pat, "sparseMatrix") && nrow(pat) == q && ncol(pat) == q) {
      nz <- as.matrix(pat != 0)
      nz[is.na(nz)] <- FALSE
      nz <- nz | t(nz)
      diag(nz) <- TRUE
      return(nz)
    }
    if (is.list(pat) && identical(as.integer(pat$q %||% -1L), as.integer(q)) && !is.null(pat$i) && !is.null(pat$j)) {
      ii <- as.integer(pat$i)
      jj <- as.integer(pat$j)
      ok <- !is.na(ii) & !is.na(jj) & ii >= 1L & ii <= q & jj >= 1L & jj <= q
      nz <- matrix(FALSE, q, q)
      if (any(ok)) {
        nz[cbind(ii[ok], jj[ok])] <- TRUE
        nz[cbind(jj[ok], ii[ok])] <- TRUE
      }
      diag(nz) <- TRUE
      return(nz)
    }
    NULL
  }
  colour_plan <- function(tp, th_v, ps_v, key) {
    if (exists(key, envir = colour_cache, inherits = FALSE)) return(get(key, envir = colour_cache, inherits = FALSE))
    plan <- NULL
    if (!nzchar(Sys.getenv("LUMOS_NO_COLOUR"))) {
      # 若上層已提供靜態稀疏型樣 nz_pattern，先直接著色並用 3 個擬隨機向量 HVP 驗收（略過昂貴的擾動點稠密 H）。
      # 未提供、驗收不通過或太密時，自動退回擾動點求一次稠密 H 探測。
      um_dbg_mem("plan: before")
      q <- ps_v$numel()
      jit <- function(v, s) if (v$numel()) v + torch_sin(torch_arange(1, v$numel(), dtype = v$dtype, device = v$device) * 12.9898 + 78.233) * s else v
      th_j <- jit(th_v, 0.05)
      ps_j <- jit(ps_v, 0.3)
      good <- function(pl) {
        ok <- !is.null(pl) && colour_ok(pl, tp, th_v, ps_v) && colour_ok(pl, tp, th_j, ps_j)
        if (ok) pl$check <- list(th = th_j, ps = ps_j)
        if (ok) pl
      }
      nz_hint <- resolve_nz_pattern(nz_pattern, q)
      if (!is.null(nz_hint)) {
        cand <- colour_make(nz_hint, ps_v$device)
        plan <- good(cand)
        if (!is.null(plan)) {
          plan$source <- "hint"
          um_dbg_mem("plan: hint ok")
        }
      }
      if (is.null(plan)) {
        n_dense_probe <<- n_dense_probe + 1L
        Hj <- tryCatch(as.matrix(hess_dense_chunked(tp, th_j, ps_j)$cpu()), error = \(e) NULL)
        um_dbg_mem("plan: dense H")
        if (!is.null(Hj) && all(is.finite(Hj))) {
          first <- colour_make(Hj != 0, ps_v$device)
          plan <- good(first)
          if (!is.null(plan)) plan$source <- "dense"
          # 型樣變大只會需要更多顏色：第一個型樣就太密時不必再試
          if (is.null(plan) && !is.null(first)) {
            n_dense_probe <<- n_dense_probe + 1L
            Hm <- as.matrix(hess_dense_chunked(tp, th_v, ps_v)$cpu())
            plan <- good(colour_make(Hm != 0 | Hj != 0, ps_v$device))
            if (!is.null(plan)) plan$source <- "dense"
          }
        }
      }
      um_dbg_mem("plan: checked")
    }
    assign(key, plan, envir = colour_cache)
    plan
  }
  colour_info <- function() {
    ks <- ls(envir = colour_cache, all.names = TRUE)
    if (length(ks) == 0L) return(NULL)
    pl <- get(ks[1L], envir = colour_cache, inherits = FALSE)
    if (is.null(pl)) {
      return(list(used = FALSE, source = "none", nc = NA_integer_, n_dense_probe = n_dense_probe))
    }
    list(used = TRUE, source = pl$source %||% "dense", nc = as.integer(pl$nc), n_dense_probe = n_dense_probe)
  }
  # 由非零型樣 nz 著色。顏色數超過 q / 2 時回傳 NULL
  colour_make <- function(nz, device) {
    q <- nrow(nz)
    D <- which(colSums(nz) > max(8, 0.1 * q))
    nzc <- nz
    nzc[D, ] <- FALSE
    nzc[, D] <- FALSE
    diag(nzc) <- TRUE
    col <- integer(q)
    used <- list()
    for (j in setdiff(seq_len(q), D)) {
      r <- which(nzc[, j])
      k <- 1L
      while (k <= length(used) && any(used[[k]][r])) k <- k + 1L
      if (k > length(used)) used[[k]] <- logical(q)
      used[[k]][r] <- TRUE
      col[j] <- k
    }
    col[D] <- length(used) + seq_along(D)
    nc <- max(col, 0L)
    if (nc == 0L || nc > q / 2) return(NULL)
    take <- nzc
    take[, D] <- TRUE
    J <- matrix(0L, q, nc)
    for (j in seq_len(q)) J[take[, j], col[j]] <- j
    wt <- matrix(0, q, nc)
    wt[J > 0] <- 1
    if (length(D)) wt[-D, col[D]] <- 2 * wt[-D, col[D]]
    S <- vapply(seq_len(nc), \(k) as.numeric(col == k), numeric(q))
    # H 本身由各色的 Hessian 乘向量組回：第 k 色的乘積在列 i 的值是欄 J[i, k] 的元素；稠密欄的列（D）在其他欄
    # 沒有取到，由對稱性從稠密欄補
    ii <- which(J > 0L)
    rc <- cbind(row(J)[ii], J[ii])
    filled <- matrix(FALSE, q, q)
    filled[rc] <- TRUE
    # um_t()：張量要有自己的記憶體（2026-12-21 又遇到一次：S 在求值之間變成 0，結果每次不同）
    list(nc = nc, J = J, wt = wt, S = um_t(matrix(S, q, nc))$to(device = device),
      h_idx = list(rc = rc, kr = cbind(col(J)[ii], row(J)[ii]), fill_t = which(!filled)))
  }
  # 檢查用的固定向量 [q, k]：元素大小 0.5 到 1.5、正負不定，和參數的排列無關
  probe <- function(q, k = 3L) {
    f <- (sin(outer(seq_len(q) * 12.9898, seq_len(k) * 78.233, `+`)) * 43758.5453) %% 1
    (0.5 + f) * ifelse(floor(f * 1024) %% 2 == 0, 1, -1)
  }
  # 著色組回的 H 對不對：和自動微分的 H v 比，v 是上面的向量。漏掉或放錯的元素都會讓乘積不同，
  # 只要 3 次 Hessian 乘向量，不必求稠密的 H（q 次）
  colour_ok <- function(plan, tp, th_v, ps_v) {
    V <- probe(ps_v$numel())
    H <- as.matrix(hess_colour(plan, tp, th_v, ps_v)$cpu())
    ps_r <- ps_v$clone()$requires_grad_(TRUE)
    HV <- with_enable_grad({
      g <- um_grad(tp(th_v, ps_r), list(ps_r), graph = TRUE)[[1L]]
      if (!g$requires_grad) return(all(H == 0))
      lumos_batched_grad(g, ps_r, um_t(t(V))$to(device = ps_v$device), retain_graph = TRUE)$detach()
    })
    d <- max(abs(H %*% V - t(as.matrix(HV$cpu()))))
    is.finite(d) && d <= 1e-8 * (1 + max(abs(H)))
  }
  # 著色後的 ½ tr(W H)，留在圖上
  half_tr_colour <- function(plan, Wd, g, ps_r) {
    Wm <- as.matrix(Wd$cpu())
    Wc <- matrix(0, nrow(plan$J), plan$nc)
    i <- which(plan$J > 0)
    Wc[i] <- Wm[cbind(row(plan$J)[i], plan$J[i])] * plan$wt[i]
    Wc <- um_t(Wc)$to(device = g$device)
    # nc 個 Hessian 乘向量一次批次反傳（帶圖），取代 nc 次各自帶圖的反傳
    HV <- lumos_batched_grad(g, ps_r, plan$S$t()$contiguous(), retain_graph = TRUE, create_graph = TRUE)   # [nc, q]
    (HV * Wc$t())$sum() * 0.5
  }

  # 稠密的 ψ Hessian，分塊求：每塊 block 個方向一次批次反傳。記憶體和 block 成正比，不隨 q 成長
  # （lumos_hessian 一次帶 q 個方向：CCREM 1000 x 30 的 q = 1030 時峰值 3.8 GB，2026-12-22）
  hess_dense_chunked <- function(tp, th_v, ps_v, block = getOption("lumos.hess_block", 64L)) {
    q <- ps_v$numel()
    ps_r <- ps_v$clone()$requires_grad_(TRUE)
    with_enable_grad({
      g <- um_grad(tp(th_v, ps_r), list(ps_r), graph = TRUE)[[1L]]
      if (!g$requires_grad) return(torch_zeros(c(q, q), dtype = ps_v$dtype, device = ps_v$device))
      E <- torch_eye(q, dtype = ps_v$dtype, device = ps_v$device)
      blocks <- split(seq_len(q), ceiling(seq_len(q) / block))
      torch_cat(lapply(blocks, \(ix) lumos_batched_grad(g, ps_r, E[ix, , drop = FALSE], retain_graph = TRUE)$detach()), 1L)
    })
  }
  # 著色計畫組回的 H：nc 次 Hessian 乘向量（一次批次反傳），q 很大而 H 稀疏時取代 q 次
  hess_colour <- function(plan, tp, th_v, ps_v) {
    q <- ps_v$numel()
    ps_r <- ps_v$clone()$requires_grad_(TRUE)
    HV <- with_enable_grad({
      g <- um_grad(tp(th_v, ps_r), list(ps_r), graph = TRUE)[[1L]]
      if (!g$requires_grad) return(torch_zeros(c(q, q), dtype = ps_v$dtype, device = ps_v$device))
      lumos_batched_grad(g, ps_r, plan$S$t()$contiguous(), retain_graph = TRUE)$detach()
    })
    HVm <- as.matrix(HV$cpu())                     # [nc, q]
    Hm <- matrix(0, q, q)
    Hm[plan$h_idx$rc] <- HVm[plan$h_idx$kr]
    Hm[plan$h_idx$fill_t] <- t(Hm)[plan$h_idx$fill_t]
    um_t(0.5 * (Hm + t(Hm)))$to(device = ps_v$device)
  }
  # fgh_psi 的 H：有著色計畫（建立時已檢查過）就用它，沒有就求稠密的
  hess_psi <- function(tp, th_v, ps_v, key) {
    plan <- colour_plan(tp, th_v, ps_v, key)
    if (!is.null(plan)) return(hess_colour(plan, tp, th_v, ps_v))
    H <- hess_dense_chunked(tp, th_v, ps_v)
    (0.5 * (H + H$t()))$detach()
  }

  # half_tr(g, ps_r)：½ tr(W H)，留在圖上。著色的版本是 half_tr_colour()
  laplace_grad_colour <- function(half_tr, tp, th_v, ps_v, Wd) {
    th_r <- th_v$clone()$requires_grad_(TRUE)
    ps_r <- ps_v$clone()$requires_grad_(TRUE)
    with_enable_grad({
      y <- tp(th_r, ps_r)
      g <- um_grad(y, list(ps_r), graph = TRUE)[[1L]]
      ht <- half_tr(g, ps_r)
      # one backward pass over the third-order graph gives both: d(y + ht)/dpsi minus the known g = dy/dpsi
      a2 <- um_grad(y + ht, list(th_r, ps_r))
      a_th <- a2[[1L]]
      a_ps <- a2[[2L]] - g
      v <- torch_matmul(Wd, a_ps$detach())
      b_th <- um_grad((g * v)$sum(), list(th_r))[[1L]]
      as.numeric((a_th - b_th)$cpu())
    })
  }

  laplace_grad <- function(par, psi_nm, W) {
    th_nm <- setdiff(names(par), psi_nm)
    if (length(th_nm) == 0L) return(numeric(0))
    tp <- get_tape(par, th_nm, psi_nm)
    if (is.null(tp)) return(NULL)
    th_v <- torch_cat(lapply(unname(par[th_nm]), \(t) t$detach()$reshape(-1L)))
    ps_v <- torch_cat(lapply(unname(par[psi_nm]), \(t) t$detach()$reshape(-1L)))
    Wd <- W$detach()
    key <- paste(c(th_nm, "|", psi_nm), collapse = ",")
    plan <- colour_plan(tp, th_v, ps_v, key)
    fresh <- !exists(key, envir = lg_checked, inherits = FALSE)
    if (!is.null(plan)) {
      by_plan <- function(W) \(g, ps_r) half_tr_colour(plan, W, g, ps_r)
      if (fresh) {
        # 第一次：把 W 換成 R Rᵀ（每個元素都不為 0），著色的梯度要等於直接由 ½ Σ rᵀ H r 微分的梯度。目前的點與擾動點都查。
        # 只要 2 次帶圖的 Hessian 乘向量，不必帶圖求稠密的 H（q 次）
        R <- probe(ps_v$numel(), 2L)
        Rt <- um_t(t(R))$to(device = ps_v$device)
        Wr <- um_t(tcrossprod(R))$to(device = ps_v$device)
        direct <- function(g, ps_r) (lumos_batched_grad(g, ps_r, Rt, retain_graph = TRUE, create_graph = TRUE) * Rt)$sum() * 0.5
        same <- function(th, ps) {
          a <- laplace_grad_colour(by_plan(Wr), tp, th, ps, Wr)
          b <- laplace_grad_colour(direct, tp, th, ps, Wr)
          all(is.finite(b)) && all(is.finite(a)) && max(abs(a - b)) <= 1e-8 * (1 + max(abs(b)))
        }
        if (!same(th_v, ps_v) || !same(plan$check$th, plan$check$ps)) {
          assign(key, NULL, envir = colour_cache)
          return(laplace_grad_dense(tp, th_v, ps_v, Wd))
        }
        um_dbg_mem("grad check: probes")
        assign(key, TRUE, envir = lg_checked)
      }
      return(laplace_grad_colour(by_plan(Wd), tp, th_v, ps_v, Wd))
    }
    laplace_grad_dense(tp, th_v, ps_v, Wd)
  }

  # ½ tr(W H) 分塊：每塊 block 列的 H 帶圖求出、乘上 W 的那幾列、反傳後放掉圖（和一次帶 q 個方向的
  # lumos_hessian 是同一個量；記憶體和 block 成正比）
  laplace_grad_dense <- function(tp, th_v, ps_v, Wd, block = getOption("lumos.hess_block", 256L)) {
    th_r <- th_v$clone()$requires_grad_(TRUE)
    ps_r <- ps_v$clone()$requires_grad_(TRUE)
    q <- ps_v$numel()
    a <- with_enable_grad({
      y_g <- tp(th_r, ps_r)
      g <- um_grad(y_g, list(ps_r), graph = TRUE)[[1L]]
      if (!g$requires_grad) return(NULL)
      acc <- um_grad(y_g, list(th_r, ps_r))
      acc[[2L]] <- torch_zeros_like(ps_r)
      E <- torch_eye(q, dtype = ps_v$dtype, device = ps_v$device)
      for (ix in split(seq_len(q), ceiling(seq_len(q) / block))) {
        Hb <- lumos_batched_grad(g, ps_r, E[ix, , drop = FALSE], retain_graph = TRUE, create_graph = TRUE)
        gb <- um_grad((Wd[ix, , drop = FALSE] * Hb)$sum() * 0.5, list(th_r, ps_r))
        acc[[1L]] <- acc[[1L]] + gb[[1L]]
        acc[[2L]] <- acc[[2L]] + gb[[2L]]
        # R torch 的張量要等 R 回收才放掉：不收的話每塊的圖會一直累積（CCREM 1000 x 30 多 760 MB）
        rm(Hb, gb)
        gc(verbose = FALSE)
      }
      acc
    })
    if (is.null(a)) return(NULL)
    a_th <- a[[1L]]
    a_ps <- a[[2L]]
    v <- torch_matmul(Wd, a_ps$detach())
    th_r2 <- th_v$clone()$requires_grad_(TRUE)
    ps_r2 <- ps_v$clone()$requires_grad_(TRUE)
    gp <- with_enable_grad(um_grad(tp(th_r2, ps_r2), list(ps_r2), graph = TRUE)[[1L]])
    b_th <- um_grad((gp * v)$sum(), list(th_r2))[[1L]]
    as.numeric((a_th - b_th)$cpu())
  }

  list(eval = eval, eval_t = eval_t, pass = pass, hess = hess, fgh_psi = fgh_psi, laplace_grad = laplace_grad,
       colour_info = colour_info,
       d = 0L, n_unit = as.integer(n_unit), embed = "solved", objective = "mml",
       nodes = list(M = 1L, K = 1L, d = 0L), backend = "r")
}

# exp-advb：整個迴圈在 lumos 的 C++ 裡跑（2026-12-18）。一份重播步驟、資料當輸入、多執行緒、ψ 層逐列
# 需要 lumos 的副本（lumos_unit_marginal_data()，還沒進 repo）。只支援解的 embedding。多組節點時不用逐列算法
# 回傳的物件和 R 版的用法相同：eval(par)、se(par)，有 ψ 時是 Laplace 過的目標
# embed = "learned"：每個單位的中心與尺度是參數，回傳的 eval(par, emb, grad) 和 R 引擎學的版本相同，可以交給 um_optim()
lumos_um_engine <- function(lj, data, d, nodes, par, psi = character(), chunk = 2000L, prior = NULL, threads = 1L, rows = TRUE,
                            embed = c("solved", "learned"), allow_unbounded = FALSE, n_class = 1L) {
  embed <- match.arg(embed)
  n_class <- as.integer(n_class %||% 1L)
  if (is.na(n_class) || n_class < 1L) stop("lumos: `n_class` must be >= 1", call. = FALSE)
  if (embed == "learned") {
    if (length(psi)) stop("lumos: the psi layer needs solved embeddings", call. = FALSE)
    um_guard_learned(nodes, allow_unbounded)
  }
  chunk <- um_chunk_size(chunk)
  um_check_data(data)
  um <- lumos_unit_marginal_data
  # 多組節點（ELBO、IWAE）：節點排成一組接一組，C++ 端先在組內 logsumexp，再用 wm 加權。需要有 wm 引數的 lumos 副本
  several <- nodes$M > 1L
  if (several && !("wm" %in% names(formals(um)))) stop("lumos: this lumos takes one node set (M = 1) only", call. = FALSE)
  th <- setdiff(names(par), psi)
  like_p <- par[th]
  like_s <- par[psi]
  vec <- function(lst) if (length(lst)) torch_cat(lapply(unname(lst), \(t) t$reshape(-1L))) else torch_zeros(0L, dtype = dt64())
  # 在重播步驟裡把向量拆回具名的張量。大小是參數的大小，和人數無關
  unvec <- function(v, like) {
    out <- list()
    at <- 0L
    for (nm in names(like)) {
      k <- like[[nm]]$numel()
      out[[nm]] <- v$narrow(1L, at + 1L, k)$reshape(like[[nm]]$shape)
      at <- at + k
    }
    out
  }
  nd <- names(data)
  # lj 是 list 時一個潛在類別一個函數：每個類別各自解眾數、各自放節點
  # lj 是單一函數且 n_class > 1 時，單一向量化磁帶直接吃 u [n, C, Q, d] 回傳 [n, C, Q]
  ljs <- if (is.function(lj)) list(lj) else lj
  if ((length(ljs) > 1L || n_class > 1L) && embed == "learned") stop("lumos: latent classes need solved embeddings", call. = FALSE)
  if (n_class > 1L && length(ljs) == 1L) {
    l1 <- ljs[[1L]]
    flat <- function(p, s, u, ...) l1(c(unvec(p, like_p), unvec(s, like_s)), u$permute(c(2L, 3L, 1L, 4L)), stats::setNames(list(...), nd))
  } else {
    flats <- lapply(ljs, \(l) function(p, s, u, ...) l(c(unvec(p, like_p), unvec(s, like_s)), u$permute(c(2L, 1L, 3L)), stats::setNames(list(...), nd)))
    flat <- if (length(flats) == 1L) flats[[1L]] else flats
  }
  extra <- if (!is.null(prior)) function(p, s) prior(c(unvec(p, like_p), unvec(s, like_s)))
  # 共用節點：[d, Q] 與 [Q]。每個單位各自的節點：[N, d, Q] 與 [N, Q]（需要收這種形狀的 lumos 副本）
  shift <- NULL
  if (isTRUE(nodes$per_unit) && um_nodes_n(nodes) != data[[1L]]$shape[1L]) {
    stop("lumos: per-unit nodes were made for ", um_nodes_n(nodes), " units, the data have ", data[[1L]]$shape[1L], call. = FALSE)
  }
  # 平移的節點表：有 shift 引數的 lumos 副本每塊自己算節點。沒有的話在這裡整份算出來
  if (isTRUE(nodes$lazy) && !("shift" %in% names(formals(um)))) nodes <- um_nodes_at(nodes)
  if (isTRUE(nodes$lazy)) {
    zq <- nodes$base$t()$contiguous()
    lw <- torch_full(nodes$M * nodes$K, -log(nodes$K), dtype = dt64())
    shift <- nodes$shift$contiguous()
  } else if (isTRUE(nodes$per_unit)) {
    nu <- data[[1L]]$shape[1L]
    zq <- nodes$z$reshape(c(nu, nodes$M * nodes$K, nodes$d))$transpose(2L, 3L)$contiguous()
    lw <- nodes$logw$reshape(c(nu, nodes$M * nodes$K))$contiguous()
  } else {
    zq <- nodes$z$reshape(c(nodes$M * nodes$K, nodes$d))$t()$contiguous()
    lw <- nodes$logw$reshape(-1L)
  }
  args <- list(flat, data, zq, lw, vec(like_p), if (length(psi)) vec(like_s), chunk = chunk, extra = extra, threads = threads, rows = rows, n_class = n_class)
  if (several) args$wm <- nodes$wm
  if (!is.null(shift)) {
    args$shift <- shift
    if ("shift_scale" %in% names(formals(um))) args$shift_scale <- nodes$scale %||% 1
  }
  num <- function(t) as.numeric(t$detach())
  q <- length(lumos_pack(like_s))
  # 包裝一個 C++ 把手 f。clone(threads)：共用同一份錄好的步驟與資料、自己一份眾數快取的副本
  # （lumos_unit_marginal_clone()；多條鏈只錄一次帶）
  wrap <- function(f) {
    out <- list(psi = psi, th = th, backend = "lumos_cpp", objective = nodes$objective)
    if (embed == "learned") {
      out$embed <- "learned"
      out$eval <- function(par, emb = NULL, grad = TRUE) {
        r <- f(if (grad) "learned" else "learned_f", vec(par[th]), M = list(emb$m, emb$s))
        list(f = num(r[[1L]]), g_par = if (grad) lumos_unpack(num(r[[2L]]), like_p), g_emb = if (grad) list(m = r[[3L]], s = r[[4L]]))
      }
      out$clone <- function(threads = NULL) wrap(lumos_unit_marginal_clone(f, threads = threads))
      return(out)
    }
    if (!q) {
      out$eval <- function(par, grad = TRUE) {
        p <- vec(par[th])
        if (grad) {
          r <- f("fgp", p)
          list(f = num(r[[1L]]), g = num(r[[2L]]))
        } else {
          list(f = num(f("f", p)[[1L]]), g = NULL)
        }
      }
      # fixed = TRUE：節點固定、逐列的 Hessian（需要有 "hess_fixed" 模式的 lumos 副本。做不到的塊自動退回一般算法）
      # 較新的副本另外回傳「用了節點固定算法的塊數、總塊數」，由 hess_used() 取得（上一次 fixed = TRUE 的呼叫）
      used <- NULL
      out$hess <- function(par, fixed = FALSE) {
        r <- f(if (fixed) "hess_fixed" else "hess", vec(par[th]))
        used <<- if (fixed && length(r) > 1L) as.numeric(r[[2L]])
        r[[1L]]
      }
      out$hess_used <- function() used
      out$hess_why <- function() lumos_unit_marginal_rows_why(f, 0L)
      out$um_fn <- f
      out$vec <- vec
      out$like_p <- like_p
      out$like_s <- like_s
      out$clone <- function(threads = NULL) wrap(lumos_unit_marginal_clone(f, threads = threads))
      return(out)
    }
    # ψ 層：直接呼叫 C++ 端的阻尼 Newton Laplace（"laplace_psi" / "laplace_psi_f"），零 R/C++ 來回
    out$eval <- function(par, grad = TRUE) {
      p <- vec(par[th])
      s <- vec(par[psi])
      rk <- f(if (grad) "laplace_psi" else "laplace_psi_f", p, s)
      if (grad) {
        par[psi] <- lumos_unpack(num(rk[[3L]]), like_s)
        list(f = num(rk[[1L]]), g = num(rk[[2L]]), par = par, H = rk[[4L]])
      } else {
        par[psi] <- lumos_unpack(num(rk[[2L]]), like_s)
        list(f = num(rk[[1L]]), par = par, H = rk[[3L]])
      }
    }
    out$um_fn <- f
    out$rows_why <- function() lumos_unit_marginal_rows_why(f, 1L)
    out$vec <- vec
    out$like_p <- like_p
    out$like_s <- like_s
    out$clone <- function(threads = NULL) wrap(lumos_unit_marginal_clone(f, threads = threads))
    out
  }
  f0 <- do.call(um, args)
  # 閉包只需要 f 與參數的形狀；資料已在 C++ 把手裡，不留 R 端的 args（存檔時少一份資料）
  rm(args, zq, lw, shift)
  wrap(f0)
}

# optim 走非 ψ 的參數，給 C++ 引擎用（有沒有 ψ 都可以）；支援下界 lower、上界 upper 與 free 遮罩（FALSE 固定在 par 的值）
um_optim_cpp <- function(eng, par, maxit = 500L, on_eval = NULL, lower = -Inf, upper = Inf, free = NULL, optimizer = "lbfgsb") {
  # outer parameters: the engine's th, or (R psi engines, um_psi()) every parameter that is not in psi
  th <- eng$th %||% setdiff(names(par), eng$psi %||% character())
  x0 <- lumos_pack(par[th])
  P <- length(x0)
  if (is.null(free)) free <- rep(TRUE, P)
  if (length(free) != P) stop("lumos: `free` must match the number of outer parameters", call. = FALSE)
  lo <- if (is.null(lower) || length(lower) == 0L) rep(-Inf, P) else rep_len(as.numeric(lower), P)
  hi <- if (is.null(upper) || length(upper) == 0L) rep(Inf, P) else rep_len(as.numeric(upper), P)
  if (any(!free) && (any(x0[!free] < lo[!free]) || any(x0[!free] > hi[!free]))) {
    stop("lumos: fixed parameter value lies outside the parameter bounds [lower, upper]", call. = FALSE)
  }
  idx_f <- which(free)
  full <- function(z) replace(x0, idx_f, z)
  st <- new.env()
  st$par <- par
  both <- function(x) {
    if (!identical(x, st$x)) {
      cur <- st$par
      cur[th] <- lumos_unpack(x, par[th])
      # 試探步讓內層 Newton 出錯或目標不是有限值時，回大懲罰值與零梯度，L-BFGS-B 自己縮步長，不中斷整場擬合
      r <- tryCatch(eng$eval(cur), error = \(e) NULL)
      if (is.null(r) || !is.finite(r$f) || any(!is.finite(r$g))) {
        st$n_bad <- (st$n_bad %||% 0L) + 1L
        st$x <- x
        st$r <- list(f = um_penalty, g = numeric(P), par = NULL, H = st$r$H)
        return(st$r)
      }
      st$x <- x
      st$r <- r
      if (!is.null(r$par)) st$par <- r$par else st$par <- cur
      st$n <- (if (is.null(st$n)) 0L else st$n) + 1L
      if (!is.null(on_eval)) on_eval(r$f, st$n)
    }
    st$r
  }
  # 確保自由參數起點落在 [lo, hi] 內
  x0_f <- pmin(pmax(x0[idx_f], lo[idx_f]), hi[idx_f])
  o <- um_run_optim(x0_f, \(z) both(full(z))$f, \(z) both(full(z))$g[idx_f], lo[idx_f], hi[idx_f], maxit, optimizer)
  r_end <- both(full(o$par))
  if (identical(r_end$f, um_penalty)) stop("lumos: the outer optimizer ended at a point where the objective cannot be evaluated", call. = FALSE)
  list(par = st$par, value = o$value, convergence = o$convergence, counts = o$counts, H = st$r$H, emb = NULL)
}

# 試探步失敗時給 optim 的目標值（有限的大數：L-BFGS-B 不接受 Inf）
um_penalty <- 1e100

# 外層最佳化。分派看 embedding：學的 embedding（R 或 C++）要帶 emb，走 um_optim()；解出的（C++ 引擎、R 的 ψ 層）走 um_optim_cpp()
lumos_optimize <- function(eng, par, ...) {
  if (identical(eng$embed, "learned")) um_optim(eng, par, ...) else um_optim_cpp(eng, par, ...)
}

# 通用外層批次求值：一次輸入 S x D 的外層未受限參數矩陣 par_mat，在 C++ 引擎上以多執行緒跨點平行（共用磁帶、各自眾數快取）
# 回傳 list(f = numeric(S), g = matrix(S, D) | NULL, psi = matrix(S, q) | NULL, ok = logical(S), parallel = logical(1))。
# eng 可為 lumos_um_engine() / um_psi() / d = 0 引擎，或直接傳入 lumos_fit 物件。
# 供 um_psi_se() 差分、lumos_profile()、DADVI / PSIS 重要性權重與多點評測共用。
lumos_eval_batch <- function(eng, par_mat, grad = TRUE, threads = NULL, par = NULL, lower = -Inf, upper = Inf) {
  fit_obj <- NULL
  if (inherits(eng, "lumos_fit")) {
    fit_obj <- eng
    if (is.null(par)) par <- fit_obj$par
    if (identical(lower, -Inf) && is.list(fit_obj$spec$module) && !is.null(fit_obj$spec$module$lower)) lower <- fit_obj$spec$module$lower
    if (identical(upper, Inf) && is.list(fit_obj$spec$module) && !is.null(fit_obj$spec$module$upper)) upper <- fit_obj$spec$module$upper
    eng <- fit_obj$engine
  }
  if (!is.list(eng) || !is.function(eng$eval)) {
    stop("lumos_eval_batch: `eng` must be an engine or lumos_fit object with $eval", call. = FALSE)
  }
  if (identical(eng$embed, "learned")) {
    stop("lumos_eval_batch: learned embeddings are not supported (requires a solved outer engine)", call. = FALSE)
  }
  if (!is.matrix(par_mat)) {
    par_mat <- matrix(as.numeric(par_mat), nrow = 1L)
  } else {
    storage.mode(par_mat) <- "double"
  }
  S <- nrow(par_mat)
  D_in <- ncol(par_mat)
  psi <- eng$psi %||% (if (!is.null(fit_obj)) fit_obj$spec$psi) %||% character()
  like_p <- eng$like_p %||% (if (!is.null(par)) par[setdiff(names(par), psi)])
  like_s <- eng$like_s %||% (if (!is.null(par) && length(psi)) par[psi] else list())
  th <- eng$th %||% names(like_p)
  if (is.null(like_p) || length(th) == 0L) {
    stop("lumos_eval_batch: supply `par` (or pass an lumos_fit / lumos_um_engine) so outer parameter shapes are known", call. = FALSE)
  }
  D_full <- length(lumos_pack(like_p))
  q_psi <- if (length(like_s)) length(lumos_pack(like_s)) else 0L

  # 支援 fit 帶 fixed 遮罩時只傳自由欄（D_in == sum(free_mask)）或傳完整外層欄（D_in == D_full）
  i_free <- seq_len(D_full)
  x0_full <- NULL
  if (D_in != D_full) {
    fm <- if (!is.null(fit_obj)) fit_obj$records$fixed_mask else NULL
    if (!is.null(fm) && length(fm) == D_full && sum(!as.logical(fm)) == D_in && !is.null(par)) {
      i_free <- which(!as.logical(fm))
      x0_full <- lumos_pack(par[th])
    } else {
      stop(sprintf("lumos_eval_batch: ncol(par_mat) (%d) must match outer parameter dimension (%d)", D_in, D_full), call. = FALSE)
    }
  }

  f_out <- rep(NA_real_, S)
  g_out <- if (isTRUE(grad)) matrix(NA_real_, S, D_in) else NULL
  psi_out <- if (q_psi > 0L) matrix(NA_real_, S, q_psi) else NULL
  ok_out <- rep(FALSE, S)
  if (S == 0L) return(list(f = f_out, g = g_out, psi = psi_out, ok = ok_out, parallel = FALSE))

  lo_v <- if (is.null(lower) || length(lower) == 0L) rep(-Inf, D_full) else rep_len(as.numeric(lower), D_full)
  hi_v <- if (is.null(upper) || length(upper) == 0L) rep(Inf, D_full) else rep_len(as.numeric(upper), D_full)
  lo_chk <- lo_v[i_free]
  hi_chk <- hi_v[i_free]
  valid <- vapply(seq_len(S), \(s) {
    row_s <- par_mat[s, ]
    all(is.finite(row_s)) && all(row_s >= lo_chk) && all(row_s <= hi_chk)
  }, logical(1))
  idx <- which(valid)
  if (length(idx) == 0L) return(list(f = f_out, g = g_out, psi = psi_out, ok = ok_out, parallel = FALSE))

  threads <- max(1L, as.integer(threads %||% um_cores()))
  can_cpp_batch <- is.function(eng$um_fn) && is.function(eng$clone) &&
    exists("lumos_unit_marginal_batch", envir = asNamespace("lumos"), inherits = FALSE)

  if (can_cpp_batch) {
    mode <- if (q_psi == 0L) {
      if (isTRUE(grad)) "fgp" else "f"
    } else {
      if (isTRUE(grad)) "laplace_psi" else "laplace_psi_f"
    }
    s0_t <- if (q_psi > 0L) {
      src_psi <- if (!is.null(par) && all(psi %in% names(par))) par[psi] else like_s
      torch_cat(lapply(unname(src_psi), \(t) t$detach()$reshape(-1L)))
    }
    make_p_t <- function(rows_idx) {
      if (is.null(x0_full)) {
        sub <- par_mat[rows_idx, , drop = FALSE]
        torch::torch_unbind(torch_tensor(sub, dtype = dt64())$clone(), 1L)
      } else {
        lapply(rows_idx, \(s) torch_tensor(replace(x0_full, i_free, par_mat[s, ]), dtype = dt64())$clone())
      }
    }
    n_workers <- min(length(idx), threads)
    if (n_workers > 1L) {
      workers <- lapply(seq_len(n_workers), \(k) lumos_unit_marginal_clone(eng$um_fn, threads = 1L))
      for (a in seq(1L, length(idx), by = n_workers)) {
        b <- min(length(idx), a + n_workers - 1L)
        sub_idx <- idx[a:b]
        m <- length(sub_idx)
        p_list <- make_p_t(sub_idx)
        s_list <- if (q_psi > 0L) rep(list(s0_t), m) else NULL
        res_b <- lumos_unit_marginal_batch(workers[seq_len(m)], mode, p_list, s_list, threads = m)
        for (k in seq_len(m)) {
          rk <- res_b[[k]]
          if (is.null(rk) || length(rk) < 1L) next
          s <- sub_idx[k]
          fv <- as.numeric(rk[[1L]]$detach()$cpu())[1L]
          if (!is.finite(fv)) next
          if (isTRUE(grad)) {
            if (length(rk) < 2L) next
            gv <- as.numeric(rk[[2L]]$detach()$cpu())[i_free]
            if (any(!is.finite(gv))) next
            g_out[s, ] <- gv
          }
          if (q_psi > 0L) {
            psi_pos <- if (isTRUE(grad)) 3L else 2L
            if (length(rk) >= psi_pos) psi_out[s, ] <- as.numeric(rk[[psi_pos]]$detach()$cpu())
          }
          f_out[s] <- fv
          ok_out[s] <- TRUE
        }
      }
      return(list(f = f_out, g = g_out, psi = psi_out, ok = ok_out, parallel = TRUE))
    }
    # 單點或 threads = 1：直接走 C++ um_fn，不額外複製把手
    p_list <- make_p_t(idx)
    for (k in seq_along(idx)) {
      s <- idx[k]
      rk <- tryCatch(eng$um_fn(mode, p_list[[k]], s0_t), error = \(e) NULL)
      if (is.null(rk) || length(rk) < 1L) next
      fv <- as.numeric(rk[[1L]]$detach()$cpu())[1L]
      if (!is.finite(fv)) next
      if (isTRUE(grad)) {
        if (length(rk) < 2L) next
        gv <- as.numeric(rk[[2L]]$detach()$cpu())[i_free]
        if (any(!is.finite(gv))) next
        g_out[s, ] <- gv
      }
      if (q_psi > 0L) {
        psi_pos <- if (isTRUE(grad)) 3L else 2L
        if (length(rk) >= psi_pos) psi_out[s, ] <- as.numeric(rk[[psi_pos]]$detach()$cpu())
      }
      f_out[s] <- fv
      ok_out[s] <- TRUE
    }
    return(list(f = f_out, g = g_out, psi = psi_out, ok = ok_out, parallel = FALSE))
  }

  # R / d = 0 引擎序列安全路徑
  base_par <- par %||% c(like_p, like_s)
  for (s in idx) {
    cur <- base_par
    vec_full <- if (is.null(x0_full)) par_mat[s, ] else replace(x0_full, i_free, par_mat[s, ])
    cur[th] <- lumos_unpack(vec_full, like_p)
    r <- tryCatch(eng$eval(cur, grad = isTRUE(grad)), error = \(e) NULL)
    if (is.null(r) || !is.finite(r$f)) next
    if (isTRUE(grad)) {
      gv_raw <- if (!is.null(r$g)) as.numeric(r$g) else if (!is.null(r$g_par)) lumos_pack(r$g_par[th]) else numeric(0)
      gv <- gv_raw[i_free]
      if (length(gv) != D_in || any(!is.finite(gv))) next
      g_out[s, ] <- gv
    }
    if (q_psi > 0L && !is.null(r$par) && all(psi %in% names(r$par))) {
      psi_out[s, ] <- lumos_pack(r$par[psi])
    }
    f_out[s] <- as.numeric(r$f)
    ok_out[s] <- TRUE
  }
  list(f = f_out, g = g_out, psi = psi_out, ok = ok_out, parallel = FALSE)
}
