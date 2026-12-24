# 共用層近似的分數檢查（單一份資料）。lumos_layer_score() 在固定的外層參數上比較兩個分數：
#   方法的分數：和擬合同一條路（Laplace 或 CVI、同樣的節點數、CVI 用同一個種子的抽樣點），只解內層，不動外層
#   參考的分數：邊際概似的分數 E[ d log p(y, psi; phi) | y ]。從生成這份資料的 psi0 起跑獨立提議的
#     Metropolis–Hastings 鏈取平均。y 由 (phi, psi0) 生成時，psi0 就是 p(psi | y, phi) 的一個抽樣，所以鏈從第一步起
#     就在平穩分布上，平均值沒有偏誤（鏈短只會讓它比較吵，不會讓它偏）
# 兩者的差對很多份模擬資料取平均，就是這個方法在 phi 上的分數誤差。資料本身的抽樣變異在相減時大致消掉。
# 目標是負的對數密度，這裡回傳的都是目標的梯度（未受限尺度）。先驗項兩邊相同，相減時消掉，所以 MAP 也能用。

# 從 psi0 起跑的獨立提議鏈。lw：log p - log q，第一個是 psi0，其餘是提議。回傳每一點被停留的次數與接受率
um_imh_visits <- function(lw, u) {
  K <- length(lw) - 1L
  n <- numeric(K + 1L)
  cur <- 1L
  n[1L] <- 1
  acc <- 0L
  for (k in seq_len(K)) {
    if (is.finite(lw[k + 1L]) && log(u[k]) < lw[k + 1L] - lw[cur]) {
      cur <- k + 1L
      acc <- acc + 1L
    }
    n[cur] <- n[cur] + 1
  }
  list(visits = n, accept = if (K > 0L) acc / K else NA_real_)
}

#' Score of a fitted method and of the marginal likelihood at the same parameter value
#'
#' For one data set simulated from the model at the outer parameters of `fit`, computes the gradient of the
#' objective the method uses (Laplace or collapsed variational inference on the shared layer) and the gradient of the
#' exact objective, at the same outer parameters. The difference, averaged over simulated data sets, is the error of
#' the method's estimating equation. `jaba.torch::jaba_score_check()` does the simulation and the averaging.
#'
#' The exact gradient is the posterior mean, given the data, of the gradient at fixed shared latent variables. It is
#' estimated with an independence Metropolis-Hastings chain whose proposal is the Gaussian of the method and whose
#' first state is `psi0`, the shared latent variables that generated the data. That state is already a draw from the
#' posterior, so the average has no bias at any `n_draws`.
#'
#' @param fit A `lumos_fit` with solved embeddings, one set of grid nodes, `objective = "mml"` and a shared layer.
#' @param data Unit-level data tensors of the simulated data set, laid out as in `fit$data`.
#' @param psi0 Numeric vector: the shared latent variables that generated `data`, in the order of `fit$par[fit$spec$psi]`.
#' @param n_draws Number of proposals of the chain.
#' @param points_ref Quadrature points per dimension of the reference (default: those of the fit plus 6).
#' @param seed Seed of the proposals. It must differ from the seed that generated `data` and `psi0`: with the same
#'   seed the proposals repeat the random numbers behind `psi0`, and the average is biased.
#' @param threads Number of threads.
#' @param module Optional module to use in place of `fit$spec$module` (rebuilt for the simulated data).
#' @return A list with gradients on the unconstrained scale: `method`; `reference`; `reference_coarse`, the reference
#'   average with the quadrature points of the fit; `start`, the gradient at `psi0`; `accept`, the acceptance rate; and
#'   `visited`, the number of distinct states.
#' @export
lumos_layer_score <- function(fit, data, psi0, n_draws = 200L, points_ref = NULL, seed = 1L, threads = 1L, module = NULL) {
  sp <- fit$spec
  mod <- module %||% sp$module
  psi <- sp$psi
  fail <- function(...) stop("lumos_layer_score: ", ..., call. = FALSE)
  if (!um_is_fun_model(mod)) fail("needs a functional model (a list with lj and par)")
  if (!length(psi)) fail("the model has no shared layer")
  if (sp$d < 1L || is.null(fit$engine$um_fn)) fail("needs unit-level latent variables (d >= 1) and the C++ engine")
  if (sp$embedding != "solved" || sp$objective != "mml") fail("needs solved embeddings and objective = \"mml\"")
  if (!(sp$nodes %in% c("auto", "grid")) || (sp$nodes == "auto" && sp$d >= 4L)) fail("needs grid nodes (at most 3 latent dimensions per unit)")
  par <- lapply(fit$par, \(t) t$detach()$clone())
  th <- setdiff(names(par), psi)
  q <- length(lumos_pack(par[psi]))
  psi0 <- as.numeric(psi0)
  if (length(psi0) != q) fail("`psi0` has ", length(psi0), " values, the shared layer has ", q)
  n_draws <- as.integer(n_draws)
  threads <- as.integer(max(1L, threads))
  pts <- as.integer(sp$points)
  pts_ref <- as.integer(points_ref %||% (pts + 6L))
  prior <- um_prior_f64(mod$prior)
  nu <- data[[1L]]$shape[1L]
  chunk <- fit$chunk_orig %||% 1000L
  make <- function(points, th_n = threads) {
    ck <- if (th_n > 1L) max(1L, min(chunk, as.integer(ceiling(nu / th_n)))) else chunk
    lumos_um_engine(mod$lj, data, sp$d, lumos_nodes(sp$d, "mml", points = points, K = 1L, M = 1L, seed = sp$seed), par,
      psi = psi, chunk = ck, prior = prior, threads = th_n, n_class = sp$n_class %||% 1L)
  }
  # psi 從 0 起跑：不能從 psi0 起跑（擬合時不知道 psi0）
  par0 <- par
  par0[psi] <- lumos_unpack(rep(0, q), par[psi])

  if (identical(sp$psi_method, "cvi")) {
    eng <- make(pts, 1L)
    cf <- utils::modifyList(cvi_defaults(), sp$cvi %||% list())
    r <- um_cvi_solve(eng, par0, th, psi, chol_pattern = sp$chol_pattern, nz_pattern = sp$nz_pattern, S = cf$S,
      inner_maxit = cf$inner_maxit, damp = cf$damp, tol_p = cf$tol_p, tol_L = cf$tol_L, warm_start = "cold", se = FALSE,
      free = rep(FALSE, length(lumos_pack(par[th]))), threads = threads, seed = sp$seed %||% 1L,
      stack = um_stack_maker(mod, mod$lj, data, par0, psi,
        \(obj, points = NULL) lumos_nodes(sp$d, "mml", points = points %||% pts, K = 1L, M = 1L, seed = sp$seed), sp, nu, threads))
    g_method <- r$grad
    # q 的精度 = P' L L' P（L 是重排後順序的下三角）：z = L' (psi - mu)[perm]
    cp <- r$cvi$pattern
    L <- matrix(0, q, q)
    L[cbind(cp$li, cp$lj)] <- r$cvi$L_val
    U <- t(L)
    pm <- cp$perm
    mu <- r$cvi$psi_mean
  } else {
    eng <- make(pts)
    r <- eng$eval(par0, grad = TRUE)
    g_method <- r$g
    H <- as.matrix(r$H$cpu())
    U <- chol(0.5 * (H + t(H)))
    pm <- seq_len(q)
    mu <- as.numeric(lumos_pack(r$par[psi]))
  }
  if (!all(is.finite(g_method))) fail("the gradient of the method is not finite")

  # 提議：方法自己的高斯近似。log q 只差常數，等於 -|z|^2 / 2
  has_seed <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  old_seed <- if (has_seed) get(".Random.seed", envir = globalenv(), inherits = FALSE)
  on.exit(if (has_seed) assign(".Random.seed", old_seed, envir = globalenv()) else
    if (exists(".Random.seed", envir = globalenv(), inherits = FALSE)) rm(".Random.seed", envir = globalenv()))
  set.seed(as.integer(seed))
  z <- cbind(as.numeric(U %*% (psi0 - mu)[pm]), matrix(stats::rnorm(q * n_draws), q, n_draws))
  u <- stats::runif(n_draws)
  x <- matrix(0, q, n_draws + 1L)
  x[pm, ] <- backsolve(U, z)
  x <- x + mu
  x[, 1L] <- psi0

  # 在多個 psi 上同時算目標與對外層參數的梯度。不能算的點回傳 NA
  p_t <- lumos_tensor(lumos_pack(par[th]))
  P <- length(g_method)
  many <- function(points, cols) {
    e1 <- make(points, 1L)
    fns <- lapply(cols, \(.) lumos_unit_marginal_clone(e1$um_fn, threads = 1L))
    out <- lumos_unit_marginal_batch(fns, "fgp", rep(list(p_t), length(cols)), lapply(cols, \(k) lumos_tensor(x[, k])), threads = threads)
    list(f = vapply(out, \(o) if (is.null(o)) NA_real_ else as.numeric(o[[1L]]), 0),
      g = vapply(out, \(o) if (is.null(o)) rep(NA_real_, P) else as.numeric(o[[2L]]), numeric(P)))
  }
  avg <- function(g, w) as.numeric(matrix(g, P) %*% w) / sum(w)
  a <- many(pts_ref, seq_len(n_draws + 1L))
  if (!is.finite(a$f[1L])) fail("the reference objective cannot be evaluated at `psi0`")
  ch <- um_imh_visits(-a$f + 0.5 * colSums(z^2), u)
  at <- which(ch$visits > 0)
  w <- ch$visits[at]
  b <- if (pts_ref == pts) a$g[, at, drop = FALSE] else many(pts, at)$g
  list(method = as.numeric(g_method), reference = avg(matrix(a$g, P)[, at, drop = FALSE], w), reference_coarse = avg(b, w),
    start = as.numeric(matrix(a$g, P)[, 1L]), accept = ch$accept, visited = length(at))
}
