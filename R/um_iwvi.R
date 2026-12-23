# exp-advb IWVI（2026-12-19，實驗記錄 TE292、TE293）
# 學的 embedding 配 K 大於 1：每個單位一個對角常態 q（中心 m、對數尺度 ls），K 個節點的重要性加權下界。
# 每一步重抽節點、只看一小批單位。參數用下界的梯度，q 用 DReG 的梯度（權重平方，密度裡的 q 不帶圖）。Adam，學習率餘弦下降，最後四分之一步取平均。
# 固定節點配學的尺度時 K 大於 1 的目標沒有上界，所以這裡一定重抽。
# lj(par, u [n, K, d], dat) 回傳 [n, K]。prior(par) 是加在整個目標（負的對數概似）上的一項
um_iwvi <- function(lj, par, data, d, K = 16L, batch = 500L, steps = 1000L, lr = 0.05, lr_end = 0.003, seed = 1L, prior = NULL, m = NULL, ls = NULL,
                      lower = NULL, upper = NULL, on_step = NULL) {
  n <- data[[1L]]$shape[1L]
  batch <- min(as.integer(batch), n)
  old_torch_rng <- torch::torch_get_rng_state()
  on.exit(torch::torch_set_rng_state(old_torch_rng), add = TRUE)
  torch_manual_seed(as.integer(seed))
  th <- lapply(par, \(t) t$detach()$clone())
  lo_t <- if (!is.null(lower) && any(is.finite(lower))) lumos_unpack(lower, th)
  hi_t <- if (!is.null(upper) && any(is.finite(upper))) lumos_unpack(upper, th)
  st <- lapply(th, \(t) list(m = torch_zeros_like(t), v = torch_zeros_like(t)))
  avg <- lapply(th, torch_zeros_like)
  n_avg <- 0L
  m <- if (is.null(m)) torch_zeros(c(n, d), dtype = dt64()) else m$detach()$clone()
  ls <- if (is.null(ls)) torch_zeros(c(n, d), dtype = dt64()) else ls$detach()$clone()
  pm <- list(m = torch_zeros(c(n, 2L * d), dtype = dt64()), v = torch_zeros(c(n, 2L * d), dtype = dt64()), cnt = torch_zeros(c(n, 1L), dtype = dt64()))
  perm <- integer(0)
  step_seed <- function(it) as.integer((as.double(seed) * 100003 + as.double(it)) %% 2147483647)
  for (it in seq_len(steps)) {
    if (length(perm) < batch) perm <- withr_seed(step_seed(it), sample.int(n))
    idx <- perm[seq_len(batch)]
    perm <- perm[-seq_len(batch)]
    ix <- torch_tensor(idx, dtype = torch_long())
    dat <- lapply(data, \(x) x$index_select(1L, ix))
    lr_t <- lr_end + 0.5 * (lr - lr_end) * (1 + cos(pi * it / steps))
    p <- lapply(th, \(t) t$detach()$requires_grad_(TRUE))
    mb <- m$index_select(1L, ix)$requires_grad_(TRUE)
    lsb <- ls$index_select(1L, ix)$requires_grad_(TRUE)
    lw <- um_iwvi_logw(lj, p, mb, lsb, torch_randn(c(batch, K, d), dtype = dt64()), dat)
    wt <- nnf_softmax(lw$detach(), dim = 2L)
    loss <- -(wt * lw)$sum() * (n / batch)
    if (!is.null(prior)) loss <- loss + prior(p)
    g_th <- autograd_grad(loss, unname(p), retain_graph = TRUE)
    g_ph <- torch_cat(autograd_grad(-(wt$pow(2) * lw)$sum(), list(mb, lsb)), dim = 2L)
    with_no_grad({
      for (i in seq_along(th)) {
        st[[i]]$m <- st[[i]]$m * 0.9 + g_th[[i]] * 0.1
        st[[i]]$v <- st[[i]]$v * 0.999 + g_th[[i]]$pow(2) * 0.001
        th[[i]] <- th[[i]] - (st[[i]]$m / (1 - 0.9^it)) / ((st[[i]]$v / (1 - 0.999^it))$sqrt() + 1e-8) * lr_t
        if (!is.null(lo_t)) th[[i]] <- torch_maximum(th[[i]], lo_t[[i]])
        if (!is.null(hi_t)) th[[i]] <- torch_minimum(th[[i]], hi_t[[i]])
      }
      cn <- pm$cnt$index_select(1L, ix) + 1
      mm <- pm$m$index_select(1L, ix) * 0.9 + g_ph * 0.1
      vv <- pm$v$index_select(1L, ix) * 0.999 + g_ph$pow(2) * 0.001
      up <- (mm / (1 - (cn * log(0.9))$exp())) / ((vv / (1 - (cn * log(0.999))$exp()))$sqrt() + 1e-8) * (2 * lr_t)
      pm$cnt$index_copy_(1L, ix, cn)
      pm$m$index_copy_(1L, ix, mm)
      pm$v$index_copy_(1L, ix, vv)
      m$index_copy_(1L, ix, mb$detach() - up$narrow(2L, 1L, d))
      ls$index_copy_(1L, ix, lsb$detach() - up$narrow(2L, d + 1L, d))
      if (it > 0.75 * steps) {
        n_avg <- n_avg + 1L
        for (i in seq_along(th)) avg[[i]] <- avg[[i]] + th[[i]]
      }
    })
    if (is.function(on_step)) on_step(it, th)
  }
  list(par = lapply(avg, \(t) t / n_avg), last = th, emb = list(m = m, ls = ls), steps = steps, batch = batch, K = K)
}
withr_seed <- function(seed, expr) {
  old <- if (exists(".Random.seed", envir = globalenv())) get(".Random.seed", envir = globalenv())
  on.exit(if (is.null(old)) rm(".Random.seed", envir = globalenv()) else assign(".Random.seed", old, envir = globalenv()))
  set.seed(seed)
  expr
}
# 每個節點的對數權重 [n, K]。密度裡的 q 不帶圖（DReG 與 STL 的寫法），節點本身帶圖
um_iwvi_logw <- function(lj, par, mb, lsb, eps, dat) {
  d <- mb$shape[2L]
  s <- lsb$exp()$unsqueeze(2L)
  z <- mb$unsqueeze(2L) + s * eps
  lj(par, z, dat) - (-0.5 * ((z - mb$detach()$unsqueeze(2L)) / s$detach())$pow(2)$sum(dim = 3L) - lsb$detach()$sum(dim = 2L, keepdim = TRUE) - 0.5 * d * log(2 * pi))
}
# 往 MLE 走 Newton 步（Westling & McCormick 2019 的一步修正）。eng：解的 MML 引擎，給梯度。eng_h：算 Hessian 的引擎（節點可以較少）。
# Hessian 只算一次。走完一步後再算一次梯度，估還會再走多遠（以標準誤為單位）。超過 tol 就用同一個 Hessian 再走，最多 max_steps 步
um_one_step <- function(eng, eng_h, par, tol = 0.05, max_steps = 3L, lower = -Inf, upper = Inf) {
  H <- as.matrix(eng_h$hess(par))
  H <- 0.5 * (H + t(H))
  ev <- eigen(H, symmetric = TRUE, only.values = TRUE)$values
  if (min(ev) <= 1e-10 * max(abs(ev))) stop("lumos: the Hessian at the IWVI estimate is not positive definite", call. = FALSE)
  V <- solve(H)
  x <- lumos_pack(par)
  r <- eng$eval(par)
  path <- NULL
  lo <- if (length(lower)) rep_len(as.numeric(lower), length(x)) else rep(-Inf, length(x))
  hi <- if (length(upper)) rep_len(as.numeric(upper), length(x)) else rep(Inf, length(x))
  for (k in seq_len(max_steps)) {
    dx <- -as.numeric(V %*% r$g)
    path <- c(path, max(abs(dx) / sqrt(diag(V))))
    # stay inside the bounds, and halve the step until the objective can be evaluated and does not go up
    ok <- FALSE
    for (h in 1:20) {
      x_try <- pmin(pmax(x + dx, lo), hi)
      p_try <- lumos_unpack(x_try, par)
      r_try <- tryCatch(eng$eval(p_try), error = \(e) NULL)
      if (!is.null(r_try) && is.finite(r_try$f) && all(is.finite(r_try$g)) && r_try$f <= r$f + 1e-8 * (1 + abs(r$f))) {
        ok <- TRUE
        break
      }
      dx <- dx / 2
    }
    if (!ok) stop("lumos: the Newton step from the IWVI estimate cannot decrease the objective", call. = FALSE)
    x <- x_try
    par <- p_try
    r <- r_try
    left <- max(abs(as.numeric(V %*% r$g)) / sqrt(diag(V)))
    if (left < tol) break
  }
  list(par = par, value = r$f, vcov = V, H = H, moved = path, left = left, steps = k)
}
