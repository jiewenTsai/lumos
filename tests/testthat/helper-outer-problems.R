# 外層函數的測試問題（0.5.0 搬移時，舊版的結果存在 fixtures/outer_old.rds，由同一組問題算出）
outer_A <- matrix(c(4, 1, 0.5, 1, 3, 0.2, 0.5, 0.2, 2), 3)
outer_c <- c(1, -2, 0.5)
outer_problems <- function() {
  quad_fn <- function(x) 0.5 * sum((x - outer_c) * (outer_A %*% (x - outer_c)))
  quad_gr <- function(x) as.numeric(outer_A %*% (x - outer_c))
  rosen_fn <- function(x) 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2
  rosen_gr <- function(x) c(-400 * x[1] * (x[2] - x[1]^2) - 2 * (1 - x[1]), 200 * (x[2] - x[1]^2))
  list(
    quadratic = list(par = c(0, 0, 0), fn = quad_fn, gr = quad_gr, lower = -Inf, upper = Inf),
    rosenbrock = list(par = c(-1.2, 1), fn = rosen_fn, gr = rosen_gr, lower = -Inf, upper = Inf),
    # 最小值 x2 = -2 在界外：估計值貼在上界 -2.5
    active_bound = list(par = c(0, -3, 0), fn = quad_fn, gr = quad_gr, lower = -Inf, upper = c(Inf, -2.5, Inf)),
    # 起點的目標函數是 NaN
    nan_start = list(par = c(5, 5, 5), fn = function(x) if (any(x > 4)) NaN else quad_fn(x), gr = quad_gr,
      lower = -Inf, upper = Inf),
    # 往最小值走的路上 x1 > 0.8 時是 NaN
    nan_path = list(par = c(0, 0, 0), fn = function(x) if (x[1] > 0.8) NaN else quad_fn(x), gr = quad_gr,
      lower = -Inf, upper = Inf)
  )
}
# 非正定與病態的對稱矩陣
outer_matrices <- function() {
  Q <- qr.Q(qr(matrix(c(1, 2, 0, 0, 1, 3, 1, 0, 1), 3)))
  list(
    pd = outer_A,
    indefinite = Q %*% diag(c(2, -1, 0.5)) %*% t(Q),
    near_singular = Q %*% diag(c(2, 1e-9, 0.5)) %*% t(Q),
    negative = -outer_A
  )
}
outer_eigen_cases <- function() {
  list(pd = c(3, 2, 1), tiny = c(1, 1e-11), negative = c(2, -1), empty = numeric(0), nan = c(1, NaN), inf = c(Inf, 1))
}
# 人工的換中心：中心每輪最多往 par 移 step，重新最佳化的解是 target 加上中心偏差的一半
outer_recentre_case <- function(step, target = c(1, -1)) {
  st <- new.env()
  st$centre <- c(0, 0)
  refresh <- function(p) {
    d <- p - st$centre
    len <- sqrt(sum(d^2))
    mv <- if (len > step) d * step / len else d
    st$centre <- st$centre + mv
    sqrt(sum(mv^2))
  }
  reoptimize <- function(p, opt) list(par = target + 0.5 * (st$centre - target), objective = sum(st$centre^2))
  list(opt = list(par = c(0, 0)), refresh = refresh, reoptimize = reoptimize)
}
# 已知 Hessian：f(p) = sum(p^4) / 4 + p' A p / 2，H = diag(3 p^2) + A
outer_exact_par <- c(0.3, -0.7, 1.1)
outer_exact_H <- function(p) diag(3 * p^2) + outer_A
outer_exact_eval <- function(p_t) {
  A_t <- torch::torch_tensor(outer_A, dtype = torch::torch_float64())
  (p_t^4)$sum() / 4 + (p_t * torch::torch_mv(A_t, p_t))$sum() / 2
}
outer_exact_gr <- function(p) p^3 + as.numeric(outer_A %*% p)

# 所有問題跑一遍。impl 是一組實作（新版 lumos_*，或產生 fixture 時的舊版），名稱：
# fd_fwd, pd_inv, bfgs, optimize, fd_central, recentre, hess_pd, exact(eval_fn, gr, par, broken)
outer_run_all <- function(impl) {
  safe <- function(expr) tryCatch(expr, error = function(e) list(error = conditionMessage(e)))
  probs <- outer_problems()
  res <- list()
  for (nm in names(probs)) {
    p <- probs[[nm]]
    d <- length(p$par)
    lo <- rep_len(p$lower, d)
    up <- rep_len(p$upper, d)
    res[[nm]] <- list(
      bfgs = safe(impl$bfgs(p$par, p$fn, p$gr, lower = p$lower, upper = p$upper)),
      auto = safe(impl$optimize(p$par, p$fn, p$gr, lower = p$lower, upper = p$upper)),
      qn = safe(impl$optimize(p$par, p$fn, p$gr, lower = p$lower, upper = p$upper, control = list(optimizer = "qn"))),
      nlminb = safe(impl$optimize(p$par, p$fn, p$gr, lower = p$lower, upper = p$upper, control = list(optimizer = "nlminb"))),
      qn_b0 = safe(impl$optimize(p$par, p$fn, p$gr, lower = p$lower, upper = p$upper,
        control = list(inv_hessian = diag(0.5, d), iter.max = 5L))),
      fd_fwd = safe(impl$fd_fwd(p$gr, p$par, p$gr(p$par), lo, up)),
      fd_central = safe(impl$fd_central(p$gr, p$par))
    )
  }
  mats <- outer_matrices()
  res$pd_inverse <- lapply(mats, impl$pd_inv)
  res$hess_pd <- c(lapply(mats, function(m) impl$hess_pd(eigen(m, symmetric = TRUE)$values)),
    lapply(outer_eigen_cases(), impl$hess_pd))
  res$recentre <- lapply(list(settle = c(0.3, 50), cap = c(0.3, 2), jump = c(10, 50)), function(a) {
    cs <- outer_recentre_case(a[1])
    impl$recentre(cs$opt, cs$refresh, cs$reoptimize, rounds = a[2])
  })
  res$exact <- lapply(c(ok = FALSE, broken = TRUE), function(b) {
    msg <- character()
    H <- withCallingHandlers(impl$exact(outer_exact_eval, outer_exact_gr, outer_exact_par, b),
      message = function(m) {
        msg <<- c(msg, conditionMessage(m))
        invokeRestart("muffleMessage")
      })
    list(H = H, msg = msg)
  })
  res
}
