# 輔助函數：檢驗一階與二階 autograd_grad(..., create_graph = TRUE) 對中央數值差分
# - 一階導數：對純函數值做中央差分（精度約 eps^(2/3) ~ 1e-10）
# - 二階導數：對已驗證的一階梯度做中央差分（精度約 eps^(2/3) ~ 1e-10，避免純函數二階差分 eps/h^2 消去）
check_autograd_1_2 <- function(fn_scalar, theta0, h1 = 1e-5, h2 = 1e-5, tol = 1e-7) {
  dt <- torch::torch_float64()
  th <- torch::torch_tensor(theta0, dtype = dt, requires_grad = TRUE)
  val <- fn_scalar(th)
  expect_true(val$dtype == dt)
  expect_true(is.finite(as.numeric(val)))

  g1_t <- torch::autograd_grad(val, th, create_graph = TRUE)[[1L]]
  expect_true(g1_t$dtype == dt)
  g1 <- as.numeric(g1_t)
  expect_true(all(is.finite(g1)))

  p <- length(theta0)
  h_ag <- matrix(0, nrow = p, ncol = p)
  for (i in seq_len(p)) {
    gi_grad <- torch::autograd_grad(g1_t[i], th, retain_graph = TRUE)[[1L]]
    expect_true(gi_grad$dtype == dt)
    h_ag[i, ] <- as.numeric(gi_grad)
  }
  expect_true(all(is.finite(h_ag)))

  # 一階中央差分（純函數值）
  eval_val <- function(v) {
    torch::with_no_grad(as.numeric(fn_scalar(torch::torch_tensor(v, dtype = dt)$clone())))
  }
  g1_fd <- numeric(p)
  for (i in seq_len(p)) {
    ep <- theta0
    em <- theta0
    ep[i] <- ep[i] + h1
    em[i] <- em[i] - h1
    g1_fd[i] <- (eval_val(ep) - eval_val(em)) / (2 * h1)
  }
  rel_g1 <- max(abs(g1 - g1_fd) / pmax(abs(g1_fd), 1e-12))
  expect_lte(rel_g1, tol)

  # 二階中央差分（對一階梯度做中央差分）
  eval_g1 <- function(v) {
    vt <- torch::torch_tensor(v, dtype = dt, requires_grad = TRUE)
    as.numeric(torch::autograd_grad(fn_scalar(vt), vt)[[1L]])
  }
  h_fd <- matrix(0, nrow = p, ncol = p)
  for (j in seq_len(p)) {
    ep <- theta0
    em <- theta0
    ep[j] <- ep[j] + h2
    em[j] <- em[j] - h2
    h_fd[, j] <- (eval_g1(ep) - eval_g1(em)) / (2 * h2)
  }

  nz <- (abs(h_ag) > 1e-10) | (abs(h_fd) > 1e-10)
  rel_h <- if (any(nz)) max(abs(h_ag[nz] - h_fd[nz]) / pmax(abs(h_fd[nz]), 1e-12)) else 0
  abs_z <- if (any(!nz)) max(abs(h_ag[!nz] - h_fd[!nz])) else 0
  expect_lte(rel_h, tol)
  expect_lte(abs_z, tol)

  invisible(list(rel_g1 = rel_g1, rel_h = rel_h, abs_z = abs_z))
}

test_that("1. td_bern_probit: values at normal/tail points and 1st/2nd autograd", {
  skip_if_no_torch()
  old_th <- torch::torch_get_num_threads()
  torch::torch_set_num_threads(1L)
  on.exit(torch::torch_set_num_threads(old_th), add = TRUE)

  dt <- torch::torch_float64()
  x <- c(0, 1, 0, 1, 1, 0, 1, 0, 1)
  eta <- c(-2.5, -0.4, 0.0, 0.8, 2.3, -30.0, -30.0, 30.0, 30.0)
  out <- td_bern_probit(x, eta)
  expect_true(out$dtype == dt)
  expect_true(all(is.finite(as.numeric(out))))

  ref <- x * stats::pnorm(eta, log.p = TRUE) + (1 - x) * stats::pnorm(-eta, log.p = TRUE)
  rel <- max(abs(as.numeric(out) - ref) / pmax(abs(ref), 1e-12))
  expect_lte(rel, 1e-12)

  # 一階與二階導數（一般點與極端尾端 ±30）
  check_autograd_1_2(
    function(e) td_bern_probit(c(0, 1, 1, 0), e)$sum(),
    c(-2.2, -0.5, 0.7, 2.4)
  )
  check_autograd_1_2(
    function(e) td_bern_probit(1, e)$sum(),
    c(-30.0),
    h1 = 1e-5,
    h2 = 1e-4
  )
  check_autograd_1_2(
    function(e) td_bern_probit(0, e)$sum(),
    c(30.0),
    h1 = 1e-5,
    h2 = 1e-4
  )
})

test_that("2. td_bern_cloglog: values at normal/tail points and 1st/2nd autograd", {
  skip_if_no_torch()
  old_th <- torch::torch_get_num_threads()
  torch::torch_set_num_threads(1L)
  on.exit(torch::torch_set_num_threads(old_th), add = TRUE)

  dt <- torch::torch_float64()
  x <- c(0, 1, 1, 0, 1, 0, 1, 1, 0, 1)
  eta <- c(-3.0, -1.2, -0.3665, 0.0, 1.5, -30.0, -30.0, -10.0, 3.0, 3.0)
  out <- td_bern_cloglog(x, eta)
  expect_true(out$dtype == dt)
  expect_true(all(is.finite(as.numeric(out))))

  # reference in base R: log(1 - exp(-m)), by the formula that keeps the digits on each side of log(2)
  log1mexp <- function(m) ifelse(m > log(2), log1p(-exp(-m)), log(-expm1(-m)))
  ref <- x * log1mexp(exp(eta)) - (1 - x) * exp(eta)
  rel <- max(abs(as.numeric(out) - ref) / pmax(abs(ref), 1e-12))
  expect_lte(rel, 1e-12)

  # 一階與二階導數（涵蓋左尾 < -9、邊界 -9、中段、右尾 > log(log(2))）
  check_autograd_1_2(
    function(e) td_bern_cloglog(c(0, 1, 0, 1), e)$sum(),
    c(-2.5, -0.3665, 0.4, 2.0)
  )
  check_autograd_1_2(
    function(e) td_bern_cloglog(1, e)$sum(),
    c(-12.0),
    h1 = 1e-5,
    h2 = 2e-4
  )
  check_autograd_1_2(
    function(e) td_bern_cloglog(1, e)$sum(),
    c(-9.0),
    h1 = 1e-5,
    h2 = 1e-4
  )
  check_autograd_1_2(
    function(e) td_bern_cloglog(0, e)$sum(),
    c(3.0)
  )

  # 極端左尾 eta = -30（x = 1）：一階與二階導數比對解析展開（h ~ -exp(-30)/2 ~ -4.68e-14，數值差分會被 g1=1 淹沒）
  e30 <- torch::torch_tensor(-30.0, dtype = dt, requires_grad = TRUE)
  v30 <- td_bern_cloglog(1, e30)
  g1_30 <- torch::autograd_grad(v30, e30, create_graph = TRUE)[[1L]]
  g2_30 <- torch::autograd_grad(g1_30, e30)[[1L]]
  u30 <- exp(-30.0)
  expect_lte(abs(as.numeric(g1_30) - (1 - 0.5 * u30)) / abs(1 - 0.5 * u30), 1e-14)
  expect_lte(abs(as.numeric(g2_30) - (-0.5 * u30)) / abs(-0.5 * u30), 1e-12)
})

test_that("3. td_pois_log: values at normal/tail points and 1st/2nd autograd", {
  skip_if_no_torch()
  old_th <- torch::torch_get_num_threads()
  torch::torch_set_num_threads(1L)
  on.exit(torch::torch_set_num_threads(old_th), add = TRUE)

  dt <- torch::torch_float64()
  x <- c(0, 1, 3, 12, 0, 2, 50)
  log_lam <- c(-2.0, 0.0, 1.2, 2.5, -30.0, -30.0, 5.0)
  out <- td_pois_log(x, log_lam)
  expect_true(out$dtype == dt)
  expect_true(all(is.finite(as.numeric(out))))

  ref <- x * log_lam - exp(log_lam) - lgamma(x + 1)
  ref_stats <- stats::dpois(x[1:4], exp(log_lam[1:4]), log = TRUE)
  expect_lte(max(abs(as.numeric(out)[1:4] - ref_stats) / pmax(abs(ref_stats), 1e-12)), 1e-12)
  expect_lte(max(abs(as.numeric(out) - ref) / pmax(abs(ref), 1e-12)), 1e-12)

  check_autograd_1_2(
    function(l) td_pois_log(c(0, 1, 5, 12), l)$sum(),
    c(-1.5, 0.2, 1.4, 2.3)
  )
  check_autograd_1_2(
    function(l) td_pois_log(0, l)$sum(),
    c(-30.0)
  )
  check_autograd_1_2(
    function(l) td_pois_log(3, l)$sum(),
    c(4.0)
  )
})

test_that("4. td_nbinom_log: values at normal/tail points and 1st/2nd autograd", {
  skip_if_no_torch()
  old_th <- torch::torch_get_num_threads()
  torch::torch_set_num_threads(1L)
  on.exit(torch::torch_set_num_threads(old_th), add = TRUE)

  dt <- torch::torch_float64()
  x <- c(0, 1, 4, 15, 0, 3, 100)
  log_mu <- c(-1.5, 0.3, 1.8, 3.0, -15.0, 8.0, 4.5)
  log_size <- c(-1.0, 0.5, 1.2, 2.0, -2.0, -3.0, 3.0)
  out <- td_nbinom_log(x, log_mu, log_size)
  expect_true(out$dtype == dt)
  expect_true(all(is.finite(as.numeric(out))))

  ref <- stats::dnbinom(x, size = exp(log_size), mu = exp(log_mu), log = TRUE)
  rel <- max(abs(as.numeric(out) - ref) / pmax(abs(ref), 1e-12))
  expect_lte(rel, 1e-12)

  check_autograd_1_2(
    function(th) td_nbinom_log(c(0, 2, 7), th[1:3], th[4:6])$sum(),
    c(-0.8, 1.1, 2.2, -0.5, 0.4, 1.5)
  )
  check_autograd_1_2(
    function(th) td_nbinom_log(5, th[1L], th[2L])$sum(),
    c(6.0, 2.5)
  )
  # 極端尾端（log_mu = -10, log_size = -2, x = 0）：比對解析一／二階導數（避開 FD 跨量級消去）
  th_nb <- torch::torch_tensor(c(-10.0, -2.0), dtype = dt, requires_grad = TRUE)
  v_nb <- td_nbinom_log(0, th_nb[1L], th_nb[2L])
  g1_nb <- torch::autograd_grad(v_nb, th_nb, create_graph = TRUE)[[1L]]
  h_nb <- rbind(
    as.numeric(torch::autograd_grad(g1_nb[1L], th_nb, retain_graph = TRUE)[[1L]]),
    as.numeric(torch::autograd_grad(g1_nb[2L], th_nb)[[1L]])
  )
  r0 <- exp(-2.0)
  mu0 <- exp(-10.0)
  t0 <- mu0 / r0
  ref_g1_nb <- c(-r0 * t0 / (1 + t0), r0 * (t0 / (1 + t0) - log1p(t0)))
  ref_h22_nb <- r0 * (t0 / (1 + t0) - log1p(t0) + t0^2 / (1 + t0)^2)
  expect_lte(max(abs(as.numeric(g1_nb) - ref_g1_nb) / abs(ref_g1_nb)), 1e-8)
  expect_lte(abs(h_nb[2L, 2L] - ref_h22_nb) / abs(ref_h22_nb), 1e-8)
})

test_that("5. td_norm_trunc: values across unbounded/one-sided/two-sided/extreme tails and 1st/2nd autograd", {
  skip_if_no_torch()
  old_th <- torch::torch_get_num_threads()
  torch::torch_set_num_threads(1L)
  on.exit(torch::torch_set_num_threads(old_th), add = TRUE)

  dt <- torch::torch_float64()
  # 涵蓋：無截斷、下截斷、上截斷、雙側一般、極端左尾 [-11, -10]、極端右尾 [10, 11]
  x <- c(0.4, 1.2, -0.8, 0.3, -10.4, 10.4)
  mu <- c(0.1, 0.2, 0.5, -0.2, 0.0, 0.0)
  sd <- c(1.2, 0.9, 1.1, 1.5, 1.0, 1.0)
  lo <- c(-Inf, 0.0, -Inf, -1.0, -11.0, 10.0)
  hi <- c(Inf, Inf, 0.0, 2.0, -10.0, 11.0)

  out <- td_norm_trunc(x, mu, sd, lo = lo, hi = hi)
  expect_true(out$dtype == dt)
  expect_true(all(is.finite(as.numeric(out))))

  # 高精度 R 參考值（右尾改用 lower.tail = FALSE 避免 pnorm(11) - pnorm(10) 變 0）
  ref_log_mass <- numeric(length(x))
  for (i in seq_along(x)) {
    a <- (lo[i] - mu[i]) / sd[i]
    b <- (hi[i] - mu[i]) / sd[i]
    if (is.infinite(a) && is.infinite(b)) {
      ref_log_mass[i] <- 0
    } else if (is.infinite(a)) {
      ref_log_mass[i] <- stats::pnorm(b, log.p = TRUE)
    } else if (is.infinite(b)) {
      ref_log_mass[i] <- stats::pnorm(a, lower.tail = FALSE, log.p = TRUE)
    } else if (a + b > 0) {
      l1 <- stats::pnorm(a, lower.tail = FALSE, log.p = TRUE)
      l2 <- stats::pnorm(b, lower.tail = FALSE, log.p = TRUE)
      ref_log_mass[i] <- l1 + log1p(-exp(l2 - l1))
    } else {
      l1 <- stats::pnorm(b, log.p = TRUE)
      l2 <- stats::pnorm(a, log.p = TRUE)
      ref_log_mass[i] <- l1 + log1p(-exp(l2 - l1))
    }
  }
  ref <- stats::dnorm(x, mu, sd, log = TRUE) - ref_log_mass
  rel <- max(abs(as.numeric(out) - ref) / pmax(abs(ref), 1e-12))
  expect_lte(rel, 1e-12)

  # 界外回傳 -Inf 且仍為 float64
  oob <- td_norm_trunc(c(-2.0, 3.0), 0, 1, lo = -1, hi = 2)
  expect_true(oob$dtype == dt)
  expect_identical(as.numeric(oob), c(-Inf, -Inf))

  # 一階與二階導數（混合 ±Inf 邊界與極端左右尾皆無 NaN）
  check_autograd_1_2(
    function(th) {
      td_norm_trunc(
        x = c(0.4, 1.2, -0.8, 0.3),
        mean = th[1L],
        sd = torch::torch_exp(th[2L]),
        lo = c(-Inf, 0.0, -Inf, -1.0),
        hi = c(Inf, Inf, 0.0, 2.0)
      )$sum()
    },
    c(0.25, log(1.3))
  )
  check_autograd_1_2(
    function(th) {
      td_norm_trunc(
        x = -10.4,
        mean = th[1L],
        sd = torch::torch_exp(th[2L]),
        lo = -11.0,
        hi = -10.0
      )$sum()
    },
    c(0.1, log(1.0)),
    h1 = 1e-5,
    h2 = 1e-4
  )
  check_autograd_1_2(
    function(th) {
      td_norm_trunc(
        x = 10.4,
        mean = th[1L],
        sd = torch::torch_exp(th[2L]),
        lo = 10.0,
        hi = 11.0
      )$sum()
    },
    c(0.1, log(1.0)),
    h1 = 1e-5,
    h2 = 1e-4
  )
})

test_that("6. td_norm_cens: values for status -1/0/1/2 (incl. NA & extreme tails) and 1st/2nd autograd", {
  skip_if_no_torch()
  old_th <- torch::torch_get_num_threads()
  torch::torch_set_num_threads(1L)
  on.exit(torch::torch_set_num_threads(old_th), add = TRUE)

  dt <- torch::torch_float64()

  # 測試 1：門檻由 x 傳入（status = 0, 1, -1），區間由 lo/hi 傳入（status = 2），含極端尾端
  x <- c(0.5, 2.0, -1.8, 0.0, 25.0, -25.0, 0.0)
  mu <- c(0.2, 0.3, 0.4, 0.1, 0.0, 0.0, 0.0)
  sd <- c(1.1, 0.8, 1.3, 1.2, 1.0, 1.0, 1.0)
  lo <- c(-Inf, -Inf, -Inf, -0.5, -Inf, -Inf, 10.0)
  hi <- c(Inf, Inf, Inf, 1.2, Inf, Inf, 11.0)
  st <- c(0L, 1L, -1L, 2L, 1L, -1L, 2L)

  out <- td_norm_cens(x, mu, sd, lo = lo, hi = hi, status = st)
  expect_true(out$dtype == dt)
  expect_true(all(is.finite(as.numeric(out))))

  l_int_tail <- stats::pnorm(10.0, lower.tail = FALSE, log.p = TRUE) +
    log1p(-exp(stats::pnorm(11.0, lower.tail = FALSE, log.p = TRUE) -
      stats::pnorm(10.0, lower.tail = FALSE, log.p = TRUE)))
  ref <- c(
    stats::dnorm(0.5, 0.2, 1.1, log = TRUE),
    stats::pnorm((2.0 - 0.3) / 0.8, lower.tail = FALSE, log.p = TRUE),
    stats::pnorm((-1.8 - 0.4) / 1.3, log.p = TRUE),
    log(stats::pnorm((1.2 - 0.1) / 1.2) - stats::pnorm((-0.5 - 0.1) / 1.2)),
    stats::pnorm(25.0, lower.tail = FALSE, log.p = TRUE),
    stats::pnorm(-25.0, log.p = TRUE),
    l_int_tail
  )
  rel <- max(abs(as.numeric(out) - ref) / pmax(abs(ref), 1e-12))
  expect_lte(rel, 1e-12)

  # 測試 2：設限列 x 為 NA，門檻由 lo（status=1）與 hi（status=-1）傳入
  x_na <- c(0.5, NA_real_, NA_real_, NA_real_)
  lo_na <- c(-Inf, 2.0, -Inf, -0.5)
  hi_na <- c(Inf, Inf, -1.8, 1.2)
  st_na <- c(0L, 1L, -1L, 2L)
  out_na <- td_norm_cens(x_na, mu[1:4], sd[1:4], lo = lo_na, hi = hi_na, status = st_na)
  expect_true(out_na$dtype == dt)
  expect_lte(max(abs(as.numeric(out_na) - ref[1:4]) / pmax(abs(ref[1:4]), 1e-12)), 1e-12)

  # 非法 status 報錯
  expect_error(td_norm_cens(0, 0, 1, status = 3L), "status")

  # 一階與二階導數（含 NA 與所有四種 status）
  check_autograd_1_2(
    function(th) {
      td_norm_cens(
        x = x_na,
        mean = th[1L],
        sd = torch::torch_exp(th[2L]),
        lo = lo_na,
        hi = hi_na,
        status = st_na
      )$sum()
    },
    c(0.3, log(1.1))
  )
  check_autograd_1_2(
    function(th) {
      td_norm_cens(
        x = c(25.0, -25.0, NA_real_),
        mean = th[1L],
        sd = torch::torch_exp(th[2L]),
        lo = c(-Inf, -Inf, 10.0),
        hi = c(Inf, Inf, 11.0),
        status = c(1L, -1L, 2L)
      )$sum()
    },
    c(0.05, log(1.0)),
    h1 = 1e-5,
    h2 = 1e-4
  )
})

test_that("7. td_mnorm_rows: shared and batched Cholesky [R, m] values and 1st/2nd autograd", {
  skip_if_no_torch()
  old_th <- torch::torch_get_num_threads()
  torch::torch_set_num_threads(1L)
  on.exit(torch::torch_set_num_threads(old_th), add = TRUE)

  dt <- torch::torch_float64()
  set.seed(2026)

  # 1) 共用 [m, m] Cholesky 與 [R, m] 觀測（含極端尾端列）
  r_cnt <- 5L
  m_dim <- 3L
  x_mat <- matrix(stats::rnorm(r_cnt * m_dim), nrow = r_cnt, ncol = m_dim)
  x_mat[r_cnt, ] <- c(12.0, -10.0, 9.0)
  mu_vec <- c(0.5, -0.3, 1.2)
  a0 <- matrix(c(1.3, 0.4, -0.2, 0.0, 0.9, 0.5, 0.0, 0.0, 1.1), nrow = m_dim, ncol = m_dim, byrow = FALSE)
  sigma0 <- a0 %*% t(a0)

  out_shared <- td_mnorm_rows(x_mat, mu_vec, a0)
  expect_true(out_shared$dtype == dt)
  expect_identical(as.integer(out_shared$shape), r_cnt)
  # reference in base R: the multivariate normal log density by solve() and determinant(), not by a Cholesky factor
  ref_dmvnorm <- function(v, mu, s) {
    -0.5 * (length(v) * log(2 * pi) + as.numeric(determinant(s)$modulus) + sum((v - mu) * solve(s, v - mu)))
  }
  ref_shared <- vapply(
    seq_len(r_cnt),
    function(i) ref_dmvnorm(x_mat[i, ], mu_vec, sigma0),
    numeric(1)
  )
  expect_lte(max(abs(as.numeric(out_shared) - ref_shared) / pmax(abs(ref_shared), 1e-12)), 1e-12)

  # 2) 每列獨立 [R, m, m] 批次 Cholesky 與 [R, m] mu
  mu_mat <- matrix(stats::rnorm(r_cnt * m_dim), nrow = r_cnt, ncol = m_dim)
  chol_arr <- array(0, dim = c(r_cnt, m_dim, m_dim))
  ref_batch <- numeric(r_cnt)
  for (i in seq_len(r_cnt)) {
    raw_i <- matrix(stats::rnorm(m_dim * m_dim), m_dim, m_dim)
    sig_i <- crossprod(raw_i) + diag(m_dim) * 0.6
    li <- t(chol(sig_i))
    chol_arr[i, , ] <- li
    ref_batch[i] <- ref_dmvnorm(x_mat[i, ], mu_mat[i, ], sig_i)
  }
  out_batch <- td_mnorm_rows(x_mat, mu_mat, chol_arr)
  expect_true(out_batch$dtype == dt)
  expect_identical(as.integer(out_batch$shape), r_cnt)
  expect_lte(max(abs(as.numeric(out_batch) - ref_batch) / pmax(abs(ref_batch), 1e-12)), 1e-12)

  # 3) m = 1 邊界情況
  x_1d <- matrix(c(-1.0, 0.5, 4.0), ncol = 1L)
  out_m1 <- td_mnorm_rows(x_1d, 0.2, matrix(1.5, 1L, 1L))
  expect_true(out_m1$dtype == dt)
  ref_m1 <- stats::dnorm(as.numeric(x_1d), 0.2, 1.5, log = TRUE)
  expect_lte(max(abs(as.numeric(out_m1) - ref_m1) / pmax(abs(ref_m1), 1e-12)), 1e-12)

  # 4) 一階與二階導數（共用 Cholesky：對 mu 與低三角因子所有自由元素）
  x_2d <- matrix(c(-0.6, 1.1, 0.8, -0.9, 2.1, 0.3), nrow = 3L, ncol = 2L, byrow = TRUE)
  build_l2 <- function(th) {
    zero <- td_scalar(0)
    row1 <- torch::torch_stack(list(torch::torch_exp(th[3L]), zero))
    row2 <- torch::torch_stack(list(th[4L], torch::torch_exp(th[5L])))
    torch::torch_stack(list(row1, row2), dim = 1L)
  }
  check_autograd_1_2(
    function(th) {
      mu_t <- th[1:2]
      l_t <- build_l2(th)
      td_mnorm_rows(x_2d, mu_t, l_t)$sum()
    },
    c(0.2, -0.4, log(1.2), 0.35, log(0.8))
  )

  # 5) 一階與二階導數（每列批次 Cholesky [2, 2, 2]）
  x_b2 <- x_2d[1:2, , drop = FALSE]
  check_autograd_1_2(
    function(th) {
      mu_t <- th[1:4]$view(c(2L, 2L))
      zero <- td_scalar(0)
      l1 <- torch::torch_stack(list(
        torch::torch_stack(list(torch::torch_exp(th[5L]), zero)),
        torch::torch_stack(list(th[6L], torch::torch_exp(th[7L])))
      ), dim = 1L)
      l2 <- torch::torch_stack(list(
        torch::torch_stack(list(torch::torch_exp(th[8L]), zero)),
        torch::torch_stack(list(th[9L], torch::torch_exp(th[10L])))
      ), dim = 1L)
      l_bat <- torch::torch_stack(list(l1, l2), dim = 1L)
      td_mnorm_rows(x_b2, mu_t, l_bat)$sum()
    },
    c(0.1, -0.2, 0.4, 0.3, log(1.1), 0.25, log(0.9), log(0.8), -0.3, log(1.3))
  )
})

test_that("8. edge-case fixes: cloglog +710, narrow tail truncnorm, cens NA and unbounded", {
  skip_if_no_torch()
  dt <- torch::torch_float64()

  # 1) td_bern_cloglog at extreme positive eta = +710 (x = 1) must be 0 with 0 derivatives, no NaN
  eta <- torch::torch_tensor(c(710, 50), dtype = dt, requires_grad = TRUE)
  x_b <- torch::torch_tensor(c(1, 1), dtype = dt)
  val_cl <- td_bern_cloglog(x_b, eta)
  expect_equal(as.numeric(val_cl), c(0, 0), tolerance = 1e-12)
  g1_cl <- torch::autograd_grad(val_cl$sum(), eta, create_graph = TRUE)[[1L]]
  expect_true(all(is.finite(as.numeric(g1_cl))))
  expect_equal(as.numeric(g1_cl), c(0, 0), tolerance = 1e-12)
  g2_cl <- torch::autograd_grad(g1_cl$sum(), eta)[[1L]]
  expect_true(all(is.finite(as.numeric(g2_cl))))
  expect_equal(as.numeric(g2_cl), c(0, 0), tolerance = 1e-12)

  # 2) td_norm_trunc narrow intervals in far right tail [5.0, 5.001] and [20.0, 20.001]
  for (ab in list(c(5.0, 5.001, 5.0002), c(20.0, 20.001, 20.0002))) {
    x_tr <- td_scalar(ab[3L])
    a_tr <- td_scalar(ab[1L])
    b_tr <- td_scalar(ab[2L])
    check_autograd_1_2(
      function(th) td_norm_trunc(x_tr, th[1L], torch::torch_exp(th[2L]), a_tr, b_tr),
      c(0.0, log(1.0)),
      h1 = 1e-4,
      h2 = 1e-2,
      tol = 1e-4
    )
    th_t <- torch::torch_tensor(c(0.0, log(1.0)), dtype = dt, requires_grad = TRUE)
    g1_t <- torch::autograd_grad(
      td_norm_trunc(x_tr, th_t[1L], torch::torch_exp(th_t[2L]), a_tr, b_tr),
      th_t,
      create_graph = TRUE
    )[[1L]]
    h_mu2 <- as.numeric(torch::autograd_grad(g1_t[1L], th_t)[[1L]][1L])
    expect_lt(abs(h_mu2 - (-(0.001^2) / 12)), 1e-10)
  }

  # 3) td_norm_cens errors when observed row (status == 0) has non-finite x
  expect_error(
    td_norm_cens(
      x = torch::torch_tensor(c(0.5, NA_real_), dtype = dt),
      mean = torch::torch_tensor(c(0.0, 0.0), dtype = dt),
      sd = torch::torch_tensor(c(1.0, 1.0), dtype = dt),
      lo = torch::torch_tensor(c(0.0, 0.0), dtype = dt),
      hi = torch::torch_tensor(c(1.0, 1.0), dtype = dt),
      status = torch::torch_tensor(c(0L, 0L), dtype = torch::torch_int32())
    ),
    "must have finite x"
  )

  # 4) td_norm_cens unbounded one-sided censoring (status = 1 with lo = -Inf; status = -1 with hi = +Inf)
  x_c <- torch::torch_tensor(c(NA_real_, NA_real_), dtype = dt)
  st_c <- torch::torch_tensor(c(1L, -1L), dtype = torch::torch_int32())
  lo_c <- torch::torch_tensor(c(-Inf, 0.0), dtype = dt)
  hi_c <- torch::torch_tensor(c(0.5, Inf), dtype = dt)
  check_autograd_1_2(
    function(th) {
      mu_c <- th[1:2]
      sd_c <- torch::torch_exp(th[3:4])
      td_norm_cens(x_c, mu_c, sd_c, lo = lo_c, hi = hi_c, status = st_c)$sum()
    },
    c(0.3, -0.2, log(1.1), log(0.9)),
    tol = 1e-6
  )
})
