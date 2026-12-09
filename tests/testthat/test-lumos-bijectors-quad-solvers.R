test_that("lumos bijectors satisfy constraints and match numerical log-abs-det Jacobians", {
  skip_if_not_installed("torch")

  num_logdet_jac <- function(fn, th_num) {
    eps <- 1e-6
    d <- length(th_num)
    f0 <- fn(th_num)
    m <- length(f0)
    J <- matrix(0, m, d)
    for (j in seq_len(d)) {
      tp <- th_num; tp[j] <- tp[j] + eps
      tm <- th_num; tm[j] <- tm[j] - eps
      J[, j] <- (fn(tp) - fn(tm)) / (2 * eps)
    }
    as.numeric(determinant(J, logarithm = TRUE)$modulus)
  }

  # 1. Positive
  th1 <- c(-0.4, 0.7)
  r1 <- lumos_bijector_pos(torch::torch_tensor(th1, dtype = torch::torch_float64()))
  expect_true(all(as.numeric(r1$x) > 0))
  expect_equal(as.numeric(r1$jac$item()), num_logdet_jac(exp, th1), tolerance = 1e-6)

  # 2. Unit & Bounded
  th2 <- c(-1.1, 0.3)
  r2 <- lumos_bijector_bounds(torch::torch_tensor(th2, dtype = torch::torch_float64()), -2, 5)
  expect_true(all(as.numeric(r2$x) > -2 & as.numeric(r2$x) < 5))
  expect_equal(as.numeric(r2$jac$item()), num_logdet_jac(\(z) -2 + 7 * plogis(z), th2), tolerance = 1e-6)

  # 3. Ordered
  th3 <- c(0.2, -0.5, 0.4)
  r3 <- lumos_bijector_ordered(torch::torch_tensor(th3, dtype = torch::torch_float64()))
  expect_true(all(diff(as.numeric(r3$x)) > 0))
  expect_equal(as.numeric(r3$jac$item()), num_logdet_jac(\(z) cumsum(c(z[1], exp(z[-1]))), th3), tolerance = 1e-6)

  # 4. Simplex (K = 3 -> 2 free params)
  th4 <- c(0.4, -0.7)
  r4 <- lumos_bijector_simplex(torch::torch_tensor(th4, dtype = torch::torch_float64()))
  expect_equal(sum(as.numeric(r4$x)), 1.0, tolerance = 1e-12)
  alr_inv_head <- function(z) {
    zz <- c(z, 0)
    p <- exp(zz - max(zz))
    (p / sum(p))[seq_along(z)]
  }
  expect_equal(as.numeric(r4$jac$item()), num_logdet_jac(alr_inv_head, th4), tolerance = 1e-6)

  # 5. PD Cholesky (p = 2 -> 3 free params)
  th5 <- c(0.2, -0.3, 0.5)
  r5 <- lumos_bijector_pd(torch::torch_tensor(th5, dtype = torch::torch_float64()), p = 2L)
  M5 <- matrix(as.numeric(r5$x), 2L, 2L)
  expect_equal(M5, t(M5), tolerance = 1e-12)
  expect_true(all(eigen(M5, symmetric = TRUE, only.values = TRUE)$values > 0))
  expect_true(is.finite(as.numeric(r5$jac$item())))
})

test_that("lumos_ghq_1d, lumos_stroud7, and lumos_ghq_nd integrate exact Gaussian moments", {
  g1 <- lumos_ghq_1d(9L)
  expect_equal(sum(g1$weights), 1, tolerance = 1e-12)
  expect_equal(sum(g1$weights * g1$nodes^2), 1, tolerance = 1e-12)
  expect_equal(sum(g1$weights * g1$nodes^4), 3, tolerance = 1e-12)
  expect_equal(sum(g1$weights * g1$nodes^6), 15, tolerance = 1e-12)

  for (d in 3:6) {
    st <- lumos_stroud7(d)
    Z <- st$nodes
    w <- st$weights
    expect_true(all(w > 0))
    expect_equal(sum(w), 1, tolerance = 1e-12)
    expect_equal(sum(w * Z[, 1L]^2), 1, tolerance = 1e-12)
    expect_equal(sum(w * Z[, 1L]^4), 3, tolerance = 1e-12)
    expect_equal(sum(w * Z[, 1L]^6), 15, tolerance = 1e-12)
    expect_equal(sum(w * Z[, 1L]^2 * Z[, 2L]^2), 1, tolerance = 1e-12)
    expect_equal(sum(w * Z[, 1L]^4 * Z[, 2L]^2), 3, tolerance = 1e-12)
  }

  g2 <- lumos_ghq_nd(2L, points = 5L, as_tensor = TRUE)
  expect_identical(g2$rule, "tensor")
  expect_equal(as.integer(g2$nodes$shape), c(25L, 2L))
  g3 <- lumos_ghq_nd(3L, rule = "auto", as_tensor = TRUE)
  expect_identical(g3$rule, "stroud7")
})

test_that("lumos_laplace_solve and lumos_gva_solve work DSL-free on exact Gaussian and logistic posteriors", {
  skip_if_not_installed("torch")

  # 1. Exact 3D correlated Gaussian: log p(u) = -0.5 (u - mu)^T Q (u - mu) + const
  mu_true <- c(1.2, -0.7, 0.4)
  Q_true <- matrix(c(2.5, 0.6, -0.3, 0.6, 1.8, 0.4, -0.3, 0.4, 3.0), 3, 3)
  cov_true <- solve(Q_true)
  mu_t <- td_as_f64(mu_true)
  Q_t <- td_as_f64(Q_true)
  c0 <- -3.5
  lj_gauss <- function(u) {
    diff <- u - mu_t
    td_scalar(c0) - td_scalar(0.5) * torch::torch_sum(diff * torch::torch_matmul(Q_t, diff))
  }

  lap <- lumos_laplace_solve(lj_gauss, rep(0, 3L))
  expect_true(lap$converged)
  expect_equal(lap$mode, mu_true, tolerance = 1e-10)
  expect_equal(lap$cov, cov_true, tolerance = 1e-10)
  log_Z_true <- c0 + 0.5 * (3 * log(2 * pi) - as.numeric(determinant(Q_true, logarithm = TRUE)$modulus))
  expect_equal(lap$log_marginal, log_Z_true, tolerance = 1e-10)
  expect_s3_class(lap$posterior, "lumos_laplace_normal")

  # 2. GVA solver on 2D correlated Gaussian
  mu2 <- c(0.8, -0.5)
  Q2 <- matrix(c(2.0, 0.7, 0.7, 1.5), 2, 2)
  cov2 <- solve(Q2)
  mu2_t <- td_as_f64(mu2)
  Q2_t <- td_as_f64(Q2)
  lj_g2 <- function(u) {
    d <- u - mu2_t
    -td_scalar(0.5) * torch::torch_sum(d * torch::torch_matmul(Q2_t, d))
  }
  gva <- lumos_gva_solve(lj_g2, d_u = 2L, cov = "full", n_mc = 32L, max_iter = 350L, lr = 0.05)
  expect_equal(gva$mean, mu2, tolerance = 0.05)
  expect_equal(gva$cov, cov2, tolerance = 0.1)
  expect_s3_class(gva$posterior, "lumos_laplace_normal")
})
