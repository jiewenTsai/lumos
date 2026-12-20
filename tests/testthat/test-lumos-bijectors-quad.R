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

test_that("lumos_ghq_1d and lumos_ghq_nd integrate exact Gaussian moments", {
  g1 <- lumos_ghq_1d(9L)
  expect_equal(sum(g1$weights), 1, tolerance = 1e-12)
  expect_equal(sum(g1$weights * g1$nodes^2), 1, tolerance = 1e-12)
  expect_equal(sum(g1$weights * g1$nodes^4), 3, tolerance = 1e-12)
  expect_equal(sum(g1$weights * g1$nodes^6), 15, tolerance = 1e-12)

  g2 <- lumos_ghq_nd(2L, points = 5L, as_tensor = TRUE)
  expect_identical(g2$rule, "tensor")
  expect_equal(as.integer(g2$nodes$shape), c(25L, 2L))
  g3 <- lumos_ghq_nd(3L, points = 3L, rule = "auto", as_tensor = TRUE)
  expect_identical(g3$rule, "tensor")
  expect_equal(as.integer(g3$nodes$shape), c(27L, 3L))
  expect_error(lumos_ghq_nd(3L, rule = "stroud7"))
})
