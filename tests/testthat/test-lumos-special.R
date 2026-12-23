# lumos 0.8.0：libtorch 沒有的特殊函數與索引（src/lumos_special.cpp）、C++ 的 Halton、FFT 的 ESS
skip_if_not(lumos_ad_available())
f64 <- function(x, rg = FALSE) torch::torch_tensor(x, dtype = torch::torch_float64(), requires_grad = rg)

test_that("incomplete beta, t and gamma functions match R", {
  set.seed(1)
  a <- exp(runif(300, log(0.05), log(200))); b <- exp(runif(300, log(0.05), log(200))); x <- runif(300)
  expect_equal(as.numeric(t_betainc(a, b, x)), pbeta(x, a, b), tolerance = 1e-11)
  df <- exp(runif(300, log(0.3), log(300))); q <- rnorm(300, 0, 4)
  expect_equal(as.numeric(t_stdtr(df, q)), pt(q, df), tolerance = 1e-11)
  expect_equal(as.numeric(t_gammainc(a, x * 50)), pgamma(x * 50, a), tolerance = 1e-12)
  expect_equal(as.numeric(t_gammaincc(a, x * 50)), pgamma(x * 50, a, lower.tail = FALSE), tolerance = 1e-12)
  expect_equal(as.numeric(t_betainc(2, 3, c(0, 1))), c(0, 1))
})

test_that("gradients in every argument match differences of R's functions", {
  cd <- function(f, u, h = 1e-5 * max(1, abs(u))) (f(u + h) - f(u - h)) / (2 * h)
  pts <- list(c(0.7, 2.3, 0.2), c(5, 1.5, 0.8), c(30, 40, 0.45))
  for (p in pts) {
    A <- f64(p[1], TRUE); B <- f64(p[2], TRUE); X <- f64(p[3], TRUE)
    t_betainc(A, B, X)$backward()
    expect_equal(as.numeric(A$grad), cd(\(u) pbeta(p[3], u, p[2]), p[1]), tolerance = 1e-6)
    expect_equal(as.numeric(B$grad), cd(\(u) pbeta(p[3], p[1], u), p[2]), tolerance = 1e-6)
    expect_equal(as.numeric(X$grad), dbeta(p[3], p[1], p[2]), tolerance = 1e-10)
  }
  G <- f64(c(0.5, 3, 40), TRUE); t_gammainc(G, c(0.3, 4, 35))$sum()$backward()
  expect_equal(as.numeric(G$grad), sapply(1:3, \(i) cd(\(u) pgamma(c(0.3, 4, 35)[i], u), c(0.5, 3, 40)[i])), tolerance = 1e-6)
  D <- f64(c(3, 12), TRUE); Q <- f64(c(-1.2, 2), TRUE); t_stdtr(D, Q)$sum()$backward()
  expect_equal(as.numeric(Q$grad), dt(c(-1.2, 2), c(3, 12)), tolerance = 1e-10)
  expect_equal(as.numeric(D$grad), sapply(1:2, \(i) cd(\(u) pt(c(-1.2, 2)[i], u), c(3, 12)[i])), tolerance = 1e-6)
})

test_that("second derivatives: in x they work, in a they stop", {
  X <- f64(0.3, TRUE)
  g <- torch::autograd_grad(t_betainc(2, 3, X), X, create_graph = TRUE)[[1]]
  h <- 1e-6
  expect_equal(as.numeric(torch::autograd_grad(g, X)[[1]]), (dbeta(0.3 + h, 2, 3) - dbeta(0.3 - h, 2, 3)) / (2 * h), tolerance = 1e-7)
  A <- f64(2, TRUE)
  g <- torch::autograd_grad(t_betainc(A, 3, 0.3), A, create_graph = TRUE)[[1]]
  expect_error(torch::autograd_grad(g, A), "not implemented")
})

test_that("index from 1 is never read in R: a tape takes it as an input", {
  x <- f64(c(10, 20, 30, 40), TRUE)
  expect_equal(as.numeric(lumos_index_select(x, 1L, c(3L, 1L, 3L))), c(30, 10, 30))
  M <- f64(matrix(1:12, 3))
  expect_equal(as.numeric(lumos_gather(M, 2L, matrix(c(2L, 3L, 1L), 3))), c(4, 8, 3))
  f <- function(x, i) (lumos_index_select(x, 1L, i) * f64(1:3))$sum() + t_betainc(f64(2), f64(3), torch::torch_sigmoid(x))$sum()
  i1 <- torch::torch_tensor(c(1L, 2L, 3L), dtype = torch::torch_long())
  i2 <- torch::torch_tensor(c(4L, 4L, 2L), dtype = torch::torch_long())
  tp <- lumos_tape(f, list(x, i1))
  expect_true(any(grepl("lumos::betainc", attr(tp, "ops"))))
  expect_equal(as.numeric(tp(x, i2)), as.numeric(f(x, i2)), tolerance = 1e-14)
  expect_equal(as.numeric(torch::autograd_grad(tp(x, i2), x)[[1]]), as.numeric(torch::autograd_grad(f(x, i2), x)[[1]]))
})

test_that("Halton in C++ has no dimension limit and keeps the old points", {
  old <- function(q, d) {
    primes <- c(2, 3, 5, 7, 11, 13, 17, 19, 23, 29)[seq_len(d)]
    vapply(primes, \(b) { i <- seq_len(q); f <- 1; r <- numeric(q)
      while (any(i > 0)) { f <- f / b; r <- r + f * (i %% b); i <- i %/% b }; r }, numeric(q))
  }
  expect_identical(lumos_halton(777, 10), old(777, 10))
  h <- lumos_halton(50, 25)
  expect_equal(dim(h), c(50L, 25L))
  expect_equal(h[1, 25], 1 / 97)  # the 25th prime
})

test_that("ESS by FFT equals the lag-by-lag sum", {
  f <- lumos:::mcmc_diagnostics
  src <- paste(deparse(f, width.cutoff = 500L), collapse = "\n")
  pat <- "(?s)Np <- stats::nextn.*?rho <- 1 - \\(W - acov\\[-1L\\]\\)/var_hat"
  expect_true(grepl(pat, src, perl = TRUE))
  loop <- "rho <- numeric(max_lag); for (lag in seq_len(max_lag)) { acov <- mean(colSums(sp_c[seq_len(N - lag), , drop = FALSE] * sp_c[(lag + 1L):N, , drop = FALSE])/N); rho[lag] <- 1 - (W - acov)/var_hat }"
  g <- eval(parse(text = sub(pat, loop, src, perl = TRUE))); environment(g) <- environment(f)
  set.seed(3); S <- 300L; C <- 4L
  dr <- array(0, c(S, C, 3L)); for (j in 1:3) for (c in 1:C) dr[, c, j] <- stats::arima.sim(list(ar = c(0.2, 0.7, 0.95)[j]), S)
  expect_equal(f(dr)$ess, g(dr)$ess, tolerance = 1e-10)
})
