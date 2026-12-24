# 單位抽樣來自連續後驗：和細格點的 CDF 比，不和求積節點比
rasch_mod <- function(y, points = 7L) {
  dt <- torch::torch_float64()
  list(par = list(b = torch::torch_zeros(ncol(y), dtype = dt)), d = 1L, points = points, n_unit = nrow(y),
    data = list(y = torch::torch_tensor(y, dtype = dt)),
    lj = function(par, u, dat) {
      eta <- u - par$b$reshape(c(1L, 1L, -1L))
      (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$squeeze(3L)^2
    })
}

test_that("one-dimensional unit draws follow the fine-grid CDF, in C++ and in R", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(1)
  n <- 40L
  y <- matrix(as.numeric(runif(n * 5L) < plogis(rnorm(n) - rep(seq(-1.5, 1.5, length.out = 5L), each = n))), n)
  y[1, ] <- 0
  y[2, ] <- 1
  sp <- lumos_setup(rasch_mod(y), backend = if (lumos_ad_available()) "cpp" else "r")
  f <- lumos_fit(sp, se = TRUE, threads = 1L)
  b <- lumos_pack(f$par)
  one <- function(cpp, m) {
    old <- options(lumos.unit_cpp = cpp)
    on.exit(options(old))
    # 外層固定在估計值附近不動（步長 0 的鏈），只看單位抽樣
    suppressWarnings(lumos_draws(f, sampler = "mala", n_chains = 8L, n_warmup = 1L, n_samples = 250L, step_size = 1e-9,
      init_sd = 0, seed = 3L, threads = 2L, units = TRUE, unit_draws = m))$units
  }
  d <- one(TRUE, 2000L)
  M <- dim(d$draws)[1L]
  expect_gt(M, 1500)
  g <- seq(-7, 7, by = 0.005)
  ks <- vapply(seq_len(n), \(i) {
    lp <- rowSums(outer(g, b, \(t, bb) plogis(t - bb, log.p = TRUE)) * rep(y[i, ], each = length(g)) +
      outer(g, b, \(t, bb) plogis(bb - t, log.p = TRUE)) * rep(1 - y[i, ], each = length(g))) - g^2 / 2
    cdf <- cumsum(exp(lp - max(lp)))
    F <- approxfun(g, cdf / cdf[length(cdf)], rule = 2)
    x <- sort(d$draws[, i, 1L])
    max(abs(F(x) - seq_len(M) / M), abs(F(x) - (seq_len(M) - 1) / M))
  }, numeric(1))
  # 7 個節點抽樣時的距離約 0.2；連續抽樣時 40 個單位最大的約 1.9 / sqrt(M)
  expect_lt(max(ks), 2.2 / sqrt(M))
  expect_lt(mean(ks * sqrt(M)), 1.05)
  expect_equal(length(unique(d$draws[, 1L, 1L])), M)
  if (lumos_ad_available()) expect_equal(one(FALSE, 12L)$draws, one(TRUE, 12L)$draws, tolerance = 1e-8)
})

test_that("two-dimensional unit draws have the quantiles of the fine grid, also with skewed posteriors", {
  skip_if_no_torch()
  dt <- torch::torch_float64()
  torch::torch_set_num_threads(1L)
  set.seed(2)
  n <- 12L
  a <- cbind(c(1.5, 1.5, 1.2, 0.8, 0, 0, 0.6, 0), c(0, 0, 0.6, 0.8, 2, 1.4, 1.1, 1.8))
  b0 <- seq(-1, 1, length.out = 8L)
  y <- matrix(as.numeric(runif(n * 8L) < 0.5), n)
  y[1, ] <- 1
  y[2, ] <- 0
  at <- torch::torch_tensor(a, dtype = dt)
  mod <- list(par = list(b = torch::torch_tensor(b0, dtype = dt)), d = 2L, points = 7L, n_unit = n,
    data = list(y = torch::torch_tensor(y, dtype = dt)),
    prior = function(par) par$b$pow(2)$sum() * 0.5,
    lj = function(par, u, dat) {
      eta <- torch::torch_matmul(u, at$t()) - par$b$reshape(c(1L, 1L, -1L))
      (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L)
    })
  f <- lumos_fit(lumos_setup(mod, backend = if (lumos_ad_available()) "cpp" else "r"), se = TRUE, threads = 1L)
  b <- lumos_pack(f$par)
  one <- function(cpp, m) {
    old <- options(lumos.unit_cpp = cpp)
    on.exit(options(old))
    suppressWarnings(lumos_draws(f, sampler = "mala", n_chains = 8L, n_warmup = 1L, n_samples = 500L, step_size = 1e-9,
      init_sd = 0, seed = 3L, threads = 2L, units = TRUE, unit_draws = m))$units
  }
  d <- one(TRUE, 4000L)
  M <- dim(d$draws)[1L]
  g <- seq(-6, 6, by = 0.04)
  uu <- as.matrix(expand.grid(g, g))
  eta <- uu %*% t(a) - rep(b, each = nrow(uu))
  p <- c(0.025, 0.25, 0.5, 0.75, 0.975)
  z <- unlist(lapply(seq_len(n), \(i) {
    lp <- as.numeric(eta %*% y[i, ]) - rowSums(log1p(exp(eta))) - rowSums(uu^2) / 2
    w <- matrix(exp(lp - max(lp)), length(g))
    w <- w / sum(w)
    lapply(1:2, \(k) {
      cdf <- cumsum(if (k == 1L) rowSums(w) else colSums(w)) - 0.5 * (if (k == 1L) rowSums(w) else colSums(w))
      q <- quantile(d$draws[, i, k], p)
      (approx(g, cdf, q)$y - p) / sqrt(p * (1 - p) / M)
    })
  }))
  expect_lt(max(abs(z)), 4.5)
  expect_lt(sqrt(mean(z^2)), 1.35)
  expect_true(all(d$accept > 0.3))
  if (lumos_ad_available()) expect_equal(one(FALSE, 12L)$draws, one(TRUE, 12L)$draws, tolerance = 1e-8)
})

test_that("the interpolated inverse CDF is exact for a normal and stays inside a cliff", {
  z <- sinh(0.32 * (-12:12))
  u <- c(0.001, 0.1, 0.5, 0.9, 0.999)
  got <- lumos:::um_draw_grid(matrix(rep(-z^2 / 2, each = 5L), 5L), u)
  expect_equal(got, qnorm(u), tolerance = 2e-2)
  # 截在 0 以上的常態：0 以下密度為 0
  lf <- ifelse(z >= 0, -z^2 / 2, -Inf)
  got <- lumos:::um_draw_grid(matrix(rep(lf, each = 5L), 5L), u)
  expect_true(all(got >= 0))
  expect_equal(got, qnorm((1 + u) / 2), tolerance = 2e-2)
})
