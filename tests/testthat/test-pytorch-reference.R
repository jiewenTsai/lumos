# 對照 inst/pytorch-reference/：同一份資料用 PyTorch（torch.func）獨立寫的程式，在 lumos 的最佳點上算出
# 24424.0948795191（2026-12-24，PyTorch 2.10.0）。這裡重新產生資料、用 lumos 擬合，比目標函數

test_that("the 2PL objective equals the recorded PyTorch reference", {
  skip_if_not_installed("torch")
  skip_if_not(torch::torch_is_installed())
  N <- 2000L
  J <- 20L
  set.seed(11)
  a <- exp(stats::rnorm(J, 0, 0.3))
  b <- stats::rnorm(J)
  th <- stats::rnorm(N)
  y <- matrix(as.numeric(stats::runif(N * J) < stats::plogis(outer(th, a) - matrix(b, N, J, byrow = TRUE))), N, J)
  f64 <- function(v) torch::torch_tensor(v, dtype = torch::torch_float64())$clone()
  model <- list(d = 1L, points = 15L, par = list(la = f64(rep(0, J)), b = f64(rep(0, J))), data = list(y = f64(y)),
    lj = function(par, u, dat) {
      eta <- par$la$exp() * u - par$b
      (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
    })
  fit <- suppressWarnings(lumos_fit(lumos_setup(model), se = FALSE, threads = 1L))
  expect_identical(as.integer(fit$convergence), 0L)
  # 兩個程式在同一組參數上差 7.3e-12。最佳化停的位置在不同機器上可能差一點，所以容許 1e-6
  expect_equal(fit$value, 24424.0948795191, tolerance = 1e-6 / 24424)
})
