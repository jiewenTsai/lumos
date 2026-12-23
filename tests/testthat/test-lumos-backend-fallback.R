# lumos：C++ 引擎跑不了模型時（lj 在 R 讀張量的值，tape 錄不下來）。
# backend = "cpp" 要報錯，"auto" 改用 R 引擎並警告一次，"r" 沒有訊息。以前三種都安靜地用 R 引擎
skip_if_not(lumos_ad_available())

fb_model <- function(read, N = 200L, J = 5L) {
  set.seed(3); a <- exp(rnorm(J, 0, 0.3)); b <- rnorm(J); th <- rnorm(N)
  y <- matrix(as.numeric(runif(N * J) < plogis(outer(th, a) - matrix(b, N, J, byrow = TRUE))), N, J)
  tt <- function(v) torch::torch_tensor(v, dtype = torch::torch_float64())$clone()
  list(d = 1L, points = 9L, par = list(la = tt(rep(0, J)), b = tt(rep(0, J))), data = list(y = tt(y)),
    lj = function(par, u, dat) {
      # 在 R 讀一個和參數有關的值：tape 不能錄
      sc <- if (read && as.numeric(par$b$sum()) > 1e9) 2 else 1
      eta <- par$la$exp() * u * sc - par$b
      (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
    })
}

test_that("a model the C++ engine cannot run: cpp stops, auto warns once, r is silent", {
  fit <- function(read, be) lumos_fit(lumos_setup(fb_model(read), backend = be), se = FALSE, threads = 1L)
  ok <- expect_no_warning(fit(FALSE, "auto"))
  expect_identical(ok$backend, "cpp")
  expect_error(fit(TRUE, "cpp"), "backend = \"cpp\" was asked for, but the C++ engine cannot run this model", fixed = TRUE)
  w <- character()
  fa <- withCallingHandlers(fit(TRUE, "auto"), warning = function(m) {
    w <<- c(w, conditionMessage(m))
    invokeRestart("muffleWarning")
  })
  expect_length(w, 1L)
  expect_match(w, "the R engine is used instead")
  expect_match(w, "read in R")
  expect_identical(fa$backend, "r")
  expect_true(nzchar(fa$backend_why))
  fr <- expect_no_warning(fit(TRUE, "r"))
  expect_identical(fr$backend, "r")
  # 三種引擎走到同一個解
  expect_equal(fa$value, ok$value, tolerance = 1e-8)
  expect_equal(fr$value, fa$value, tolerance = 1e-10)
})
