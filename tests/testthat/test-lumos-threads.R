# lumos：執行緒。libtorch 的 intra-op 執行緒數在 native 平行後端（macOS）只能設一次：不能設的時候完全不碰，
# 不在 stderr 洗出 "Cannot set number of intraop threads"；結果與執行緒數無關
skip_if_not(lumos_ad_available())

thr_model <- function(N = 300L, J = 6L, pts = 9L) {
  set.seed(11); a <- exp(rnorm(J, 0, 0.3)); b <- rnorm(J); th <- rnorm(N)
  y <- matrix(as.numeric(runif(N * J) < plogis(outer(th, a) - matrix(b, N, J, byrow = TRUE))), N, J)
  tt <- function(v) torch::torch_tensor(v, dtype = torch::torch_float64())$clone()
  list(d = 1L, points = pts, par = list(la = tt(rep(0, J)), b = tt(rep(0, J))), data = list(y = tt(y)),
    lj = function(par, u, dat) {
      eta <- par$la$exp() * u - par$b
      (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
    })
}

test_that("the fit does not depend on the number of threads, and leaves torch's own count alone", {
  before <- torch::torch_get_num_threads()
  fit <- function(thr) lumos_fit(lumos_setup(thr_model(), backend = "cpp"), se = TRUE, threads = thr, chunk = 50L)
  f1 <- fit(1L); f4 <- fit(4L)
  expect_identical(f1$backend, "cpp"); expect_identical(f4$backend, "cpp")
  expect_identical(f4$value, f1$value)
  expect_identical(lumos_pack(f4$par), lumos_pack(f1$par))
  expect_identical(f4$se, f1$se)
  expect_identical(torch::torch_get_num_threads(), before)
})

test_that("lumos_local_threads sets and restores where libtorch allows it, and does nothing where it does not", {
  ok <- lumos_threads_settable()
  expect_true(is.logical(ok) && length(ok) == 1L && !is.na(ok))
  old <- torch::torch_get_num_threads()
  target <- if (old == 1L) 2L else 1L
  inner <- NA_integer_
  f <- function() {
    lumos_local_threads(target)
    inner <<- torch::torch_get_num_threads()
  }
  f()
  expect_equal(inner, if (ok) target else old)
  expect_equal(torch::torch_get_num_threads(), old)
  # the libtorch of R torch on macOS uses the native thread pool: the count cannot be changed back, so it is not touched
  if (identical(Sys.info()[["sysname"]], "Darwin")) expect_false(ok)
})

test_that("a fit with threads = 4 prints no libtorch warning about intra-op threads", {
  skip_on_cran()
  skip_if_not(nzchar(system.file(package = "lumos")), "lumos is not installed (a second R process must load it)")
  script <- tempfile(fileext = ".R"); err <- tempfile(); out <- tempfile()
  on.exit(unlink(c(script, err, out)), add = TRUE)
  writeLines(c(
    "suppressMessages(library(lumos))",
    paste0("thr_model <- ", paste(deparse(thr_model), collapse = "\n")),
    "f <- lumos_fit(lumos_setup(thr_model(), backend = 'cpp'), se = TRUE, threads = 4L, chunk = 50L)",
    "lumos:::lumos_local_threads(if (torch::torch_get_num_threads() == 1L) 2L else 1L)",
    "cat(sprintf('DONE %s %.6f\\n', f$backend, f$value))"), script)
  status <- system2(file.path(R.home("bin"), "Rscript"), c("--vanilla", shQuote(script)), stdout = out, stderr = err,
                    env = paste0("R_LIBS=", paste(.libPaths(), collapse = .Platform$path.sep)))
  expect_equal(status, 0L)
  expect_match(paste(readLines(out), collapse = "\n"), "DONE cpp")
  msg <- readLines(err)
  expect_length(grep("Cannot set number of intraop threads", msg), 0L)   # was 35 lines for one fit on macOS
})
