# 外層函數（0.5.0 從上層套件搬來）。fixtures/outer_old.rds 是搬之前的舊版在同一組問題上的結果
new_impl <- list(
  fd_fwd = lumos_fd_hessian_forward, pd_inv = lumos_pd_inverse, bfgs = lumos_bfgs,
  optimize = lumos_outer_optimize, fd_central = lumos_fd_hessian_central,
  recentre = lumos_recentre_loop, hess_pd = lumos_hess_pd,
  exact = function(eval_fn, gr, par, broken) {
    lumos_exact_hessian(eval_fn, gr, par, label = "jaba_fit",
      perturb = if (broken) function(H) {
        H[, 1] <- H[, 1] * 1.01
        H
      })
  })

test_that("outer helpers reproduce the pre-move results", {
  skip_if_no_torch()
  # not bit for bit: R's nlminb and the BLAS differ in the last digits between machines (seen: 1e-16 to 1e-15 on arm64
  # macOS, and between two Linux x86-64 machines)
  same <- function(object, expected, ...) expect_equal(object, expected, tolerance = 1e-10, ...)
  old <- readRDS(test_path("fixtures", "outer_old.rds"))
  # nlminb 在 NaN 的問題上會警告「NA/NaN function evaluation」，新舊都一樣
  new <- suppressWarnings(outer_run_all(new_impl))
  # 0.8.5 changed the BFGS line search on purpose (full step first; failure after a restart away from a stationary
  # point): its results are checked in the next test, everything else must still be identical
  qn_keys <- c("bfgs", "auto", "qn", "qn_b0")
  for (nm in names(new)) {
    if (is.list(new[[nm]]) && all(qn_keys %in% names(new[[nm]]))) {
      for (k in setdiff(names(new[[nm]]), qn_keys)) same(new[[nm]][[k]], old[[nm]][[k]], label = paste(nm, k))
    } else {
      same(new[[nm]], old[[nm]], label = nm)
    }
  }
  expect_identical(lumos_mem_budget(123456789), old$mem_override)
})

test_that("BFGS tries the full step: a quadratic in one iteration; a non-stationary stop is not convergence (0.8.5)", {
  probs <- outer_problems()
  q <- lumos_bfgs(probs$quadratic$par, probs$quadratic$fn, probs$quadratic$gr)
  expect_equal(q$iterations, 1L)
  expect_equal(q$convergence, 0L)
  r <- lumos_bfgs(probs$rosenbrock$par, probs$rosenbrock$fn, probs$rosenbrock$gr)
  expect_equal(r$convergence, 0L)
  expect_lt(max(abs(r$par - 1)), 1e-6)
  # the minimum sits on the edge of a region where the objective is NaN: not a stationary point
  n <- suppressWarnings(lumos_bfgs(probs$nan_path$par, probs$nan_path$fn, probs$nan_path$gr))
  expect_equal(n$convergence, 1L)
  expect_equal(n$par, c(0.8, -1.6, 0.4), tolerance = 1e-6)
})

test_that("BFGS and the optimiser entry solve the test problems", {
  probs <- outer_problems()
  q <- lumos_bfgs(probs$quadratic$par, probs$quadratic$fn, probs$quadratic$gr)
  expect_equal(q$convergence, 0L)
  expect_lt(max(abs(q$par - outer_c)), 1e-6)
  r <- lumos_outer_optimize(probs$rosenbrock$par, probs$rosenbrock$fn, probs$rosenbrock$gr, -Inf, Inf)
  expect_lt(max(abs(r$par - 1)), 1e-5)
  # 貼在界上：交給 nlminb
  b <- lumos_outer_optimize(probs$active_bound$par, probs$active_bound$fn, probs$active_bound$gr,
    probs$active_bound$lower, probs$active_bound$upper)
  expect_match(b$optimizer, "^qn\\+nlminb \\(bound is active\\)")
  expect_equal(b$par[2], -2.5)
  # 起點是 NaN：BFGS 失敗，交給 nlminb
  s <- lumos_bfgs(probs$nan_start$par, probs$nan_start$fn, probs$nan_start$gr)
  expect_equal(s$convergence, 1L)
  expect_equal(s$message, "non-finite objective at start")
  n <- suppressWarnings(lumos_outer_optimize(probs$nan_start$par, probs$nan_start$fn, probs$nan_start$gr, -Inf, Inf))
  expect_match(n$optimizer, "non-finite objective at start", fixed = TRUE)
})

test_that("pd inverse and the pd test handle non-positive-definite input", {
  m <- outer_matrices()
  Hi <- lumos_pd_inverse(m$indefinite)
  expect_true(all(eigen(Hi, symmetric = TRUE)$values > 0))
  expect_equal(sort(eigen(Hi, symmetric = TRUE)$values), sort(1 / c(2, 1, 0.5)), tolerance = 1e-12)
  expect_equal(solve(lumos_pd_inverse(m$pd)), m$pd, tolerance = 1e-12)
  expect_true(lumos_hess_pd(c(3, 2, 1)))
  expect_false(lumos_hess_pd(c(1, 1e-11)))
  expect_false(lumos_hess_pd(c(2, -1)))
  expect_false(lumos_hess_pd(numeric(0)))
  expect_false(lumos_hess_pd(c(1, NaN)))
})

test_that("finite-difference Hessians recover a quadratic", {
  probs <- outer_problems()
  g <- probs$quadratic$gr
  expect_equal(lumos_fd_hessian_forward(g, c(0.2, 0.1, -0.3), g(c(0.2, 0.1, -0.3))), outer_A, tolerance = 1e-8)
  # 界展開到參數長度：只給一個數和給完整的向量結果相同
  p0 <- c(0.2, 0.1, -0.3)
  expect_identical(lumos_fd_hessian_forward(g, p0, g(p0), upper = 0.2),
    lumos_fd_hessian_forward(g, p0, g(p0), rep(-Inf, 3), rep(0.2, 3)))
  expect_equal(lumos_fd_hessian_central(g, c(0.2, 0.1, -0.3)), outer_A, tolerance = 1e-8)
})

test_that("recentre loop settles or stops at the round limit", {
  cs <- outer_recentre_case(0.3)
  o <- lumos_recentre_loop(cs$opt, cs$refresh, cs$reoptimize, rounds = 50)
  expect_true(o$recentre$settled)
  expect_lt(max(abs(o$par - c(1, -1))), 1e-4)
  cs2 <- outer_recentre_case(0.3)
  o2 <- lumos_recentre_loop(cs2$opt, cs2$refresh, cs2$reoptimize, rounds = 2)
  expect_false(o2$recentre$settled)
  expect_equal(o2$recentre$rounds, 2L)
  expect_gt(o$recentre$rounds, 2L)
})

test_that("exact Hessian matches a known Hessian and refuses a broken one", {
  skip_if_no_torch()
  H <- lumos_exact_hessian(outer_exact_eval, outer_exact_gr, outer_exact_par)
  expect_lt(max(abs(H - outer_exact_H(outer_exact_par))), 1e-10)
  expect_message(
    Hb <- lumos_exact_hessian(outer_exact_eval, outer_exact_gr, outer_exact_par, label = "lab",
      perturb = function(H) {
        H[, 1] <- H[, 1] * 1.01
        H
      }),
    "^lab: exact Hessian not usable \\(H v differs")
  expect_null(Hb)
})

test_that("local threads are set for the caller and restored on exit", {
  skip_if_no_torch()
  # the libtorch of R torch on macOS lets the thread count be set only once (native parallel backend)
  testthat::skip_on_os("mac")
  old <- torch::torch_get_num_threads()
  target <- if (old == 1L) 2L else 1L
  inner <- NA_integer_
  f <- function() {
    lumos_local_threads(target)
    inner <<- torch::torch_get_num_threads()
  }
  f()
  expect_equal(inner, target)
  expect_equal(torch::torch_get_num_threads(), old)
  expect_null(lumos_local_threads(NULL))
})

test_that("lumos_auto_threads and lumos_device work cleanly across CPU and CUDA float64", {
  skip_if_no_torch()
  th_def <- lumos_auto_threads("default")
  th_den <- lumos_auto_threads("dense")
  th_wrk <- lumos_auto_threads("worker", workers = 8L)
  expect_true(is.integer(th_def) && th_def >= 1L && th_def <= 4L)
  expect_true(is.integer(th_den) && th_den >= th_def && th_den <= 16L)
  expect_true(is.integer(th_wrk) && th_wrk >= 1L && th_wrk <= 2L)

  old <- torch::torch_get_num_threads()
  inner_auto <- NA_integer_
  f_auto <- function() {
    lumos_local_threads("auto")
    inner_auto <<- torch::torch_get_num_threads()
  }
  f_auto()
  # where the number of threads of libtorch is fixed (macOS), lumos leaves it alone
  expect_equal(inner_auto, if (lumos:::lumos_threads_settable()) th_def else old)
  expect_equal(torch::torch_get_num_threads(), old)

  expect_null(lumos_device(NULL))
  expect_identical(lumos_device("cpu")$type, "cpu")
  expect_error(lumos_device("mps"), "float64")
  dev_auto <- lumos_device("auto")
  expect_true(dev_auto$type %in% c("cpu", "cuda"))
  expect_identical(dev_auto$type == "cuda", lumos_cuda_f64_available())

  if (lumos_cuda_f64_available()) {
    dev_g <- lumos_device("cuda")
    # Verify Windows NVRTC PATH fix: t_log_ndtr on CUDA works without manual PATH setup
    z_g <- torch::torch_tensor(c(-15, 0, 5), dtype = torch::torch_float64(), device = dev_g)
    expect_true(all(is.finite(as.numeric(t_log_ndtr(z_g)$to(device = "cpu")))))
    # Verify lumos_exact_hessian with device = "cuda"
    A_g <- torch::torch_tensor(diag(c(2, 3, 4)), dtype = torch::torch_float64(), device = dev_g)
    eval_g <- function(p) 0.5 * (p * torch::torch_matmul(A_g, p))$sum()
    gr_g <- function(p) c(2, 3, 4) * p
    H_g <- lumos_exact_hessian(eval_g, gr_g, c(1, -1, 0.5), device = dev_g)
    expect_lt(max(abs(H_g - diag(c(2, 3, 4)))), 1e-12)
  }
})
