# 手寫的函數式模式（不經任何模式編譯器）：隨機截距常態模式，邊際概似有封閉解
#   y_ij ~ N(mu + s u_i, 1)，u_i ~ N(0, 1)，所以 y_i ~ MVN(mu, I + s^2 11')
ri_model <- function(n = 60L, j = 5L, seed = 3L, transform = TRUE) {
  set.seed(seed)
  y <- 0.4 + 0.8 * rnorm(n) + matrix(rnorm(n * j), n, j)
  tt <- function(v) torch::torch_tensor(v, dtype = torch::torch_float64())
  mod <- list(
    d = 1L, points = 15L,
    par = list(mu = tt(0), ls = tt(0)),
    data = list(y = tt(y)),
    lj = function(par, u, dat) {
      r <- dat$y$unsqueeze(2L) - par$mu - par$ls$exp() * u
      (r$pow(2) * (-0.5) - 0.5 * log(2 * pi))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
    }
  )
  if (transform) {
    mod$transform <- list(
      to_natural = function(par) list(mu = par$mu, s = par$ls$exp()),
      to_unconstrained = function(fixed) {
        out <- list()
        if (!is.null(fixed$mu)) out$mu <- as.numeric(fixed$mu)
        if (!is.null(fixed$ls)) out$ls <- log(as.numeric(fixed$ls))
        out
      },
      names = c("mu", "s"), kinds = c("outer", "outer"))
  }
  nll <- function(x) {
    S <- diag(j) + exp(2 * x[2]) * matrix(1, j, j)
    R <- chol(S)
    z <- backsolve(R, t(y - x[1]), transpose = TRUE)
    0.5 * sum(z^2) + n * sum(log(diag(R))) + 0.5 * n * j * log(2 * pi)
  }
  list(mod = mod, nll = nll, y = y)
}

test_that("lumos_fit gives the closed-form marginal likelihood of a hand-written model (R engine)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  m <- ri_model()
  f <- lumos_fit(lumos_setup(m$mod, backend = "r"), se = TRUE, threads = 1L)
  expect_s3_class(f, "lumos_fit")
  ref <- stats::optim(c(0, 0), m$nll, method = "BFGS", hessian = TRUE)
  x <- lumos_pack(f$par)
  expect_equal(f$value, ref$value, tolerance = 1e-8)
  expect_equal(x, ref$par, tolerance = 1e-3)
  expect_equal(unname(f$se), sqrt(diag(solve(ref$hessian))), tolerance = 1e-2)
  # transform：報表在自然尺度，名稱由 transform$names 給
  rp <- lumos_report(f)
  expect_identical(rp$par, c("mu", "s"))
  expect_equal(rp$est, c(x[1], exp(x[2])), tolerance = 1e-10)
  expect_equal(unname(coef(f)), c(x[1], exp(x[2])), tolerance = 1e-10)
  # 沒有 transform 的模式：報表就是未受限尺度
  f0 <- lumos_fit(lumos_setup(ri_model(transform = FALSE)$mod, backend = "r"), se = TRUE, threads = 1L)
  expect_identical(lumos_report(f0)$par, c("mu", "ls"))
  expect_equal(lumos_report(f0)$est, x, tolerance = 1e-6)
})

test_that("the C++ engine agrees with the R engine, and draws, profile and weak run", {
  skip_if_no_torch()
  skip_if_not(lumos_ad_available(), "lumos built without the function transforms or against another torch")
  torch::torch_set_num_threads(1L)
  m <- ri_model()
  fr <- lumos_fit(lumos_setup(m$mod, backend = "r"), se = TRUE, threads = 1L)
  fc <- lumos_fit(lumos_setup(m$mod, backend = "cpp"), se = TRUE, threads = 1L)
  expect_equal(fc$value, fr$value, tolerance = 1e-9)
  expect_equal(lumos_pack(fc$par), lumos_pack(fr$par), tolerance = 1e-5)
  expect_equal(unname(fc$se), unname(fr$se), tolerance = 1e-4)
  w <- lumos_weak(fc)
  expect_s3_class(w, "lumos_weak")
  # profile 的格點在自然尺度（s），經 transform$to_unconstrained 換成 log
  s_hat <- exp(lumos_pack(fc$par)[2])
  pf <- lumos_profile(fc, "ls", grid = s_hat * c(0.8, 1, 1.25), natural = TRUE, threads = 1L)
  expect_s3_class(pf, "lumos_profile")
  expect_warning(
    dr <- lumos_draws(fc, sampler = "mala", n_chains = 8L, n_warmup = 60L, n_samples = 80L, seed = 1L, threads = 1L),
    "no prior")
  expect_s3_class(dr, "lumos_draws")
  expect_identical(dr$natural$summary$par, c("mu", "s"))
  expect_lt(abs(dr$summary$mean[1] - lumos_pack(fc$par)[1]), 4 * fc$se[1])
  expect_error(lumos_draws(fc, sampler = "ghmc"), "removed in lumos 0.7.2")
})

test_that("C++ unit_post and unit_sir give the R path's unit posteriors and draws", {
  skip_if_no_torch()
  skip_if_not(lumos_ad_available(), "lumos built without the function transforms or against another torch")
  torch::torch_set_num_threads(1L)
  old <- options(lumos.unit_cpp = TRUE)
  on.exit(options(old), add = TRUE)
  m <- ri_model(n = 90L)
  run <- function(cpp) {
    options(lumos.unit_cpp = cpp)
    f <- lumos_fit(lumos_setup(m$mod, backend = "cpp"), se = TRUE, units = TRUE, threads = 2L)
    d <- suppressWarnings(lumos_draws(f, sampler = "mala", n_chains = 4L, n_warmup = 10L, n_samples = 12L, seed = 2L,
      threads = 2L, units = TRUE, unit_draws = 20L))
    list(f = f, d = d)
  }
  r <- run(FALSE)
  c <- run(TRUE)
  expect_equal(as.matrix(c$f$units$mean), as.matrix(r$f$units$mean), tolerance = 1e-10)
  expect_equal(as.matrix(c$f$units$sd), as.matrix(r$f$units$sd), tolerance = 1e-10)
  expect_equal(as.matrix(c$f$units$sd_plugin), as.matrix(r$f$units$sd_plugin), tolerance = 1e-10)
  expect_identical(c$d$draws, r$d$draws)
  expect_equal(c$d$units$draws, r$d$units$draws, tolerance = 1e-10)
  # 隨機截距常態模式的單位後驗有封閉解：u_i | y ~ N(s Σ_j (y_ij - mu) / (1 + J s^2), 1 / (1 + J s^2))
  x <- lumos_pack(c$f$par)
  s <- exp(x[2])
  j <- ncol(m$y)
  expect_equal(as.numeric(c$f$units$mean), s * rowSums(m$y - x[1]) / (1 + j * s^2), tolerance = 1e-6)
  expect_equal(as.numeric(c$f$units$sd_plugin), rep(1 / sqrt(1 + j * s^2), nrow(m$y)), tolerance = 1e-6)
})

test_that("IWVI with refine = \"one_step\" gives the same units = TRUE in C++ and in R", {
  skip_if_no_torch()
  skip_if_not(lumos_ad_available(), "lumos built without the function transforms or against another torch")
  torch::torch_set_num_threads(1L)
  old <- options(lumos.unit_cpp = TRUE)
  on.exit(options(old), add = TRUE)
  m <- ri_model(n = 90L)
  run <- function(cpp) {
    options(lumos.unit_cpp = cpp)
    suppressWarnings(lumos_fit(lumos_setup(m$mod, embedding = "learned", objective = "iwae", K = 8L, iwvi = list(steps = 150L, batch = 90L),
      backend = "cpp"), se = TRUE, units = TRUE, threads = 2L))
  }
  r <- run(FALSE)
  c <- run(TRUE)
  expect_identical(lumos_pack(c$par), lumos_pack(r$par))
  expect_false(is.null(c$units$sd))
  expect_equal(as.matrix(c$units$mean), as.matrix(r$units$mean), tolerance = 1e-10)
  expect_equal(as.matrix(c$units$sd), as.matrix(r$units$sd), tolerance = 1e-10)
})

test_that("lumos_fit(optimizer = \"nlminb\") reaches the same optimum as L-BFGS-B and keeps counts", {
  skip_if_no_torch()
  m <- ri_model()
  for (be in c("r", if (lumos_ad_available()) "cpp")) {  # "cpp" stops without the C++ engine
    sp <- lumos_setup(m$mod, backend = be)
    a <- lumos_fit(sp, threads = 1L)
    b <- lumos_fit(sp, threads = 1L, optimizer = "nlminb")
    expect_equal(b$value, a$value, tolerance = 1e-7)
    expect_equal(b$value, optim(c(0, 0), m$nll, method = "BFGS")$value, tolerance = 1e-6)
    expect_length(a$counts, 2L)
    expect_length(b$counts, 2L)
  }
  expect_error(lumos_fit(lumos_setup(m$mod, backend = "r"), optimizer = "bfgs"), "should be one of")
})
