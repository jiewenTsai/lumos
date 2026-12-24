# The row-by-row Hessian finds the unit and node of every element from ratios of derivatives. With all starting values
# at 0 and y equal to half the number of trials, those derivatives are 0 up to rounding, and the ratio of two rounding
# errors can be any whole number. That stopped with "index out of range in self" or fell back to the slow Hessian.
f64 <- function(x) torch::torch_tensor(x, dtype = torch::torch_float64())$clone()

test_that("the row-by-row Hessian is right when derivatives vanish at an all-zero start", {
  skip_if_no_torch()
  skip_if_not(lumos_ad_available())
  gh <- lumos_ghq_1d(5L)
  z <- f64(gh$nodes)$view(c(1L, 1L, 5L))
  lw <- f64(gh$log_weights)$view(c(1L, 5L))
  prior <- function(p, psi) (0.5 * psi$pow(2))$sum()
  # the same model with the units first and with the nodes first inside the density
  layouts <- list(
    function(p, psi, u, r, y) {
      th <- u$squeeze(3L)$t()
      v <- lumos_index_select(psi, 1L, r$reshape(-1L))$reshape(c(-1L, 2L))
      eta <- v$unsqueeze(2L) + p[1L] + th$unsqueeze(3L)
      (y$unsqueeze(2L) * eta - 2 * torch::nnf_softplus(eta))$sum(3L) - 0.5 * th$pow(2)
    },
    function(p, psi, u, r, y) {
      th <- u$squeeze(3L)
      v <- lumos_index_select(psi, 1L, r$reshape(-1L))$reshape(c(-1L, 2L))
      eta <- v$unsqueeze(1L) + p[1L] + th$unsqueeze(3L)
      ((y$unsqueeze(1L) * eta - 2 * torch::nnf_softplus(eta))$sum(3L) - 0.5 * th$pow(2))$t()
    }
  )
  for (lj in layouts) {
    for (seed in 1:4) {
      set.seed(seed)
      q <- 200L
      n <- 5L * q
      r <- t(replicate(n, sample.int(q, 2L)))
      y <- matrix(rbinom(2L * n, 2L, 0.5), n)
      dat <- list(r = torch::torch_tensor(r, dtype = torch::torch_long())$clone(), y = f64(y))
      make <- function(p0, psi0) {
        lumos_unit_marginal_data(lj, dat, z, lw, p0, psi0, extra = prior, chunk = n, threads = 1L, rows = "fixed")
      }
      zero <- make(f64(0), f64(rep(0, q)))
      expect_no_error(zero("fgh", f64(0), f64(rep(0, q))))
      # the cells found at 0 serve every other point: the same as an engine that starts there
      p1 <- f64(0.4)
      psi1 <- f64(rnorm(q, 0, 0.5))
      expect_equal(as.matrix(zero("fgh", p1, psi1)[[3L]]), as.matrix(make(p1, psi1)("fgh", p1, psi1)[[3L]]), tolerance = 1e-10)
    }
  }
})

test_that("CVI runs from an all-zero start on binomial data", {
  skip_if_no_torch()
  skip_if_not(lumos_ad_available())
  skip_if_not_installed("Matrix")
  set.seed(1)
  q <- 200L
  n <- 1000L
  r <- t(replicate(n, sample.int(q, 2L)))
  y <- matrix(rbinom(2L * n, 2L, plogis(0.2 + rnorm(n)[row(r)] + 0.7 * rnorm(q)[r])), n)
  mod <- list(
    d = 1L, points = 5L, psi = "u_r",
    data = list(y = lumos_tensor(y), r = torch::torch_tensor(r, dtype = torch::torch_long())$clone()),
    par = list(b0 = lumos_tensor(0), lsd_r = lumos_tensor(0), u_r = lumos_tensor(rep(0, q))),
    lj = function(par, u, dat) {
      th <- u$squeeze(3L)
      ur <- lumos_index_select(par$u_r, 1L, dat$r$reshape(-1L))$reshape(c(-1L, 2L))
      eta <- par$b0 + th$unsqueeze(3L) + ur$unsqueeze(2L)
      (dat$y$unsqueeze(2L) * eta - 2 * torch::nnf_softplus(eta))$sum(3L) - 0.5 * th$pow(2)
    },
    prior = function(par) {
      (0.5 * (par$u_r / par$lsd_r$exp())$pow(2) + par$lsd_r)$sum() + (0.5 * (par$b0 / 5)$pow(2))$sum() +
        (0.5 * par$lsd_r$pow(2))$sum()
    },
    psi_nz_pattern = list(q = q, i = r[, 1L], j = r[, 2L])
  )
  fit <- suppressWarnings(lumos_cvi(mod, S = 4L, warm_start = "cold", se = FALSE, threads = 2L, max_rounds = 2L))
  expect_true(is.finite(fit$value))
})
