# Regression tests for the second batch of fixes from the 2026-12-22 review (lumos 0.8.6)

tt <- function(v, g = FALSE) torch::torch_tensor(v, dtype = torch::torch_float64())$requires_grad_(g)

test_that("betainc and gammainc: no NaN or Inf gradient in x at or beyond the edges; finite edge values kept", {
  skip_if_not(lumos::lumos_ad_available(), "needs the C++ engine of lumos, which is not loaded")
  gx <- function(f) {
    x <- tt(f$x, TRUE)
    y <- f$fn(x)
    as.numeric(torch::autograd_grad(y$sum(), list(x))[[1]])
  }
  bi <- function(a, b) function(x) lumos::t_betainc(tt(a), tt(b), x)
  expect_equal(gx(list(x = 0, fn = bi(0.5, 2))), 0)
  expect_equal(gx(list(x = 0, fn = bi(1, 2))), 2)          # a = 1 at 0: the finite derivative b is kept
  expect_equal(gx(list(x = c(-0.1, 1.1), fn = bi(2, 2))), c(0, 0))
  # chain rule through x(t) = 5 / (5 + t^2) at t = 0 (x = 1, dx/dt = 0, b < 1): 0, not Inf * 0
  t <- tt(0, TRUE)
  y <- lumos::t_betainc(tt(2.5), tt(0.5), 5 / (5 + t$pow(2)))
  expect_equal(as.numeric(torch::autograd_grad(y, list(t))[[1]]), 0)
  gi <- function(a) function(x) lumos::t_gammainc(tt(a), x)
  expect_equal(gx(list(x = c(0, Inf), fn = gi(0.5))), c(0, 0))
  expect_equal(gx(list(x = 0, fn = gi(1))), 1)             # exponential CDF at 0
})

test_that("betainc: d/da and d/db from the joint pass match finite differences", {
  skip_if_not(lumos::lumos_ad_available(), "needs the C++ engine of lumos, which is not loaded")
  a <- tt(2.3, TRUE); b <- tt(1.7, TRUE); x <- tt(0.35)
  g <- torch::autograd_grad(lumos::t_betainc(a, b, x), list(a, b))
  h <- 1e-6
  fa <- (pbeta(0.35, 2.3 + h, 1.7) - pbeta(0.35, 2.3 - h, 1.7)) / (2 * h)
  fb <- (pbeta(0.35, 2.3, 1.7 + h) - pbeta(0.35, 2.3, 1.7 - h)) / (2 * h)
  expect_equal(as.numeric(g[[1]]), fa, tolerance = 1e-6)
  expect_equal(as.numeric(g[[2]]), fb, tolerance = 1e-6)
})

test_that("dzipois at zi = 0 and 1, stukel far out, cloglog at p = 1: finite gradients", {
  L <- lumos:::lumos_lpdf()
  K <- lumos:::lumos_links()
  for (zv in c(0, 1)) for (xv in c(0, 3)) {
    zi <- tt(zv, TRUE); lam <- tt(2, TRUE)
    g <- torch::autograd_grad(L$dzipois(tt(xv), lam, zi), list(zi, lam))
    expect_false(any(is.nan(c(as.numeric(g[[1]]), as.numeric(g[[2]])))))
  }
  x <- tt(-800); a1 <- tt(-1, TRUE); a2 <- tt(0.5, TRUE)
  g <- torch::autograd_grad(K$stukel(x, a1, a2), list(a1, a2))
  expect_equal(as.numeric(g[[1]]), 0)
  expect_true(is.finite(as.numeric(g[[2]])))
  p <- tt(1, TRUE)
  expect_true(is.finite(as.numeric(torch::autograd_grad(K$cloglog(p), list(p))[[1]])))
})

test_that("td_norm_cens can be recorded with x and status as tape inputs", {
  skip_if_not(lumos::lumos_ad_available(), "needs the C++ engine of lumos, which is not loaded")
  x <- tt(c(0.3, 1.2, -0.4)); st <- torch::torch_tensor(c(0L, 1L, -1L), dtype = torch::torch_long()); mu <- tt(0.1)
  f <- function(mu, x, st) lumos::td_norm_cens(x, mu, 1, status = st)
  tp <- lumos::lumos_tape(f, list(mu, x, st))
  expect_s3_class(tp, "lumos_tape")
})

test_that("ChEES gradient ignores a diverged or rejected chain", {
  torch::torch_manual_seed(1)
  C <- 8L
  w <- torch::torch_randn(C, 2L, dtype = torch::torch_float64())
  wp <- w + 0.5 * torch::torch_randn(C, 2L, dtype = torch::torch_float64())
  rp <- torch::torch_randn(C, 2L, dtype = torch::torch_float64())
  al <- torch::torch_full(C, 0.8, dtype = torch::torch_float64())
  al[1] <- 0
  g_of <- function(wp, rp) {
    r <- lumos:::mcmc_chees_grad(w, wp, rp, al, 1.5)
    as.numeric(r$terms$sum()$item()) / r$w_sum
  }
  ref <- g_of(wp, rp)
  for (v in c(Inf, NaN, 1e3, 1e10, 1e200)) {
    wp2 <- wp$clone(); rp2 <- rp$clone()
    wp2[1, 1] <- v; rp2[1, 1] <- v
    expect_equal(g_of(wp2, rp2), ref, tolerance = 1e-12)
  }
})

test_that("small R-level fixes: d0 engine n_unit, nodes scale, sandwich with one unit, iwae without K", {
  dat <- list(y = tt(c(0.2, 1.1, -0.3)))
  lj <- function(par, u, dat) (dat$y - par$mu)$pow(2)$mul(-0.5)$unsqueeze(2L)
  expect_no_error(lumos:::um_engine_d0(lj, dat))
  expect_error(lumos_nodes(1L, "mml", points = 5L, scale = 1.3), "per-unit Halton")
  fake <- list(n_unit = 1L, unit_values = function(par) sum((lumos_pack(par) - 1)^2))
  par <- list(a = tt(0.3), b = tt(-0.2))
  r <- lumos:::um_sandwich(fake, par, diag(2) * 4)
  expect_equal(dim(r$vcov), c(2L, 2L))
  # bounds: a one-sided difference at the bound
  r2 <- lumos:::um_sandwich(fake, par, diag(2) * 4, lower = c(0.3, -Inf))
  expect_true(all(is.finite(r2$se)))
  set.seed(3); n <- 40L
  y <- 0.4 + 0.8 * rnorm(n) + matrix(rnorm(n * 4L), n, 4L)
  mod <- list(d = 1L, points = 9L, par = list(mu = tt(0), ls = tt(0)), data = list(y = tt(y)),
    lj = function(par, u, dat) {
      r <- dat$y$unsqueeze(2L) - par$mu - par$ls$exp() * u
      (r$pow(2) * (-0.5) - 0.5 * log(2 * pi))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
    })
  expect_error(lumos_fit(lumos_setup(mod, embedding = "learned", objective = "iwae", backend = "r"), threads = 1L), "need K > 1")
})

test_that("lumos_optimize dispatches on the embedding; R psi engines work; a reloaded handle errors", {
  skip_if_not(lumos::lumos_ad_available(), "needs the C++ engine of lumos, which is not loaded")
  set.seed(3); n <- 60L
  y <- 0.4 + 0.8 * rnorm(n) + matrix(rnorm(n * 5L), n, 5L)
  par <- list(mu = tt(0), ls = tt(0)); data <- list(y = tt(y))
  lj <- function(par, u, dat) {
    r <- dat$y$unsqueeze(2L) - par$mu - par$ls$exp() * u
    (r$pow(2) * (-0.5) - 0.5 * log(2 * pi))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
  }
  emb <- list(m = torch::torch_zeros(n, 1L, dtype = torch::torch_float64()), s = torch::torch_zeros(n, 1L, 1L, dtype = torch::torch_float64()))
  ec <- lumos_um_engine(lj, data, 1L, lumos_nodes(1L, "elbo", points = 9L), par, embed = "learned", threads = 1L)
  er <- lumos:::um_engine(lj, data, n, 1L, lumos_nodes(1L, "elbo", points = 9L), embed = "learned")
  o1 <- lumos_optimize(ec, par, emb = emb)
  o2 <- lumos_optimize(er, par, emb = emb, maxit = 200L)
  expect_equal(o1$value, o2$value, tolerance = 1e-6)
  ep <- lumos:::um_psi(lumos:::um_engine(lj, data, n, 1L, lumos_nodes(1L, "mml", points = 9L)), "mu")
  o3 <- lumos_optimize(ep, par)
  expect_true(is.finite(o3$value))
  es <- lumos_um_engine(lj, data, 1L, lumos_nodes(1L, "mml", points = 9L), par, threads = 1L)
  f <- tempfile(fileext = ".rds")
  saveRDS(es, f)
  es2 <- readRDS(f)
  expect_error(es2$eval(par), "lumos_save")
})
