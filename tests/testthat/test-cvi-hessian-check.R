# The average Hessian that gives the precision of the shared layer is computed with few nodes held fixed where that is
# accurate. It has to be accurate at the estimates, not only where the fit starts.

# binary answers of persons rated by k of R raters, with a wide latent distribution: accurate at the starting values
# (SD 1), not at the estimates (SD about 4). `fast` adds a very precise continuous outcome with its own shared variable.
steep_model <- function(points = 31L, fast = FALSE, n = 120L, R = 8L, k = 4L) {
  set.seed(31)
  r <- t(replicate(n, sample(R, k)))
  y <- matrix(as.numeric(rnorm(n, 0, 4) + rnorm(R, 0, 1.5)[r] + rlogis(n * k) > 0), n)
  data <- list(y = lumos_tensor(y), r = lumos_tensor(r + 0))
  par <- list(b0 = lumos_tensor(0), lt = lumos_tensor(0), lu = lumos_tensor(0), u = lumos_tensor(rep(0, R)))
  if (fast) {
    data$z <- lumos_tensor(matrix(rnorm(R, 0, 0.5)[r] + rnorm(n * k, 0, 0.02), n))
    par <- c(par, list(v = lumos_tensor(rep(0, R))))
  }
  at <- function(x, dat) {
    ix <- if (is.null(dat$draw__)) dat$r else dat$r + dat$draw__ * R
    lumos_index_select(x, 1L, ix$reshape(-1L))$reshape(c(-1L, 1L, k))
  }
  prior <- function(par, S = 1) {
    ll <- (0.5 * (par$u / par$lu$exp())$pow(2) + par$lu)$sum() +
      S * (0.5 * (par$b0 / 5)$pow(2) + 0.5 * (par$lt$exp() / 5)$pow(2) + 0.5 * (par$lu$exp() / 2)$pow(2))
    if (fast) ll <- ll + (2 * par$v$pow(2))$sum()
    ll
  }
  list(
    d = 1L, points = points, data = data, par = par, psi = if (fast) c("u", "v") else "u",
    lj = function(par, u, dat) {
      eta <- par$b0 + u + at(par$u, dat)
      ll <- (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(3L)
      if (fast) ll <- ll - (0.5 * ((dat$z$unsqueeze(2L) - at(par$v, dat)) / 0.02)$pow(2))$sum(3L)
      ll - 0.5 * (u$squeeze(3L) / par$lt$exp())$pow(2) - par$lt
    },
    prior = prior,
    prior_stacked = function(S) \(par) prior(par, S)
  )
}
est <- function(f) as.numeric(lumos_pack(f$par[c("b0", "lt", "lu")]))
cvi_fit <- function(m, start = "laplace", se = TRUE) lumos_cvi(m, S = 16L, warm_start = start, se = se, threads = 1L, seed = 1L)

test_that("a fit from far away does not keep a Hessian that was accurate at the start only", {
  skip_if_no_torch()
  skip_if_not(lumos_ad_available())
  skip_if_not_installed("Matrix")
  m <- steep_model()
  near <- cvi_fit(m)
  cold <- cvi_fit(m, "cold")
  expect_equal(near$convergence, 0L)
  expect_equal(cold$convergence, 0L)
  expect_true(cold$records$cvi$stacked)
  se <- sqrt(diag(near$vcov))[1:3]
  expect_lt(max(abs(est(cold) - est(near)) / se), 0.01)
  expect_lt(abs(cold$value - near$value), 1e-3)
  expect_equal(sqrt(diag(cold$vcov))[1:3], se, tolerance = 2e-3)
  h <- cold$records$cvi$hessian
  lim <- lumos:::cvi_gap_limit(8L)
  expect_lt(h$gap[1L], lim)
  expect_gt(max(h$gap), lim)
  expect_false(h$cheap)
})

test_that("going over to the exact Hessian on the way does not use up a round", {
  skip_if_no_torch()
  skip_if_not(lumos_ad_available())
  skip_if_not_installed("Matrix")
  # needs 10 rounds; the switch used to count as one more
  f <- lumos_cvi(steep_model(), S = 16L, warm_start = "cold", se = FALSE, threads = 1L, seed = 1L, max_rounds = 10L)
  expect_false(f$records$cvi$hessian$cheap)
  expect_equal(f$convergence, 0L)
})

test_that("the end is checked after a fit that did not converge and with every outer parameter fixed", {
  skip_if_no_torch()
  skip_if_not(lumos_ad_available())
  skip_if_not_installed("Matrix")
  m <- steep_model()
  h <- suppressWarnings(lumos_cvi(m, S = 16L, warm_start = "cold", se = FALSE, threads = 1L, max_rounds = 1L))$records$cvi$hessian
  expect_gte(length(h$gap), 2L)
  # every outer parameter held, as in lumos_layer_score()
  m$par$lt <- lumos_tensor(log(4))
  eng <- lumos_um_engine(m$lj, m$data, 1L, lumos_nodes(1L, points = 7L), m$par, psi = "u", prior = m$prior, threads = 1L)
  r <- lumos:::um_cvi_solve(eng, m$par, c("b0", "lt", "lu"), "u", S = 16L, warm_start = "cold", se = FALSE, free = rep(FALSE, 3L))
  expect_equal(r$convergence, 0L)
  expect_length(r$cvi$hessian$gap, 1L)
})

test_that("a precise shared variable does not hide the error in another one", {
  skip_if_no_torch()
  skip_if_not(lumos_ad_available())
  skip_if_not_installed("Matrix")
  f <- cvi_fit(steep_model(fast = TRUE), se = FALSE)
  expect_true(f$records$cvi$stacked)
  expect_lt(max(abs(est(f) - est(cvi_fit(steep_model(), se = FALSE)))), 2e-3)
  expect_false(f$records$cvi$hessian$cheap)
  # the largest element is thousands of times the others
  ref <- diag(c(1, 1e5))
  h <- ref
  h[1, 1] <- 1.05
  expect_equal(lumos:::cvi_hess_gap(as.vector(h), as.vector(ref), c(1, 2, 1, 2), c(1, 1, 2, 2)), 0.05)
  expect_equal(lumos:::cvi_hess_gap(c(1, NaN), c(1, 1), 1:2, 1:2), Inf)
})

test_that("the separate evaluation is checked at the end too, and accurate cases keep the cheap Hessian", {
  skip_if_no_torch()
  skip_if_not(lumos_ad_available())
  skip_if_not_installed("Matrix")
  # 7 points: holding them fixed is a good approximation at the start only
  m <- steep_model(points = 7L)
  one <- cvi_fit(m, se = FALSE)
  m$prior_stacked <- NULL
  sep <- cvi_fit(m, "cold", se = FALSE)
  expect_false(sep$records$cvi$stacked)
  expect_lt(max(abs(est(sep) - est(one))), 2e-3)
  expect_false(sep$records$cvi$hessian$cheap)
  # a narrower latent distribution
  m <- steep_model()
  set.seed(5)
  r <- as.matrix(m$data$r)
  m$data$y <- lumos_tensor(matrix((rnorm(120) + rnorm(8, 0, 0.8)[r] + rlogis(480) > 0) + 0, 120L))
  f <- cvi_fit(m, se = FALSE)
  expect_true(f$records$cvi$stacked)
  expect_true(f$records$cvi$hessian$cheap)
  expect_gte(length(f$records$cvi$hessian$gap), 2L)
})

test_that("records$cvi says in one sentence why the draws were not stacked", {
  skip_if_no_torch()
  skip_if_not(lumos_ad_available())
  skip_if_not_installed("Matrix")
  long <- "shape '[1, 1]' is invalid for input of size 16\nException raised from view at somewhere\nframe #0: ..."
  # the stacked model is built, but its first evaluation fails
  m <- steep_model()
  eng <- lumos_um_engine(m$lj, m$data, 1L, lumos_nodes(1L, points = 9L), m$par, psi = "u", prior = m$prior, threads = 1L)
  solve_with <- function(um_fn) {
    lumos:::um_cvi_solve(eng, m$par, c("b0", "lt", "lu"), "u", S = 16L, warm_start = "cold", se = FALSE, max_rounds = 0L,
      stack = if (!is.null(um_fn)) \(S, points = NULL) list(um_fn = um_fn))
  }
  ref <- solve_with(NULL)
  r <- solve_with(\(...) stop(long))
  expect_false(r$cvi$stacked)
  expect_match(r$cvi$stacked_why, "one draw at a time")
  expect_no_match(r$cvi$stacked_why, "shape|frame|\n")
  expect_equal(r$value, ref$value)
  r <- solve_with(\(...) list(lumos_tensor(NaN), lumos_tensor(rep(0, 3)), lumos_tensor(rep(0, 8 * 16))))
  expect_false(r$cvi$stacked)
  expect_match(r$cvi$stacked_why, "not finite")
  expect_equal(lumos:::cvi_stack_why("jaba.torch: `z` enters a derived quantity"), "jaba.torch: `z` enters a derived quantity")
})
