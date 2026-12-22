# R torch: a number on the LEFT of a 0-dim double tensor gives a float32 result
test_that("a prior written number-first is reported, and the objective stays double", {
  skip_if_not(lumos_ad_available())
  tt <- function(x) torch::torch_tensor(x, dtype = torch::torch_float64())$clone()
  set.seed(3)
  x <- rnorm(40)
  mod <- function(prior) list(d = 0L, par = list(m = tt(c(0.3, 0.2))), data = list(y = tt(matrix(x, 40))), prior = prior,
    lj = function(par, u, dat) (dat$y$view(c(-1, 1)) - par$m[1])$pow(2) * (-0.5))
  left <- function(p) 0.1 * p$m$pow(2)$sum()
  environment(left) <- globalenv()   # a user's function: the tests see the operators of the package (R/aaa_tensor.R), a user does not
  right <- function(p) p$m$pow(2)$sum() * 0.1
  expect_identical(left(list(m = tt(c(0.3, 0.2))))$dtype$.type(), "Float")   # the trap itself; if this fails, torch has changed
  expect_warning(fl <- lumos_fit(lumos_setup(mod(left)), se = FALSE), "tensor first")
  expect_no_warning(fr <- lumos_fit(lumos_setup(mod(right)), se = FALSE))
  expect_equal(as.numeric(fl$value), as.numeric(fr$value), tolerance = 1e-7)
})
