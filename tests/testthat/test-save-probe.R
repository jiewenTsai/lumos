# lumos_save() / lumos_load(), and the checks of the sparse Hessians by random products (lumos 0.8.7)
f64 <- function(x) torch::torch_tensor(x, dtype = torch::torch_float64())$clone()

test_that("lumos_save() / lumos_load(): tensors, dtypes, devices, shared tensors and closures come back", {
  skip_if_no_torch()
  a <- f64(matrix(1:6, 2))
  w <- f64(3)$requires_grad_(TRUE)
  k <- torch::torch_tensor(1:3, dtype = torch::torch_long())
  x <- list(a = a, again = a, col = a[, 2], w = w, k = k, dt = torch::torch_float64(), dev = torch::torch_device("cpu"),
    par = torch::nn_parameter(f64(2)), f = local({ b <- a; function(z) z + b }), plain = "text")
  file <- tempfile()
  lumos_save(x, file)
  y <- lumos_load(file)
  expect_equal(as.matrix(y$a), as.matrix(a))
  y$a$add_(1)                                           # one tensor in the object is still one tensor
  expect_equal(as.matrix(y$again), as.matrix(a) + 1)
  expect_equal(as.numeric(y$col), as.numeric(a[, 2]))
  expect_true(y$w$requires_grad)
  expect_identical(y$k$dtype$.type(), "Long")
  expect_identical(as.numeric(torch::torch_zeros(1, dtype = y$dt, device = y$dev)), 0)
  expect_s3_class(y$par, "nn_parameter")
  expect_equal(as.matrix(y$f(f64(0))), as.matrix(a) + 1)
  expect_identical(y$plain, "text")
  expect_error(lumos_load({ saveRDS(1, file); file }), "not written by lumos_save")
})

test_that("a tape and a unit marginal are recorded again after lumos_load(); after readRDS() the error says what to do", {
  skip_if_no_torch()
  testthat::skip_if_not(lumos_ad_available(), "lumos built without the function transforms")
  file <- tempfile()
  tp <- lumos_tape(function(x) (x$exp() * f64(c(1, 2)))$sum(), list(f64(c(0.1, 0.2))$requires_grad_(TRUE)))
  set.seed(1)
  y <- f64(matrix(rbinom(80, 1, 0.5), 20))
  gh <- elgm_gh(9)
  lj <- function(p, psi, u, y) {
    v <- u$squeeze(3)$t()
    eta <- v$unsqueeze(3) + p
    (y$unsqueeze(2) * eta - torch::nnf_softplus(eta))$sum(3) - 0.5 * v * v
  }
  um <- lumos:::lumos_unit_marginal_data(lj, list(y), f64(matrix(sqrt(2) * gh$x, 1)), f64(log(gh$w) + gh$x^2), f64(rep(0, 4)))
  um2 <- lumos:::lumos_unit_marginal_clone(um)
  p <- f64(c(-1, 0, 0.5, 1))
  val <- \(fn) lapply(fn("fgp", p), \(t) as.numeric(t$cpu()))
  lumos_save(list(tp = tp, um = um, um2 = um2), file)
  z <- lumos_load(file)
  expect_false(lumos:::ptr_live(environment(z$tp)$tp))   # the pointer itself is gone; the first call makes a new one
  expect_equal(as.numeric(z$tp(p[1:2])), as.numeric(tp(p[1:2])))
  expect_equal(val(z$um2), val(um), tolerance = 1e-12)
  expect_equal(val(z$um), val(um), tolerance = 1e-12)
  b <- lumos:::lumos_unit_marginal_batch(list(z$um, z$um2), "f", list(p, p))
  expect_equal(as.numeric(b[[1]][[1]]), as.numeric(b[[2]][[1]]))
  saveRDS(list(tp = tp, um = um), file)
  z <- readRDS(file)
  expect_error(z$tp(p[1:2]), "lumos_save")
  expect_error(z$um("f", p), "lumos_save")
})

test_that("the coloured psi Hessian: a wrong pattern fails the check by random products, and the answer stays right", {
  skip_if_no_torch()
  testthat::skip_if_not(lumos_ad_available(), "lumos built without the function transforms")
  G <- 20L
  # H: diagonal, plus one pair (3, 4) with a small element
  prior <- function(p) (p$u$exp() * p$ls$exp())$sum() + p$u$pow(2)$sum() + 1e-3 * p$u[3] * p$u[4] * p$ls$exp()$sum()
  par <- list(ls = f64(0.2), u = f64(seq(-0.5, 0.5, length.out = G)))
  eng <- lumos:::um_engine_d0(prior = prior)
  e <- environment(eng$laplace_grad)
  tp <- e$get_tape(par, "ls", "u")
  H <- as.matrix(e$hess_dense_chunked(tp, par$ls, par$u))
  good <- e$colour_make(H != 0, par$u$device)
  bad <- e$colour_make(diag(G) != 0, par$u$device)     # misses the pair
  expect_true(e$colour_ok(good, tp, par$ls, par$u))
  expect_false(e$colour_ok(bad, tp, par$ls, par$u))
  expect_equal(as.matrix(eng$fgh_psi(par, "u")$H), H, tolerance = 1e-12)
  W <- f64(solve(H))
  expect_equal(eng$laplace_grad(par, "u", W), e$laplace_grad_dense(tp, par$ls, par$u, W), tolerance = 1e-10)
  # an element that is 0 at the moved point only: the pattern of the current point is added
  th_u <- 0.3 * sin(12.9898 * seq_len(G) + 78.233)
  kink <- function(p) p$u$pow(2)$sum() + torch::nnf_relu(p$u[1] * p$u[2] - 0.9)
  par2 <- list(ls = f64(0), u = f64(c(1, 1, rep(0, G - 2))))
  eng2 <- lumos:::um_engine_d0(prior = function(p) kink(p) + p$ls$pow(2)$sum())
  expect_lt((1 + th_u[1]) * (1 + th_u[2]), 0.9)
  expect_equal(as.matrix(eng2$fgh_psi(par2, "u")$H)[1, 2], 1)
  expect_false(is.null(environment(eng2$laplace_grad)$colour_plan(environment(eng2$laplace_grad)$get_tape(par2, "ls", "u"),
    par2$ls, par2$u, "ls,|,u")))
})
