# lumos_unit_marginal(): the caller gives the log joint density of each unit; the rest runs in C++
# the unit marginal records with lumos_tape(): skipped in the stub build (LUMOS_NO_AD=1)
skip_if_no_um <- function() {
  skip_if_no_torch()
  testthat::skip_if_not(lumos_ad_available(), "lumos built without the function transforms or against another torch")
}

f64 <- function(x, ...) torch::torch_tensor(x, dtype = torch::torch_float64(), ...)$clone()
num <- function(x) as.numeric(x$cpu())

# y[i] ~ N(psi + u[g], 1), u ~ N(0, exp(p)): the marginal is normal, so one node at the mode is exact
normal_problem <- function(G = 6L, n = 4L, size = 2L) {
  set.seed(1)
  y <- matrix(rnorm(G * n, 0.5), G, n)
  units <- split(seq_len(G), (seq_len(G) - 1L) %/% size)
  chunks <- lapply(units, function(i) {
    yt <- f64(y[i, , drop = FALSE])
    z <- torch::torch_zeros(length(i), 1, 1, dtype = torch::torch_float64())
    list(
      one = function(p, psi, u) {
        v <- u$squeeze(3)$t()
        r <- yt - psi - v
        -0.5 * ((r * r)$sum(dim = 2, keepdim = TRUE) + v * v * (-2 * p)$exp()) - p - 0.5 * (n + 1) * log(2 * pi)
      },
      nodes = z, logw = z$squeeze(3) + 0.5 * log(2 * pi))
  })
  # -log density of y in closed form
  exact <- function(p, psi) {
    S <- diag(n) + exp(2 * p)
    sum(apply(y, 1, \(v) 0.5 * (n * log(2 * pi) + log(det(S)) + sum((v - psi) * solve(S, v - psi)))))
  }
  list(chunks = unname(chunks), exact = exact, info = \(p) G * sum(solve(diag(n) + exp(2 * p))))
}
fd <- function(f, x, h = 1e-4) (f(x - 2 * h) - 8 * f(x - h) + 8 * f(x + h) - f(x + 2 * h)) / (12 * h)

test_that("the Laplace approximation of a normal model is exact: value and every derivative", {
  skip_if_no_um()
  pr <- normal_problem()
  f <- lumos_unit_marginal(pr$chunks, f64(0), f64(0))
  p <- f64(0.3)
  psi <- f64(0.2)
  expect_equal(num(f("f", p, psi)[[1]]), pr$exact(0.3, 0.2), tolerance = 1e-12)
  r <- lapply(f("fgh", p, psi), num)
  expect_equal(r[[1]], pr$exact(0.3, 0.2), tolerance = 1e-12)
  expect_equal(r[[2]], fd(\(u) pr$exact(0.3, u), 0.2), tolerance = 1e-9)
  expect_equal(r[[3]], pr$info(0.3), tolerance = 1e-10)
  expect_equal(num(f("fg", p, psi)[[2]]), r[[2]], tolerance = 1e-12)
  dp <- fd(\(v) pr$exact(v, 0.2), 0.3)
  expect_equal(num(f("gp", p, psi)[[1]]), dp, tolerance = 1e-9)
  # f + M H / 2 with M fixed
  o <- lapply(f("outer", p, psi, f64(matrix(0.7))), num)
  expect_equal(o[[1]], dp + 0.35 * fd(pr$info, 0.3), tolerance = 1e-9)
  expect_equal(o[[2]], r[[2]], tolerance = 1e-9)
  cr <- fd(\(v) fd(\(u) pr$exact(v, u), 0.2), 0.3)
  expect_equal(num(f("cross", p, psi, f64(1.5))[[1]]), 1.5 * cr, tolerance = 1e-6)
})

test_that("chunks, threads and the batched form do not change the result", {
  skip_if_no_um()
  a <- lumos_unit_marginal(normal_problem(size = 6L)$chunks, f64(0), f64(0))
  ch <- normal_problem(size = 1L)$chunks
  b <- lumos_unit_marginal(ch, f64(0), f64(0))
  d <- lumos_unit_marginal(ch, f64(0), f64(0), threads = 3L)
  e <- lumos_unit_marginal(lapply(ch, \(x) c(x, list(all = x$one))), f64(0), f64(0), threads = 2L)
  for (m in c("f", "fgh", "gp")) {
    ra <- unlist(lapply(a(m, f64(0.3), f64(0.2)), num))
    rb <- unlist(lapply(b(m, f64(0.3), f64(0.2)), num))
    expect_equal(rb, ra, tolerance = 1e-12)
    expect_identical(unlist(lapply(d(m, f64(0.3), f64(0.2)), num)), rb)
    expect_equal(unlist(lapply(e(m, f64(0.3), f64(0.2)), num)), rb, tolerance = 1e-14)
  }
})

test_that("adaptive quadrature without psi matches stats::integrate() for a logistic model, with a prior in extra", {
  skip_if_no_um()
  y <- c(0, 2, 3, 5)
  gh <- elgm_gh(61)
  x <- sqrt(2) * gh$x
  z <- f64(x)$view(c(1, 1, 61))$expand(c(4, 1, 61))
  lw <- f64(log(gh$w) + gh$x^2 + 0.5 * log(2))$unsqueeze(1)
  yt <- f64(y)$unsqueeze(2)
  lj <- function(p, psi, u) {
    v <- u$squeeze(3)$t()
    eta <- p[1] + p[2]$exp() * v
    yt * eta - 5 * torch::nnf_softplus(eta) - 0.5 * v * v - 0.5 * log(2 * pi)
  }
  f <- lumos_unit_marginal(list(list(one = lj, all = lj, nodes = z, logw = lw)), f64(c(0, 0)),
    extra = \(p, psi) 0.5 * (p * p)$sum())
  exact <- function(p) {
    0.5 * sum(p^2) - sum(vapply(y, \(k) log(integrate(\(u) exp(k * (p[1] + exp(p[2]) * u) - 5 * log1p(exp(p[1] + exp(p[2]) * u))) *
      dnorm(u), -12, 12, rel.tol = 1e-12)$value), 1))
  }
  p <- c(0.2, -0.1)
  expect_equal(num(f("f", f64(p))[[1]]), exact(p), tolerance = 1e-9)
  g <- c(fd(\(v) exact(c(v, p[2])), p[1]), fd(\(v) exact(c(p[1], v)), p[2]))
  expect_equal(num(f("gp", f64(p))[[1]]), g, tolerance = 1e-7)
  # a mode far from the last one
  expect_equal(num(f("f", f64(c(3, 1)))[[1]]), exact(c(3, 1)), tolerance = 1e-8)
})

test_that("failures are errors, not wrong numbers", {
  skip_if_no_um()
  z <- torch::torch_zeros(2, 1, 1, dtype = torch::torch_float64())
  mk <- function(one) list(list(one = one, nodes = z, logw = z$squeeze(3)))
  reads <- function(p, psi, u) if (p$sum()$item() > 0) -(u$squeeze(3)$t() - p)^2 else -(u$squeeze(3)$t())^2
  expect_error(lumos_unit_marginal(mk(reads), f64(1)), "cannot replay")
  flat <- lumos_unit_marginal(mk(\(p, psi, u) u$squeeze(3)$t() * p), f64(1))
  expect_error(flat("f", f64(1)), "lumos")
  ok <- lumos_unit_marginal(mk(\(p, psi, u) -(u$squeeze(3)$t() - p)^2), f64(1))
  expect_error(ok("outer", f64(1)), "needs `M`")
})

test_that("latent classes: each class has its own mode and nodes, and the classes are summed", {
  skip_if_no_um()
  # y ~ sum_c w_c N(m_c, 1 + s_c^2) written with a latent u per unit; normal, so one node per class is exact
  y <- c(-3, -0.5, 1, 4)
  yt <- f64(y)$unsqueeze(2)
  z <- torch::torch_zeros(4, 1, 1, dtype = torch::torch_float64())
  # p[k] * number, not number * p[k]: R torch turns the latter into float32 for a tensor without dimensions
  cls <- function(sgn, lw) {
    function(p, psi, u) {
      v <- u$squeeze(3)$t()
      lw(p[1]) - 0.5 * (yt - p[2] * sgn - v)^2 - 0.5 * v * v * (p[3] * -2)$exp() - p[3] - log(2 * pi)
    }
  }
  one <- list(cls(1, \(a) -torch::nnf_softplus(-a)), cls(-1, \(a) -torch::nnf_softplus(a)))
  f <- lumos_unit_marginal(list(list(one = one, nodes = z, logw = z$squeeze(3) + 0.5 * log(2 * pi))), f64(c(0, 1, 0)))
  exact <- \(p) -sum(log(plogis(p[1]) * dnorm(y, p[2], sqrt(1 + exp(2 * p[3]))) + plogis(-p[1]) * dnorm(y, -p[2], sqrt(1 + exp(2 * p[3])))))
  p <- c(0.4, 1.5, -0.2)
  expect_equal(num(f("f", f64(p))[[1]]), exact(p), tolerance = 1e-12)
  expect_equal(num(f("gp", f64(p))[[1]]), vapply(1:3, \(k) fd(\(v) exact(replace(p, k, v)), p[k]), 1), tolerance = 1e-9)
})

test_that("rows = TRUE: the Hessian in psi row by row is used only where it is accurate, and its gradients are consistent", {
  skip_if_no_um()
  # one node (Laplace): holding the node fixed would drop the effect of the mode; the chunk keeps the general way
  ch <- lapply(normal_problem(size = 2L)$chunks, \(x) c(x, list(all = x$one)))
  a <- lumos_unit_marginal(ch, f64(0), f64(0), rows = TRUE)
  b <- lumos_unit_marginal(ch, f64(0), f64(0), rows = FALSE)
  expect_equal(num(a("fgh", f64(0.3), f64(0.2))[[3]]), num(b("fgh", f64(0.3), f64(0.2))[[3]]), tolerance = 1e-12)
  # 15 nodes, psi an item intercept: close to the general way, and "outer" is the derivative of f + sum(M * H) / 2
  set.seed(3)
  n <- 30L
  J <- 5L
  y <- f64(matrix(rbinom(n * J, 1, 0.5), n, J))
  gh <- elgm_gh(15)
  z <- f64(sqrt(2) * gh$x)$view(c(1, 1, 15))$expand(c(n, 1, 15))
  lw <- f64(log(gh$w) + gh$x^2 + 0.5 * log(2))$unsqueeze(1)
  lj <- function(p, psi, u) {
    v <- u$squeeze(3)                                   # [Q, n]
    eta <- p[1]$exp() * v$unsqueeze(3) + psi            # [Q, n, J]
    ((y * eta - torch::nnf_softplus(eta))$sum(dim = 3) - 0.5 * v * v - 0.5 * log(2 * pi))$t()
  }
  mk <- \(rows) lumos_unit_marginal(list(list(one = lj, all = lj, nodes = z, logw = lw)), f64(0), f64(rep(0, J)), rows = rows)
  a <- mk(TRUE)
  b <- mk(FALSE)
  psi <- f64(c(-0.4, -0.2, 0, 0.2, 0.4))
  Ha <- num(a("fgh", f64(0.1), psi)[[3]])
  Hb <- num(b("fgh", f64(0.1), psi)[[3]])
  expect_equal(Ha, Hb, tolerance = 1e-4)
  expect_gt(max(abs(Ha - Hb)), 0) # really another route
  M <- f64(diag(J) * 0.3 + 0.1)
  g <- function(p0, s0) sum(num(M) * num(a("fgh", f64(p0), f64(s0))[[3]])) / 2 + num(a("f", f64(p0), f64(s0))[[1]])
  o <- lapply(a("outer", f64(0.1), psi, M), num)
  expect_equal(o[[1]], fd(\(v) g(v, num(psi)), 0.1), tolerance = 1e-7)
  expect_equal(o[[2]][2], fd(\(v) g(0.1, replace(num(psi), 2, v)), -0.2), tolerance = 1e-7)
})

test_that("mode fgp and lumos_unit_marginal_batch match sequential evaluations", {
  skip_if_no_um()
  set.seed(11)
  n <- 40L
  J <- 4L
  y <- f64(matrix(rbinom(n * J, 1L, 0.5), n, J))
  gh <- elgm_gh(9)
  z <- f64(sqrt(2) * gh$x)$unsqueeze(1L)
  lw <- f64(log(gh$w) + gh$x^2 + 0.5 * log(2))
  lj <- function(p, psi, u, y_dat) {
    v <- u$squeeze(3L)$t()
    eta <- p[1L]$exp() * v$unsqueeze(3L) + p[2L]
    (y_dat$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) - 0.5 * v * v - 0.5 * log(2 * pi)
  }
  fns <- lapply(1:4, \(i) lumos_unit_marginal_data(lj, list(y), z, lw, f64(c(0, 0)), chunk = 20L))
  ps <- list(f64(c(0.1, -0.2)), f64(c(-0.3, 0.4)), f64(c(0.2, 0.1)), f64(c(0.0, -0.5)))

  # Mode fgp vs separate f + gp
  r_fgp <- fns[[1L]]("fgp", ps[[1L]])
  expect_equal(num(r_fgp[[1L]]), num(fns[[1L]]("f", ps[[1L]])[[1L]]), tolerance = 1e-14)
  expect_equal(num(r_fgp[[2L]]), num(fns[[1L]]("gp", ps[[1L]])[[1L]]), tolerance = 1e-14)

  # Parallel batch across 4 handles vs sequential loop
  rb <- lumos_unit_marginal_batch(fns, "fgp", ps, threads = 2L)
  for (c in seq_along(fns)) {
    rs <- fns[[c]]("fgp", ps[[c]])
    expect_equal(num(rb[[c]][[1L]]), num(rs[[1L]]), tolerance = 1e-14)
    expect_equal(num(rb[[c]][[2L]]), num(rs[[2L]]), tolerance = 1e-14)
  }
})

test_that("modes laplace_psi and laplace_psi_f match manual R Newton single and batched", {
  skip_if_no_um()
  set.seed(17)
  n <- 50L
  J <- 4L
  y <- f64(matrix(rbinom(n * J, 1L, 0.5), n, J))
  gh <- elgm_gh(9)
  z <- f64(sqrt(2) * gh$x)$unsqueeze(1L)
  lw <- f64(log(gh$w) + gh$x^2 + 0.5 * log(2))
  lj <- function(p, psi, u, y_dat) {
    v <- u$squeeze(3L)$t()
    eta <- p[1L]$exp() * v$unsqueeze(3L) - psi
    (y_dat$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) - 0.5 * v * v - 0.5 * log(2 * pi)
  }
  extra <- function(p, psi) psi$pow(2)$sum() * 0.5 + p[1L]$pow(2) * 0.5
  fns <- lapply(1:4, \(i) lumos_unit_marginal_data(lj, list(y), z, lw, f64(0), psi = f64(rep(0, J)), extra = extra, chunk = 25L))
  ps <- list(f64(0.1), f64(-0.2), f64(0.35), f64(0.05))
  ss <- lapply(1:4, \(i) f64(rep(0, J)))

  manual_lap <- function(fn, p, s0) {
    s <- s0$clone()
    r <- fn("fgh", p, s)
    for (it in 1:50) {
      H <- 0.5 * (r[[3L]] + r[[3L]]$t())
      ch <- torch::linalg_cholesky_ex(H)
      step <- -torch::torch_cholesky_solve(r[[2L]]$unsqueeze(2L), ch$L)$squeeze(2L)
      if (max(abs(num(step))) < 1e-8) break   # as the C++ solve (0.8.5): no evaluation for a negligible step
      al <- 1
      repeat {
        rc <- fn("fgh", p, s + al * step)
        if (num(rc[[1L]]) <= num(r[[1L]]) + 1e-10) break
        al <- al * 0.5
      }
      s <- s + al * step
      r <- rc
      if (max(abs(num(step)) * al) < 1e-8) break
    }
    H <- 0.5 * (r[[3L]] + r[[3L]]$t())
    L <- torch::linalg_cholesky_ex(H)$L
    W <- torch::torch_cholesky_inverse(L)
    f_lap <- num(r[[1L]]) + num(L$diag()$log()$sum()) - 0.5 * J * log(2 * pi)
    a <- fn("outer", p, s, W)
    v <- torch::torch_matmul(W, a[[2L]])
    cr <- fn("cross", p, s, v)
    list(f = f_lap, g = num(a[[1L]] - cr[[1L]]), s = num(s), H = num(H))
  }

  rb_g <- lumos_unit_marginal_batch(fns, "laplace_psi", ps, ss, threads = 2L)
  rb_f <- lumos_unit_marginal_batch(fns, "laplace_psi_f", ps, ss, threads = 2L)
  for (c in seq_along(fns)) {
    ref <- manual_lap(fns[[c]], ps[[c]], ss[[c]])
    expect_equal(num(rb_g[[c]][[1L]]), ref$f, tolerance = 1e-12)
    expect_equal(num(rb_g[[c]][[2L]]), ref$g, tolerance = 1e-12)
    expect_equal(num(rb_g[[c]][[3L]]), ref$s, tolerance = 1e-12)
    expect_equal(num(rb_g[[c]][[4L]]), ref$H, tolerance = 1e-12)
    expect_equal(num(rb_f[[c]][[1L]]), ref$f, tolerance = 1e-12)
    expect_equal(num(rb_f[[c]][[2L]]), ref$s, tolerance = 1e-12)
    expect_equal(num(rb_f[[c]][[3L]]), ref$H, tolerance = 1e-12)
  }
})

test_that("lumos_unit_marginal_clone shares the recording and keeps its own mode cache", {
  skip_if_no_um()
  set.seed(12)
  n <- 30L
  J <- 4L
  y <- f64(matrix(rbinom(n * J, 1L, 0.5), n, J))
  gh <- elgm_gh(7)
  z <- f64(sqrt(2) * gh$x)$unsqueeze(1L)
  lw <- f64(log(gh$w) + gh$x^2 + 0.5 * log(2))
  lj <- function(p, psi, u, y_dat) {
    v <- u$squeeze(3L)$t()
    eta <- p[1L]$exp() * v$unsqueeze(3L) + p[2L]
    (y_dat$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) - 0.5 * v * v - 0.5 * log(2 * pi)
  }
  f1 <- lumos_unit_marginal_data(lj, list(y), z, lw, f64(c(0, 0)), chunk = 10L, threads = 2L)
  f2 <- lumos_unit_marginal_clone(f1)
  f3 <- lumos_unit_marginal_clone(f2, threads = 1L)
  key <- \(f) .Call(lumos:::C_lumos_ptr_key, attr(f, "um_live")())
  expect_false(identical(key(f1), key(f2)))
  expect_identical(attr(f2, "um_threads"), 2L)
  expect_identical(attr(f3, "um_threads"), 1L)
  pa <- f64(c(0.2, -0.1))
  pb <- f64(c(-0.4, 0.3))
  ref_a <- f1("fgp", pa)
  # moving the clone's modes elsewhere does not touch the original's (and the other way round)
  invisible(f2("fgp", pb))
  r1 <- f1("fgp", pa)
  expect_equal(num(r1[[1L]]), num(ref_a[[1L]]), tolerance = 0)
  expect_equal(num(r1[[2L]]), num(ref_a[[2L]]), tolerance = 0)
  for (fc in list(f2, f3)) {
    rc <- fc("fgp", pa)
    expect_equal(num(rc[[1L]]), num(ref_a[[1L]]), tolerance = 1e-12)
    expect_equal(num(rc[[2L]]), num(ref_a[[2L]]), tolerance = 1e-10)
    expect_equal(num(fc("hess", pa)[[1L]]), num(f1("hess", pa)[[1L]]), tolerance = 1e-9)
  }
  # the clones work in the batched evaluation, and outlive the original handle's R object
  rb <- lumos_unit_marginal_batch(list(f1, f2, f3), "fgp", list(pa, pb, pa), threads = 3L)
  expect_equal(num(rb[[2L]][[1L]]), num(f1("fgp", pb)[[1L]]), tolerance = 1e-12)
  rm(f1)
  invisible(gc())
  expect_equal(num(f3("fgp", pa)[[1L]]), num(ref_a[[1L]]), tolerance = 1e-12)
  expect_error(lumos_unit_marginal_clone(function() 1), "must come from")
})

