# 2026-12-21：兩個精確改寫的等價測試
# (1) ψ 經逐元素的非線性函數進入（exp(la)[item]）時，逐列 Hessian 仍然可用：d/dψ 每次用 AD 重算，加上 dF/dh · h''
# (2) d = 0 引擎的 laplace_grad 用 H 的稀疏型樣著色，結果和稠密算法相同
f64 <- function(x, ...) torch::torch_tensor(x, dtype = torch::torch_float64(), ...)$clone()
num <- function(x) as.numeric(x$cpu())
fd1 <- function(f, x, h = 1e-5) (f(x + h) - f(x - h)) / (2 * h)

test_that("rows: psi entering through exp() keeps the row by row Hessian, and outer matches finite differences", {
  skip_if_no_torch()
  testthat::skip_if_not(lumos_ad_available(), "lumos built without the function transforms")
  set.seed(4)
  n <- 40L
  J <- 5L
  y <- f64(matrix(rbinom(n * J, 1, 0.5), n, J))
  gh <- elgm_gh(15)
  z <- f64(sqrt(2) * gh$x)$view(c(1, 1, 15))$expand(c(n, 1, 15))
  lw <- f64(log(gh$w) + gh$x^2 + 0.5 * log(2))$unsqueeze(1)
  lj <- function(p, psi, u) {
    v <- u$squeeze(3)                                   # [Q, n]
    eta <- psi$exp() * v$unsqueeze(3) + p[1]            # [Q, n, J]: the slope of item j is exp(psi[j])
    ((y * eta - torch::nnf_softplus(eta))$sum(dim = 3) - 0.5 * v * v - 0.5 * log(2 * pi))$t()
  }
  mk <- \(rows) lumos_unit_marginal(list(list(one = lj, all = lj, nodes = z, logw = lw)), f64(0), f64(rep(0, J)), rows = rows)
  a <- mk(TRUE)
  b <- mk(FALSE)
  psi <- f64(c(-0.4, -0.2, 0, 0.2, 0.4))
  Ha <- num(a("fgh", f64(0.1), psi)[[3]])
  Hb <- num(b("fgh", f64(0.1), psi)[[3]])
  expect_equal(Ha, Hb, tolerance = 1e-4)
  expect_gt(max(abs(Ha - Hb)), 0)   # the rows route, not the general one
  # third derivatives: outer is the gradient of f + sum(M * H) / 2, H the rows Hessian
  M <- f64(diag(J) * 0.3 + 0.1)
  g <- function(p0, s0) sum(num(M) * num(a("fgh", f64(p0), f64(s0))[[3]])) / 2 + num(a("f", f64(p0), f64(s0))[[1]])
  o <- lapply(a("outer", f64(0.1), psi, M), num)
  expect_equal(o[[1]], fd1(\(v) g(v, num(psi)), 0.1), tolerance = 1e-7)
  for (k in c(1L, 4L)) expect_equal(o[[2]][k], fd1(\(v) g(0.1, replace(num(psi), k, v)), num(psi)[k]), tolerance = 1e-7)
})

test_that("rows: a cut tensor linear in psi beside one through exp() (random-item TPPCM, 2026-12-22)", {
  # 0.8.1 stopped at the first evaluation ("element 0 of tensors does not require grad"): h'' was taken of the
  # linear tensor too, whose d/dpsi has no graph
  skip_if_no_torch()
  testthat::skip_if_not(lumos_ad_available(), "lumos built without the function transforms")
  set.seed(5)
  n <- 40L
  J <- 4L
  y <- f64(matrix(rbinom(n * J, 1, 0.5), n, J))
  gh <- elgm_gh(15)
  z <- f64(sqrt(2) * gh$x)$view(c(1, 1, 15))$expand(c(n, 1, 15))
  lw <- f64(log(gh$w) + gh$x^2 + 0.5 * log(2))$unsqueeze(1)
  lj <- function(p, psi, u) {
    v <- u$squeeze(3)                                                    # [Q, n]
    la <- psi[1:J]
    b <- psi[(J + 1):(2 * J)]
    eta <- la$exp() * v$unsqueeze(3) - b + p[1]                           # slope exp(la[j]) (nonlinear), intercept b[j] (linear)
    ((y * eta - torch::nnf_softplus(eta))$sum(dim = 3) - 0.5 * v * v - 0.5 * log(2 * pi))$t()
  }
  mk <- \(rows) lumos_unit_marginal(list(list(one = lj, all = lj, nodes = z, logw = lw)), f64(0), f64(rep(0, 2 * J)), rows = rows)
  a <- mk(TRUE)
  b <- mk(FALSE)
  psi <- f64(c(-0.3, 0.1, 0.2, 0.4, 0.5, -0.2, 0, 0.3))
  Ha <- num(a("fgh", f64(0.1), psi)[[3]])
  Hb <- num(b("fgh", f64(0.1), psi)[[3]])
  expect_equal(Ha, Hb, tolerance = 1e-4)
  expect_gt(max(abs(Ha - Hb)), 0)
  M <- f64(diag(2 * J) * 0.3 + 0.05)
  g <- function(p0, s0) sum(num(M) * num(a("fgh", f64(p0), f64(s0))[[3]])) / 2 + num(a("f", f64(p0), f64(s0))[[1]])
  o <- lapply(a("outer", f64(0.1), psi, M), num)
  expect_equal(o[[1]], fd1(\(v) g(v, num(psi)), 0.1), tolerance = 1e-7)
  for (k in c(2L, 6L)) expect_equal(o[[2]][k], fd1(\(v) g(0.1, replace(num(psi), k, v)), num(psi)[k]), tolerance = 1e-7)
})

test_that("rows: places of a cell that couple (partial credit steps) are coloured, one pass per colour", {
  # 2026-12-22: J items x 2 steps per cell couple only within an item, so 2 colours do what 2J passes did
  skip_if_no_torch()
  testthat::skip_if_not(lumos_ad_available(), "lumos built without the function transforms")
  set.seed(11)
  n <- 30L
  J <- 4L
  yk <- matrix(sample(0:2, n * J, TRUE), n, J)
  Y <- f64(array(outer(c(yk), 0:2, `==`) * 1, c(n, J, 3)))$unsqueeze(2)          # [n, 1, J, 3]
  gh <- elgm_gh(11)
  z <- f64(sqrt(2) * gh$x)$view(c(1, 1, 11))$expand(c(n, 1, 11))
  lw <- f64(log(gh$w) + gh$x^2 + 0.5 * log(2))$unsqueeze(1)
  lj <- function(p, psi, u) {
    v <- u$squeeze(3)$t()                                                      # [n, Q]: cut tensors laid out [unit, node, ...]
    la <- psi[1:J]
    b <- psi[(J + 1):(3 * J)]$view(c(J, 2))
    st <- la$exp()$view(c(1, 1, J, 1)) * (v$unsqueeze(3)$unsqueeze(4) - b$view(c(1, 1, J, 2))) + p[1]
    zc <- torch::torch_cat(list(torch::torch_zeros_like(st[, , , 1:1]), st$cumsum(4)), dim = 4)
    lp <- zc - zc$logsumexp(4, keepdim = TRUE)
    (lp * Y)$sum(c(3, 4)) - 0.5 * v * v - 0.5 * log(2 * pi)
  }
  mk <- \(rows) lumos_unit_marginal(list(list(one = lj, all = lj, nodes = z, logw = lw)), f64(0), f64(rep(0, 3 * J)), rows = rows)
  psi <- f64(c(-0.3, 0.1, 0.2, 0.4, -0.5, 0.2, -0.1, 0.6, 0, 0.3, -0.4, 0.5))
  H_col <- num(mk(TRUE)("fgh", f64(0.1), psi)[[3]])
  withr::with_envvar(c(LUMOS_UM_NO_SLOT_COLOUR = "1"), H_pass <- num(mk(TRUE)("fgh", f64(0.1), psi)[[3]]))
  H_gen <- num(mk(FALSE)("fgh", f64(0.1), psi)[[3]])
  expect_equal(H_col, H_pass, tolerance = 1e-12)   # same nodes, same pairs: equal up to rounding
  expect_equal(H_col, H_gen, tolerance = 1e-4)     # nodes held fixed vs moving: close
  expect_gt(max(abs(H_col - H_gen)), 0)            # so the rows were in use
})

test_that("rows: a linear tensor reading two elements of psi beside a nonlinear one keeps its own d/dpsi", {
  # external review 2026-12-22: the nonlinear pass overwrote every cut tensor's d/dpsi with one column
  skip_if_no_torch()
  testthat::skip_if_not(lumos_ad_available(), "lumos built without the function transforms")
  set.seed(7)
  n <- 40L
  J <- 3L
  y <- f64(matrix(rbinom(n * J, 1, 0.5), n, J))
  gh <- elgm_gh(15)
  z <- f64(sqrt(2) * gh$x)$view(c(1, 1, 15))$expand(c(n, 1, 15))
  lw <- f64(log(gh$w) + gh$x^2 + 0.5 * log(2))$unsqueeze(1)
  lj <- function(p, psi, u) {
    v <- u$squeeze(3)
    la <- psi[1:J]
    off <- psi[(J + 1):(2 * J)] + psi[2 * J + 1]                       # each intercept reads two elements of psi
    eta <- la$exp() * v$unsqueeze(3) - off + p[1]
    ((y * eta - torch::nnf_softplus(eta))$sum(dim = 3) - 0.5 * v * v - 0.5 * log(2 * pi))$t()
  }
  mk <- \(rows) lumos_unit_marginal(list(list(one = lj, all = lj, nodes = z, logw = lw)), f64(0), f64(rep(0, 2 * J + 1)), rows = rows)
  a <- mk(TRUE)
  b <- mk(FALSE)
  psi <- f64(c(-0.3, 0.2, 0.4, 0.5, -0.2, 0.1, 0.3))
  Ha <- num(a("fgh", f64(0.1), psi)[[3]])
  Hb <- num(b("fgh", f64(0.1), psi)[[3]])
  expect_equal(Ha, Hb, tolerance = 1e-4)       # nodes held fixed vs nodes moving with psi: close, not equal
  expect_gt(max(abs(Ha - Hb)), 0)
})

test_that("d = 0: laplace_grad with the coloured Hessian equals the dense one (diagonal and a dense column)", {
  skip_if_no_torch()
  testthat::skip_if_not(lumos_ad_available(), "lumos built without the function transforms")
  set.seed(5)
  G <- 12L
  grp <- rep(seq_len(G), each = 6)
  y <- rpois(length(grp), exp(0.3 + rnorm(G, 0, 0.5)[grp]))
  yt <- f64(y)
  gi <- torch::torch_tensor(grp, dtype = torch::torch_long())
  # psi = (u[1..G], m): u is read by its own group only, m by all rows (a dense column of H)
  prior <- function(p) {
    eta <- p$m + p$u[gi]
    -(yt * eta - eta$exp())$sum() + 0.5 * (p$u / p$ls$exp())$pow(2)$sum() + G * p$ls + 0.5 * p$m$pow(2)$sum() + 0.5 * p$b$pow(2)$sum() +
      0.1 * p$b$sum() * p$m$sum()
  }
  par <- list(b = f64(0.2), ls = f64(-0.5), u = f64(rnorm(G, 0, 0.3)), m = f64(0.1))
  run <- function(colour) {
    old <- Sys.getenv("LUMOS_NO_COLOUR")
    on.exit(Sys.setenv(LUMOS_NO_COLOUR = old))
    Sys.setenv(LUMOS_NO_COLOUR = if (colour) "" else "1")
    lay <- lumos:::um_psi(lumos:::um_engine_d0(prior = prior), c("u", "m"))
    r <- lay$eval(par)
    c(r$f, r$g)
  }
  a <- run(TRUE)
  b <- run(FALSE)
  expect_equal(a, b, tolerance = 1e-10)
  expect_true(all(is.finite(a)))
})

test_that("rows in p: categories that couple through a softmax get their cross terms (hess_fixed close to hess, not equal)", {
  skip_if_no_torch()
  testthat::skip_if_not(lumos_ad_available(), "lumos built without the function transforms")
  set.seed(6)
  n <- 60L
  J <- 3L
  K <- 3L
  ycat <- matrix(sample.int(K, n * J, replace = TRUE), n, J)
  oh <- f64(array(outer(c(ycat), seq_len(K), "==") * 1, c(n, J, K)))       # [n, J, K]
  gh <- elgm_gh(11)
  z <- f64(sqrt(2) * gh$x)$unsqueeze(1L)
  lw <- f64(log(gh$w) + gh$x^2 + 0.5 * log(2))
  lj <- function(p, psi, u, y_dat) {
    v <- u$squeeze(3L)$t()                                      # [n, Q]
    a <- p[1:(J * K)]$view(c(J, K))
    cc <- p[(J * K + 1):(2 * J * K)]$view(c(J, K))
    eta <- a * v$unsqueeze(3L)$unsqueeze(4L) + cc               # [n, Q, J, K]
    (y_dat$unsqueeze(2L) * torch::nnf_log_softmax(eta, dim = 4L))$sum(dim = c(3L, 4L)) - 0.5 * v * v - 0.5 * log(2 * pi)
  }
  p <- f64(c(rnorm(J * K, 0.5, 0.3), rnorm(J * K, 0, 0.5)))
  f <- lumos_unit_marginal_data(lj, list(oh), z, lw, p * 0, chunk = 30L)
  Hf <- num(f("hess_fixed", p)[[1]])
  H <- num(f("hess", p)[[1]])
  expect_equal(Hf, H, tolerance = 1e-2)
  expect_gt(max(abs(Hf - H)), 0)                    # the rows route (nodes held fixed), not the general one
  P <- 2L * J * K
  expect_equal(matrix(Hf, P), t(matrix(Hf, P)), tolerance = 1e-12)
})
