# lumos's own operators (t_betainc, t_gammainc, t_gammaincc, t_stdtr) inside lumos's own transforms: grad, jvp,
# hessian (forward over reverse), jacrev, jacfwd and vmap, alone and nested.
# The reference values are not from lumos: a 40-digit quadrature of the density and of its derivatives in a and b
# (mpmath), and central differences of pbeta(), pgamma() and pt() of R.
skip_if_not(lumos_ad_available())
tt <- function(x) torch::torch_tensor(x, dtype = torch::torch_float64())
num <- function(x) as.numeric(x)

# I_x(a, b): gradient (a, b, x) and Hessian (aa, ab, bb, ax, bx, xx)
beta_ref <- list(
  list(z = c(2.5, 3.5, 0.3),
    g = c(-0.20268249182819467828, 0.11134948154937009809, 1.8297671231132145559),
    h = c(0.10714973301687972751, -0.032771451239304881411, -0.00037824413269432122768, -0.36780474007033539986,
      0.45064617910505454776, 2.6139530330188783792)),
  list(z = c(0.7, 40, 0.01),
    g = c(-0.62201152486510821008, 0.0068258440881803835342, 27.339041190116344188),
    h = c(0.47498942063661777213, 0.0020224587512575803146, -0.00011998151921829236199, 8.440823540829796495,
      0.2054547026298030832, -1897.1637674353464134)),
  list(z = c(30, 0.4, 0.97),
    g = c(-0.0059006710222236925858, 0.40574028867958248183, 5.9323153899657967421),
    h = c(0.00029889985350552146037, -0.01437439580210875752, 0.23691952358067299093, -0.10080345976331145301,
      14.550378159867219988, 296.00419059210769131)))
# P(a, x): gradient (a, x) and Hessian (aa, ax, xx)
gamma_ref <- list(
  list(z = c(2.5, 1.7), g = c(-0.26654260855002462714, 0.30460467401363455208),
    h = c(0.10987928786794805305, -0.052552953867049238689, -0.03583584400160405793)),
  list(z = c(0.3, 0.05), g = c(-1.2807336081258728898, 2.5888521617070485978),
    h = c(3.1692005721089649942, 1.3120094317882927618, -38.83278242560572753)),
  list(z = c(60, 75), g = c(-0.0091889111002106313813, 0.0082130562708798270679),
    h = c(-0.00205308533474452264, 0.0019013227907812069045, -0.0017521186711210297745)))
hess3 <- function(h) matrix(c(h[1], h[2], h[4], h[2], h[3], h[5], h[4], h[5], h[6]), 3)
hess2 <- function(h) matrix(c(h[1], h[2], h[2], h[3]), 2)
fb <- function(v) t_betainc(v[1], v[2], v[3])
fg <- function(v) t_gammainc(v[1], v[2])
fgc <- function(v) t_gammaincc(v[1], v[2])

test_that("grad, jvp, hessian, jacrev and jacfwd through t_betainc match a 40-digit reference", {
  for (r in beta_ref) {
    v <- tt(r$z)
    g <- num(lumos_grad(fb)(v))
    expect_equal(g, r$g, tolerance = 1e-12)
    jv <- vapply(1:3, function(i) num(lumos_jvp(fb, v, tt(as.numeric(1:3 == i)))$jvp), 0)
    expect_equal(jv, r$g, tolerance = 1e-12)
    expect_equal(num(lumos_jacfwd(fb)(v)), r$g, tolerance = 1e-12)
    H <- matrix(num(lumos_hessian(fb)(v)), 3, 3)
    expect_equal(H, hess3(r$h), tolerance = 1e-11)
    expect_equal(matrix(num(lumos_jacrev(lumos_grad(fb))(v)), 3, 3), hess3(r$h), tolerance = 1e-11)
    expect_equal(matrix(num(lumos_jacfwd(lumos_jacfwd(fb))(v)), 3, 3), hess3(r$h), tolerance = 1e-11)
    expect_equal(num(lumos_grad(function(u) lumos_grad(function(w) fb(torch::torch_stack(list(w, v[2], v[3]))))(u))(v[1])), r$h[1],
      tolerance = 1e-11)
  }
})

test_that("the same for t_gammainc and t_gammaincc", {
  for (r in gamma_ref) {
    v <- tt(r$z)
    expect_equal(num(lumos_grad(fg)(v)), r$g, tolerance = 1e-12)
    expect_equal(num(lumos_grad(fgc)(v)), -r$g, tolerance = 1e-12)
    jv <- vapply(1:2, function(i) num(lumos_jvp(fg, v, tt(as.numeric(1:2 == i)))$jvp), 0)
    expect_equal(jv, r$g, tolerance = 1e-12)
    expect_equal(matrix(num(lumos_hessian(fg)(v)), 2, 2), hess2(r$h), tolerance = 1e-11)
    expect_equal(matrix(num(lumos_hessian(fgc)(v)), 2, 2), -hess2(r$h), tolerance = 1e-11)
    expect_equal(matrix(num(lumos_jacrev(lumos_grad(fg))(v)), 2, 2), hess2(r$h), tolerance = 1e-11)
    expect_equal(matrix(num(lumos_jacfwd(lumos_jacfwd(fgc))(v)), 2, 2), -hess2(r$h), tolerance = 1e-11)
  }
})

test_that("t_betaincc inside the transforms is minus t_betainc", {
  fc <- function(v) t_betaincc(v[1], v[2], v[3])
  for (r in beta_ref) {
    v <- tt(r$z)
    expect_equal(num(lumos_grad(fc)(v)), -r$g, tolerance = 1e-12)
    expect_equal(vapply(1:3, function(i) num(lumos_jvp(fc, v, tt(as.numeric(1:3 == i)))$jvp), 0), -r$g, tolerance = 1e-12)
    expect_equal(matrix(num(lumos_hessian(fc)(v)), 3, 3), -hess3(r$h), tolerance = 1e-11)
  }
  V <- tt(do.call(rbind, lapply(beta_ref, `[[`, "z")))
  G <- lumos_vmap(lumos_grad(fc))(V)
  for (n in 1:3) expect_equal(num(G[n, ]), -beta_ref[[n]]$g, tolerance = 1e-12)
})

test_that("t_stdtr inside the transforms matches differences of pt()", {
  ft <- function(v) t_stdtr(v[1], v[2])$sum()
  rich <- function(D, h) (4 * D(h / 2) - D(h)) / 3
  for (z in list(c(4.5, 0.7), c(30, -2.2), c(1.5, 3), c(12, 0.2))) {
    v <- tt(z)
    g_ref <- c(rich(function(h) (pt(z[2], z[1] + h) - pt(z[2], z[1] - h)) / (2 * h), 1e-3 * z[1]), dt(z[2], z[1]))
    g <- num(lumos_grad(ft)(v))
    expect_equal(g, g_ref, tolerance = 1e-8)
    expect_equal(vapply(1:2, function(i) num(lumos_jvp(ft, v, tt(as.numeric(1:2 == i)))$jvp), 0), g, tolerance = 1e-13)
    gl <- function(zz) num(lumos_grad(ft)(tt(zz)))
    H_ref <- sapply(1:2, function(i) rich(function(h) {
      e <- replace(numeric(2), i, h * max(1, z[i])); (gl(z + e) - gl(z - e)) / (2 * h * max(1, z[i]))}, 1e-3))
    H <- matrix(num(lumos_hessian(ft)(v)), 2, 2)
    expect_equal(H, H_ref, tolerance = 1e-7)
    expect_equal(H, t(H), tolerance = 1e-12)
    # the second derivative in t alone is the derivative of the density
    expect_equal(H[2, 2], rich(function(h) (dt(z[2] + h, z[1]) - dt(z[2] - h, z[1])) / (2 * h), 1e-3), tolerance = 1e-8)
  }
})

test_that("large shapes: grad and hessian through the transforms match the reference", {
  # a = 1e5, b = 1e7, x a quarter of a standard deviation below the mean; references: R's functions and differences
  z <- c(1e5, 1e7, 0.009893163974554603)
  v <- tt(z)
  expect_equal(num(t_betainc(z[1], z[2], z[3])), pbeta(z[3], z[1], z[2]), tolerance = 1e-12)
  g <- num(lumos_grad(fb)(v))
  cd <- function(f, u, s) (f(u + s) - f(u - s)) / (2 * s)
  expect_equal(g[1], cd(function(u) pbeta(z[3], u, z[2]), z[1], 0.5), tolerance = 1e-6)
  expect_equal(g[2], cd(function(u) pbeta(z[3], z[1], u), z[2], 50), tolerance = 1e-6)
  # the derivative in x is the density, an operator of its own that keeps its digits for large shapes
  expect_equal(g[3], dbeta(z[3], z[1], z[2]), tolerance = 1e-12)
  H <- matrix(num(lumos_hessian(fb)(v)), 3, 3)
  gl <- function(zz) num(lumos_grad(fb)(tt(zz)))
  st <- c(0.5, 50, 1e-7)
  H_ref <- sapply(1:3, function(i) { e <- replace(numeric(3), i, st[i]); (gl(z + e) - gl(z - e)) / (2 * st[i]) })
  expect_equal(H / sqrt(outer(abs(diag(H)), abs(diag(H)))), H_ref / sqrt(outer(abs(diag(H)), abs(diag(H)))), tolerance = 1e-5)
  expect_equal(H, t(H), tolerance = 1e-10)
  a <- 1e8
  vg <- tt(c(a, a + 3000))
  expect_equal(num(lumos_grad(fg)(vg))[2], dgamma(a + 3000, a), tolerance = 1e-12)
  Hg <- matrix(num(lumos_hessian(fg)(vg)), 2, 2)
  glg <- function(zz) num(lumos_grad(fg)(tt(zz)))
  Hg_ref <- sapply(1:2, function(i) { e <- replace(numeric(2), i, 50); (glg(c(a, a + 3000) + e) - glg(c(a, a + 3000) - e)) / 100 })
  expect_equal(Hg, Hg_ref, tolerance = 1e-5)
})

test_that("vmap, vmap(grad), vmap(jvp) and vmap(hessian) equal the loop, with broadcasting", {
  Z <- rbind(c(2.5, 3.5, 0.3), c(0.7, 40, 0.01), c(30, 0.4, 0.97), c(1e5, 1e7, 0.0099))
  V <- tt(Z)
  expect_equal(num(lumos_vmap(fb)(V)), pbeta(Z[, 3], Z[, 1], Z[, 2]), tolerance = 1e-12)
  G <- lumos_vmap(lumos_grad(fb))(V)
  expect_equal(G$shape, c(4L, 3L))
  HH <- lumos_vmap(lumos_hessian(fb))(V)
  expect_equal(HH$shape, c(4L, 3L, 3L))
  JV <- lumos_vmap(function(v) lumos_jvp(fb, v, tt(c(1, 0, 0)))$jvp)(V)
  for (n in 1:4) {
    v <- tt(Z[n, ])
    expect_equal(num(G[n, ]), num(lumos_grad(fb)(v)), tolerance = 1e-14)
    expect_equal(num(HH[n, , ]), num(lumos_hessian(fb)(v)), tolerance = 1e-14)
    expect_equal(num(JV[n]), num(lumos_grad(fb)(v))[1], tolerance = 1e-14)
  }
  # an argument with a dimension of its own next to the batch, and one that is not batched at all
  b <- tt(c(0.5, 2, 9)); x <- tt(0.35)$squeeze()
  a <- tt(c(1.5, 4))
  out <- lumos_vmap(function(ai) t_betainc(ai, b, x))(a)
  expect_equal(out$shape, c(2L, 3L))
  expect_equal(num(out$t()), as.numeric(outer(c(0.5, 2, 9), c(1.5, 4), function(b, a) pbeta(0.35, a, b))), tolerance = 1e-12)
  dg <- lumos_vmap(lumos_grad(function(ai) t_betainc(ai, b, x)$sum()))(a)
  cd <- function(a0) sum((pbeta(0.35, a0 + 1e-5, c(0.5, 2, 9)) - pbeta(0.35, a0 - 1e-5, c(0.5, 2, 9))) / 2e-5)
  expect_equal(num(dg), c(cd(1.5), cd(4)), tolerance = 1e-8)
  # gamma functions and the t distribution function
  Zg <- rbind(c(2.5, 1.7), c(0.3, 0.05), c(60, 75))
  expect_equal(num(lumos_vmap(fg)(tt(Zg))), pgamma(Zg[, 2], Zg[, 1]), tolerance = 1e-13)
  Gg <- lumos_vmap(lumos_grad(fgc))(tt(Zg))
  for (n in 1:3) expect_equal(num(Gg[n, ]), -gamma_ref[[n]]$g, tolerance = 1e-12)
  Hg <- lumos_vmap(lumos_hessian(fg))(tt(Zg))
  for (n in 1:3) expect_equal(matrix(num(Hg[n, , ]), 2, 2), hess2(gamma_ref[[n]]$h), tolerance = 1e-11)
  Zt <- rbind(c(4.5, 0.7), c(30, -2.2), c(1.5, 3))
  ft <- function(v) t_stdtr(v[1], v[2])$sum()
  expect_equal(num(lumos_vmap(ft)(tt(Zt))), pt(Zt[, 2], Zt[, 1]), tolerance = 1e-12)
  Gt <- lumos_vmap(lumos_grad(ft))(tt(Zt))
  expect_equal(num(Gt[, 2]), dt(Zt[, 2], Zt[, 1]), tolerance = 1e-10)
})

test_that("vmap over a lumos operator has a batching rule: no fallback warning from libtorch", {
  skip_if_not(nzchar(system.file(package = "lumos")), "lumos is not installed (a second R process must load it)")
  # the warning of libtorch's slow fallback goes to stderr of the process, so it is read from a second process
  code <- paste(
    "suppressPackageStartupMessages(library(lumos))",
    "tt <- function(x) torch::torch_tensor(x, dtype = torch::torch_float64())",
    "V <- tt(rbind(c(2.5, 3.5, 0.3), c(0.7, 40, 0.01)))",
    "f <- function(v) t_betainc(v[1], v[2], v[3]) + t_gammainc(v[1], v[3]) + t_gammaincc(v[2], v[3]) + t_stdtr(v[1], v[3])$sum()",
    "invisible(lumos_vmap(f)(V)); invisible(lumos_vmap(lumos_grad(f))(V)); invisible(lumos_vmap(lumos_hessian(f))(V))",
    "cat('done\\n')", sep = "; ")
  out <- suppressWarnings(system2(file.path(R.home("bin"), "Rscript"), c("-e", shQuote(code)), stdout = TRUE, stderr = TRUE,
    env = paste0("R_LIBS=", paste(.libPaths(), collapse = .Platform$path.sep))))
  expect_true(any(grepl("^done$", out)))
  expect_false(any(grepl("performance drop|batching rule", out)))
})

test_that("a third derivative with two differentiations in a shape stops, and names the functions and the transform", {
  a <- tt(2.5)$squeeze(); b <- tt(3.5)$squeeze(); x <- tt(0.3)$squeeze()
  g3 <- function(f) lumos_grad(lumos_grad(lumos_grad(f)))
  expect_error(g3(function(a) t_betainc(a, b, x))(a),
    "t_betainc\\(\\) and t_stdtr\\(\\): a derivative of order three or more .* is not implemented \\(asked for inside a grad transform\\)")
  expect_error(lumos_jvp(lumos_grad(lumos_grad(function(a) t_betainc(a, b, x))), a, tt(1)$squeeze()),
    "t_betainc\\(\\) and t_stdtr\\(\\).*asked for inside a jvp transform")
  expect_error(g3(function(a) t_gammainc(a, x))(a), "t_gammainc\\(\\) and t_gammaincc\\(\\).*asked for inside a grad transform")
  expect_error(g3(function(d) t_stdtr(d, x)$sum())(tt(4.5)$squeeze()), "t_betainc\\(\\) and t_stdtr\\(\\).*not implemented")
  expect_error(lumos_vmap(g3(function(a) t_gammaincc(a, x)))(tt(c(2.5, 3))), "t_gammainc\\(\\) and t_gammaincc\\(\\).*not implemented")
  # any order in x alone, and one differentiation in a with any number in x, are built from differentiable operators
  f2 <- function(u) dbeta(u, 2.5, 3.5)
  expect_equal(num(g3(function(x) t_betainc(a, b, x))(x)), (f2(0.3 + 1e-4) - 2 * f2(0.3) + f2(0.3 - 1e-4)) / 1e-8, tolerance = 1e-6)
  d3 <- num(lumos_grad(function(a) lumos_grad(lumos_grad(function(x) t_betainc(a, b, x)))(x))(a))
  fa <- function(a) (dbeta(0.3 + 1e-5, a, 3.5) - dbeta(0.3 - 1e-5, a, 3.5)) / 2e-5
  expect_equal(d3, (fa(2.5 + 1e-4) - fa(2.5 - 1e-4)) / 2e-4, tolerance = 1e-5)
})

test_that("the operators are recorded by lumos_tape() and the tape is differentiated by the transforms", {
  f <- function(v) t_betainc(v[1], v[2], torch::torch_sigmoid(v[3])) + t_gammainc(v[1], v[2])
  v <- tt(c(2.5, 3.5, -0.4))
  tp <- lumos_tape(f, list(v))
  expect_true(any(grepl("lumos::betainc", attr(tp, "ops"))))
  v2 <- tt(c(1.2, 0.8, 0.6))
  expect_equal(num(tp(v2)), num(f(v2)), tolerance = 1e-14)
  expect_equal(num(lumos_grad(function(u) tp(u))(v2)), num(lumos_grad(f)(v2)), tolerance = 1e-13)
  expect_equal(num(lumos_hessian(function(u) tp(u))(v2)), num(lumos_hessian(f)(v2)), tolerance = 1e-12)
})
