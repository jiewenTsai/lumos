# lumos：t_betainc()、t_gammainc() 在大形狀參數的準確度（對 pbeta、pgamma 掃對數格點）、對形狀參數的梯度（對中央差分）、
# 連分數不收斂時回 NaN 加警告、非 CPU 裝置報錯。實測數字寫在 src/lumos_special.cpp 檔尾與 ?t_betainc
skip_if_not(lumos_ad_available())
f64 <- function(x, rg = FALSE) torch::torch_tensor(x, dtype = torch::torch_float64(), requires_grad = rg)
eps <- .Machine$double.eps
sh <- 10^seq(-3, 10, by = 0.5)
pr <- c(1e-200, 1e-50, 1e-10, 1e-5, 0.01, 0.2, 0.5, 0.8, 0.99, 1 - 1e-5, 1 - 1e-10)
rel <- function(v, r) abs(v - r) / abs(r)
# 1e-12，或 x 的條件數乘上 4 個捨入單位：遠尾端 x 動最後一位，結果就動得比 1e-12 多，沒有哪個 double 的答案能更準
within <- function(err, cond) err / (1e-12 + 4 * cond * eps)

test_that("t_betainc matches pbeta on a log grid of shapes from 1e-3 to 1e10", {
  b <- expand.grid(a = sh, b = sh, p = pr)
  b$x <- suppressWarnings(qbeta(b$p, b$a, b$b))
  b <- rbind(b, expand.grid(a = sh, b = sh, p = NA, x = c(1e-10, 1e-5, 0.01, 0.3, 0.5, 0.9, 0.999, 1 - 1e-8)))
  b <- b[is.finite(b$x) & b$x > 0 & b$x < 1, ]
  expect_gt(nrow(b), 12000)
  expect_no_warning(I <- as.numeric(t_betainc(f64(b$a), f64(b$b), f64(b$x))))
  expect_false(anyNA(I))
  ref <- pbeta(b$x, b$a, b$b)
  lp <- suppressWarnings(pbeta(b$x, b$a, b$b, log.p = TRUE)); ld <- dbeta(b$x, b$a, b$b, log = TRUE)
  cond <- pmax(exp(ld + log(b$x) - lp), exp(ld + log1p(-b$x) - lp))
  cond[!is.finite(cond)] <- Inf                     # pbeta(log.p = TRUE) underflows in places; pbeta() is 0 there
  keep <- ref > 1e-300
  err <- rel(I, ref)
  expect_gt(sum(keep & cond < 450), 4000)
  expect_lt(max(err[keep & cond < 450]), 1e-12)      # measured 3.2e-13
  expect_lt(max(within(err, cond)[keep]), 1)         # measured 0.32
  # the upper tail, where it is not 1 minus a number near 1
  up <- pbeta(b$x, b$a, b$b, lower.tail = FALSE)
  # 1 - I has the absolute error of I, so its relative error may be larger by I / (1 - I)
  k <- up > 0.01 & cond < 450
  expect_lt(max(within(rel(1 - I, up), cond)[k] / pmax(1, ref / up)[k]), 1)
})

test_that("t_gammainc and t_gammaincc match pgamma on a log grid of shapes from 1e-3 to 1e10", {
  g <- expand.grid(a = sh, p = pr)
  g$x <- suppressWarnings(qgamma(g$p, g$a))
  g <- rbind(g, expand.grid(a = sh, p = NA, x = 10^(-3:10)))
  g <- g[is.finite(g$x) & g$x > 0, ]
  expect_gt(nrow(g), 600)
  expect_no_warning(P <- as.numeric(t_gammainc(f64(g$a), f64(g$x))))
  expect_no_warning(Q <- as.numeric(t_gammaincc(f64(g$a), f64(g$x))))
  expect_false(anyNA(P)); expect_false(anyNA(Q))
  ld <- dgamma(g$x, g$a, log = TRUE) + log(g$x)
  rP <- pgamma(g$x, g$a); rQ <- pgamma(g$x, g$a, lower.tail = FALSE)
  cP <- exp(ld - pgamma(g$x, g$a, log.p = TRUE)); cQ <- exp(ld - pgamma(g$x, g$a, lower.tail = FALSE, log.p = TRUE))
  kP <- rP > 1e-300; kQ <- rQ > 1e-300
  expect_lt(max(rel(P, rP)[kP & cP < 450]), 1e-12)   # measured 3.9e-13
  expect_lt(max(rel(Q, rQ)[kQ & cQ < 450]), 1e-12)   # measured 2.9e-13
  expect_lt(max(within(rel(P, rP), cP)[kP]), 1)
  expect_lt(max(within(rel(Q, rQ), cQ)[kQ]), 1)
})

test_that("the cases that used to be wrong: large shapes near the mode, mixed sizes", {
  for (a in c(1e5, 1e8, 1e10)) {
    expect_lt(rel(as.numeric(t_gammainc(f64(a), f64(a))), pgamma(a, a)), 1e-12)              # was 1.4e-10, 2.5e-8, 0.32
    expect_lt(rel(as.numeric(t_gammaincc(f64(a), f64(a))), pgamma(a, a, lower.tail = FALSE)), 1e-12)
  }
  for (a in c(1e7, 1e9)) expect_lt(rel(as.numeric(t_betainc(f64(a), f64(a), f64(0.5))), 0.5), 1e-12)  # was 4e-8, 7e-6
  expect_lt(rel(as.numeric(t_betainc(f64(0.5), f64(1e6), f64(1e-7))), pbeta(1e-7, 0.5, 1e6)), 1e-12)  # was 1e-9
  expect_lt(rel(as.numeric(t_betainc(f64(50), f64(1e8), f64(4e-7))), pbeta(4e-7, 50, 1e8)), 1e-12)    # was 9e-8
  expect_lt(rel(as.numeric(t_betainc(f64(100), f64(1e10), f64(1.05e-8))), pbeta(1.05e-8, 100, 1e10)), 1e-12)
  expect_lt(rel(as.numeric(t_betainc(f64(1e4), f64(1e-3), f64(0.99998))), pbeta(0.99998, 1e4, 1e-3)), 1e-12)
  # Q for a small shape is not 1 - P
  expect_lt(rel(as.numeric(t_gammaincc(f64(1e-3), f64(0.2))), pgamma(0.2, 1e-3, lower.tail = FALSE)), 1e-13)
  # above the grid: still a number, still right
  pm <- c(0.01, 0.5, 0.99)
  for (a in c(1e12, 1e15)) {
    x <- qgamma(pm, a)
    expect_no_warning(P <- as.numeric(t_gammainc(f64(a), f64(x))))
    expect_lt(max(rel(P, pgamma(x, a))), 1e-11)
    x <- qbeta(pm, a, a)
    expect_no_warning(I <- as.numeric(t_betainc(f64(a), f64(a), f64(x))))
    # pbeta() computes a - (a + b) x with a rounded product where the compiler does not fuse it (x86-64). At a = 1e12 that
    # alone is a relative error of 1.8e-10, so pbeta() is only a rough reference here; the next test has the accurate one.
    expect_lt(max(rel(I, pbeta(x, a, a))), 1e-7)
  }
})

test_that("values and derivatives match a high-precision reference that does not depend on the machine", {
  L <- strsplit(grep("^#", readLines(test_path("fixtures", "special_reference.txt")), invert = TRUE, value = TRUE), " ")
  num <- function(k) do.call(rbind, lapply(L[vapply(L, `[`, "", 1L) == k], function(z) as.numeric(z[-1L])))
  worst <- function(v, r) max(abs(v / r - 1))
  check <- function(M, k, f) {
    P <- f64(M[, seq_len(k)])
    expect_lt(worst(as.numeric(lumos_vmap(f)(P)), M[, k + 1L]), 1e-12)                           # measured 1.4e-13
    expect_lt(worst(as.array(lumos_vmap(lumos_grad(f))(P)), M[, k + 1L + seq_len(k)]), 2e-12)     # measured 1.4e-13
    H <- as.array(lumos_vmap(lumos_jacrev(lumos_grad(f)))(P))
    ij <- which(upper.tri(diag(k), TRUE), arr.ind = TRUE)
    ij <- ij[order(ij[, 1L], ij[, 2L]), , drop = FALSE]
    for (m in seq_len(nrow(ij))) expect_lt(worst(H[, ij[m, 1L], ij[m, 2L]], M[, 2L * k + 1L + m]), 1e-10)   # measured 6.1e-12
  }
  check(num("b"), 3L, function(p) t_betainc(p[1L], p[2L], p[3L]))
  check(num("g"), 2L, function(p) t_gammainc(p[1L], p[2L]))
  s <- num("s")
  expect_lt(worst(as.numeric(t_betainc(f64(s[, 1L]), f64(s[, 1L]), f64(s[, 2L]))), s[, 3L]), 1e-12)   # a = b up to 1e15: 1.7e-13
})

test_that("gradients in the shapes match central differences over the grid", {
  # d/dz of F: central differences of log F with one Richardson step; the step keeps the change of log F small
  dlog <- function(lf, z, k) {
    h <- z * min(1e-4, 2e-3 / (sqrt(z) * (1 + abs(k))))
    (4 * (lf(z + h / 2) - lf(z - h / 2)) / h - (lf(z + h) - lf(z - h)) / (2 * h)) / 3
  }
  sh1 <- 10^(-3:10); pr1 <- pr[-1]
  g <- expand.grid(a = sh1, p = pr1); g$x <- qgamma(g$p, g$a); g <- g[is.finite(g$x) & g$x > 0, ]
  A <- f64(g$a, TRUE); P <- t_gammainc(A, f64(g$x))
  dP <- as.numeric(torch::autograd_grad(P$sum(), A)[[1]]); P <- as.numeric(P)
  nd <- mapply(function(a, x, k) dlog(function(z) pgamma(x, z, log.p = TRUE), a, k), g$a, g$x, qnorm(g$p)) * P
  sc <- pmax(abs(nd), 1e-3 * pmin(P, 1 - P) / sqrt(pmax(g$a, 1)))
  expect_lt(max(abs(dP - nd) / sc), 5e-6)            # measured 1.7e-7, the accuracy of the differences
  A <- f64(g$a, TRUE); dQ <- as.numeric(torch::autograd_grad(t_gammaincc(A, f64(g$x))$sum(), A)[[1]])
  expect_lt(max(abs(dQ + dP) / sc), 1e-10)           # dQ/da = -dP/da, also where Q has its own formula

  b <- expand.grid(a = sh1, b = sh1, p = pr1); b$x <- suppressWarnings(qbeta(b$p, b$a, b$b))
  b <- b[is.finite(b$x) & b$x > 0 & b$x < 1, ]
  b <- b[abs(pbeta(b$x, b$a, b$b) / b$p - 1) < 1e-6, ]   # qbeta() itself fails in places
  expect_gt(nrow(b), 1200)
  A <- f64(b$a, TRUE); B <- f64(b$b, TRUE); I <- t_betainc(A, B, f64(b$x))
  dI <- torch::autograd_grad(I$sum(), list(A, B)); I <- as.numeric(I); k <- qnorm(b$p)
  ndA <- mapply(function(a, bb, x, k) dlog(function(z) pbeta(x, z, bb, log.p = TRUE), a, k), b$a, b$b, b$x, k) * I
  ndB <- mapply(function(a, bb, x, k) dlog(function(z) pbeta(x, a, z, log.p = TRUE), bb, k), b$a, b$b, b$x, k) * I
  scA <- pmax(abs(ndA), 1e-3 * pmin(I, 1 - I) / sqrt(pmax(b$a, 1)))
  scB <- pmax(abs(ndB), 1e-3 * pmin(I, 1 - I) / sqrt(pmax(b$b, 1)))
  expect_lt(max(abs(as.numeric(dI[[1]]) - ndA) / scA), 5e-6)   # measured 2.3e-7
  expect_lt(max(abs(as.numeric(dI[[2]]) - ndB) / scB), 5e-6)   # measured 3.4e-7
})

test_that("a fraction that does not converge gives NaN and a warning, never the unconverged value", {
  old <- .Call(C_lumos_special_max_steps, 30L)
  on.exit(.Call(C_lumos_special_max_steps, old), add = TRUE)
  expect_gt(old, 1e6)
  # a = 2 needs fewer than 30 steps, a = 1e6 at its mode about 570
  expect_warning(v <- t_gammainc(f64(c(2, 1e6)), f64(c(1, 1e6))),
                 "did not converge in 30 steps for 1 element \\(first: t_gammainc\\(a = 1e\\+06, x = 1000000\\)\\): NaN returned")
  expect_equal(is.nan(as.numeric(v)), c(FALSE, TRUE))
  expect_equal(as.numeric(v)[1], pgamma(1, 2), tolerance = 1e-14)
  expect_warning(v <- t_gammaincc(f64(1e6), f64(1e6 + 5)), "t_gammaincc\\(a = 1e\\+06")
  expect_true(is.nan(as.numeric(v)))
  expect_warning(v <- t_betainc(f64(c(1e6, 1e6, 2)), f64(c(1e6, 1e6, 3)), f64(c(0.5, 0.5001, 0.4))),
                 "for 2 elements \\(first: t_betainc\\(a = 1e\\+06, b = 1e\\+06, x = 0.5")
  expect_equal(is.nan(as.numeric(v)), c(TRUE, TRUE, FALSE))
  # the gradient of such an element is NaN too, with the warning
  A <- f64(1e6, TRUE)
  expect_warning(y <- t_gammainc(A, f64(1e6)), "did not converge")
  # torch's own backward pass is not a lumos call: the warning comes with the next lumos call
  gr <- torch::autograd_grad(y, A)[[1]]
  expect_true(is.nan(as.numeric(gr)))
  expect_warning(t_gammainc(f64(2), f64(1)), "did not converge in 30 steps for 1 element \\(first: t_gammainc\\(a = 1e\\+06")
  # one warning, and none left over for the call after it
  expect_no_warning(t_gammainc(f64(2), f64(1)))
  .Call(C_lumos_special_max_steps, old)
  expect_no_warning(v <- t_gammainc(f64(1e6), f64(1e6)))
  expect_equal(as.numeric(v), pgamma(1e6, 1e6), tolerance = 1e-13)
})

test_that("tensors that are not on the CPU stop with an error that says so", {
  msg <- function(fn, arg, dev) paste0(fn, " currently support CPU float64 tensors only.*argument `", arg, "` is on device '", dev)
  xm <- torch::torch_tensor(c(0.2, 0.5), device = "meta")
  expect_error(t_betainc(2, 3, xm), msg("t_betainc\\(\\) and t_stdtr\\(\\)", "x", "meta"))
  expect_error(t_betainc(xm, 3, 0.5), msg("t_betainc\\(\\) and t_stdtr\\(\\)", "a", "meta"))
  expect_error(t_betainc(2, xm, 0.5), msg("t_betainc\\(\\) and t_stdtr\\(\\)", "b", "meta"))
  expect_error(t_gammainc(xm, 1), msg("t_gammainc\\(\\) and t_gammaincc\\(\\)", "a", "meta"))
  expect_error(t_gammaincc(2, xm), msg("t_gammainc\\(\\) and t_gammaincc\\(\\)", "x", "meta"))
  expect_error(t_stdtr(3, xm), msg("t_betainc\\(\\) and t_stdtr\\(\\)", "t", "meta"))
  expect_error(t_stdtr(xm, 1), msg("t_betainc\\(\\) and t_stdtr\\(\\)", "df", "meta"))
  # CPU float32 is computed in float64 and returned as float32
  x32 <- torch::torch_tensor(c(0.25, 0.5), dtype = torch::torch_float32())
  a32 <- torch::torch_tensor(2, dtype = torch::torch_float32())
  v <- t_betainc(a32, a32, x32)
  expect_true(v$dtype == torch::torch_float32())
  expect_equal(as.numeric(v), pbeta(c(0.25, 0.5), 2, 2), tolerance = 1e-7)
})

test_that("MPS tensors stop with the same error", {
  skip_if_not(torch::backends_mps_is_available(), "no MPS device")
  xm <- torch::torch_tensor(c(0.2, 0.5), dtype = torch::torch_float32(), device = "mps")
  expect_error(t_betainc(2, 3, xm), "currently support CPU float64 tensors only.*argument `x` is on device 'mps:0'.*\\$cpu\\(\\)")
  expect_error(t_gammainc(xm, 1), "currently support CPU float64 tensors only.*argument `a` is on device 'mps:0'")
  expect_error(t_gammaincc(2, xm), "currently support CPU float64 tensors only.*argument `x` is on device 'mps:0'")
  expect_error(t_stdtr(3, xm), "currently support CPU float64 tensors only.*argument `t` is on device 'mps")
  expect_error(t_stdtr(xm, 1), "currently support CPU float64 tensors only.*argument `df` is on device 'mps")
  am <- torch::torch_tensor(2, dtype = torch::torch_float32(), device = "mps", requires_grad = TRUE)
  expect_error(t_betainc(am, 3, 0.5), "argument `a` is on device 'mps:0'")
})
