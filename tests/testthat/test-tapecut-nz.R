f64 <- function(x, ...) torch::torch_tensor(x, dtype = torch::torch_float64(), ...)$clone()
num <- function(x) as.numeric(x$cpu())
fd1 <- function(f, x, h = 1e-5) (f(x + h) - f(x - h)) / (2 * h)

test_that("TapeCut matmul (u @ A + d): MIRT loadings + intercepts use rows_hess for p and psi, matching exact & FD", {
  skip_if_no_torch()
  testthat::skip_if_not(lumos_ad_available(), "lumos built without the function transforms")
  set.seed(41)
  n <- 48L
  D <- 2L
  J <- 5L
  y <- f64(matrix(rbinom(n * J, 1L, 0.5), n, J))
  nd <- lumos_nodes(D, "mml", points = 7L)
  z <- nd$z$reshape(c(nd$K, D))$t()$contiguous()   # [D, Q]
  lw <- nd$logw$reshape(-1L)                        # [Q]

  # 1. ip = 0 (outer p = [A (D x J), d (J)]): u [n, Q, D] @ A [D, J] + d [J]
  lj_p <- function(p, psi, u, y_dat) {
    u_nqd <- u$permute(c(2L, 1L, 3L))               # [n, Q, D]
    A <- p[1:(D * J)]$view(c(D, J))
    d_int <- p[(D * J + 1):(D * J + J)]
    eta <- torch::torch_matmul(u_nqd, A) + d_int    # [n, Q, J]
    (y_dat$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) -
      0.5 * u_nqd$pow(2)$sum(dim = 3L) - 0.5 * D * log(2 * pi)
  }
  p0 <- f64(c(rnorm(D * J, 0.5, 0.3), rnorm(J, 0, 0.4)))
  f_p <- lumos_unit_marginal_data(lj_p, list(y), z, lw, p0 * 0, chunk = 24L)
  r_fix <- f_p("hess_fixed", p0)
  Hf <- num(r_fix[[1L]])
  used <- num(r_fix[[2L]])
  H_ex <- num(f_p("hess", p0)[[1L]])
  expect_equal(used[1L], used[2L])                  # every chunk used rows_hess via matmul TapeCut
  expect_identical(lumos:::lumos_unit_marginal_rows_why(f_p, 0L), character(0))
  expect_equal(Hf, H_ex, tolerance = 5e-2)
  expect_gt(max(abs(Hf - H_ex)), 0)                 # fixed-node rows route, not general fallback
  P <- D * J + J
  expect_equal(matrix(Hf, P), t(matrix(Hf, P)), tolerance = 1e-12)

  # 2. ip = 1 (psi = [A (D x J), d (J)], mixed shapes [n, Q, D, J] and [n, Q, J]): fgh + 3rd-order outer vs FD
  lj_psi <- function(p, psi, u, y_dat) {
    u_nqd <- u$permute(c(2L, 1L, 3L))               # [n, Q, D]
    A <- psi[1:(D * J)]$view(c(D, J))
    d_int <- psi[(D * J + 1):(D * J + J)]
    eta <- torch::torch_matmul(u_nqd, A) + d_int + p[1L]
    (y_dat$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) -
      0.5 * u_nqd$pow(2)$sum(dim = 3L) - 0.5 * D * log(2 * pi)
  }
  psi0 <- p0
  a_psi <- lumos_unit_marginal_data(lj_psi, list(y), z, lw, f64(0), psi0 * 0, chunk = 48L, rows = TRUE)
  b_psi <- lumos_unit_marginal_data(lj_psi, list(y), z, lw, f64(0), psi0 * 0, chunk = 48L, rows = FALSE)
  Ha <- num(a_psi("fgh", f64(0.1), psi0)[[3L]])
  Hb <- num(b_psi("fgh", f64(0.1), psi0)[[3L]])
  expect_identical(lumos:::lumos_unit_marginal_rows_why(a_psi, 1L), character(0))
  expect_equal(Ha, Hb, tolerance = 5e-2)
  expect_gt(max(abs(Ha - Hb)), 0)
  M <- f64(diag(P) * 0.2 + 0.03)
  g_fn <- function(pv, sv) {
    sum(num(M) * num(a_psi("fgh", f64(pv), f64(sv))[[3L]])) / 2 + num(a_psi("f", f64(pv), f64(sv))[[1L]])
  }
  o <- lapply(a_psi("outer", f64(0.1), psi0, M), num)
  expect_equal(o[[1L]], fd1(\(v) g_fn(v, num(psi0)), 0.1), tolerance = 1e-6)
  for (k in c(1L, D * J, P)) {
    expect_equal(o[[2L]][k], fd1(\(v) g_fn(0.1, replace(num(psi0), k, v)), num(psi0)[k]), tolerance = 1e-6)
  }
})

test_that("TapeCut matmul left-cut (A @ u_T) and bmm stay on rows_hess", {
  skip_if_no_torch()
  testthat::skip_if_not(lumos_ad_available(), "lumos built without the function transforms")
  set.seed(42)
  n <- 36L
  D <- 2L
  J <- 4L
  y <- f64(matrix(rbinom(n * J, 1L, 0.5), n, J))
  nd <- lumos_nodes(D, "mml", points = 7L)
  z <- nd$z$reshape(c(nd$K, D))$t()$contiguous()
  lw <- nd$logw$reshape(-1L)

  # Left-cut: A [J, D] @ u_T [n, D, Q] -> [n, J, Q]
  lj_left <- function(p, psi, u, y_dat) {
    u_ndq <- u$permute(c(2L, 3L, 1L))               # [n, D, Q]
    A <- p[1:(J * D)]$view(c(J, D))
    eta <- torch::torch_matmul(A, u_ndq)$permute(c(1L, 3L, 2L))  # [n, Q, J]
    (y_dat$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) -
      0.5 * u_ndq$pow(2)$sum(dim = 2L) - 0.5 * D * log(2 * pi)
  }
  p0 <- f64(rnorm(J * D, 0.4, 0.3))
  f_l <- lumos_unit_marginal_data(lj_left, list(y), z, lw, p0 * 0, chunk = 36L)
  r_l <- f_l("hess_fixed", p0)
  expect_equal(num(r_l[[2L]])[1L], num(r_l[[2L]])[2L])
  expect_equal(num(r_l[[1L]]), num(f_l("hess", p0)[[1L]]), tolerance = 5e-2)

  # bmm: u [n, Q, D] bmm A_b [n, D, J] -> [n, Q, J] (keep batch dim n dynamic via data tensor)
  lj_bmm <- function(p, psi, u, y_dat) {
    u_nqd <- u$permute(c(2L, 1L, 3L))
    A <- p[1:(D * J)]$view(c(1L, D, J)) + y_dat$narrow(2L, 1L, 1L)$unsqueeze(3L) * 0
    eta <- torch::torch_bmm(u_nqd, A)
    (y_dat$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) -
      0.5 * u_nqd$pow(2)$sum(dim = 3L) - 0.5 * D * log(2 * pi)
  }
  f_b <- lumos_unit_marginal_data(lj_bmm, list(y), z, lw, p0 * 0, chunk = 36L)
  r_b <- f_b("hess_fixed", p0)
  expect_equal(num(r_b[[2L]])[1L], num(r_b[[2L]])[2L])
  expect_equal(num(r_b[[1L]]), num(f_b("hess", p0)[[1L]]), tolerance = 5e-2)
})

test_that("TapeCut fallback reports diagnostic rows_why through engine and lumos_fit records", {
  skip_if_no_torch()
  testthat::skip_if_not(lumos_ad_available(), "lumos built without the function transforms")
  set.seed(43)
  n <- 30L
  J <- 3L
  y <- f64(matrix(rbinom(n * J, 1L, 0.5), n, J))
  # Deliberately use torch_atan2(u, p) — an unsupported binary op for TapeCut
  mod <- list(
    d = 1L,
    points = 9L,
    data = list(y = y),
    par = list(b = f64(rep(0.2, J))),
    lj = function(par, u, dat) {
      v <- u$squeeze(3L)                            # [n, Q]
      eta <- torch::torch_atan2(v$unsqueeze(3L), par$b$exp()$view(c(1L, 1L, J)))
      (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) -
        0.5 * v$pow(2) - 0.5 * log(2 * pi)
    }
  )
  fit <- lumos_setup(mod, hessian = "fixed") |> lumos_fit(se = TRUE, threads = 1L)
  expect_identical(fit$records$hessian, "exact")
  expect_true(length(fit$records$hessian_why) >= 1L)
  expect_true(any(grepl("atan2", fit$records$hessian_why, fixed = TRUE)))
})

test_that("d = 0 + psi static nz_pattern hint skips dense H probe and falls back safely when incomplete", {
  skip_if_no_torch()
  testthat::skip_if_not(lumos_ad_available(), "lumos built without the function transforms")
  set.seed(44)
  G <- 25L
  J <- 6L
  N <- 180L
  s_idx <- sample.int(G, N, replace = TRUE)
  j_idx <- sample.int(J, N, replace = TRUE)
  u_true <- rnorm(G, 0, 0.6)
  b_true <- rnorm(J, 0, 0.5)
  y <- rpois(N, exp(0.2 + u_true[s_idx] + b_true[j_idx]))
  yt <- f64(y)
  st <- torch::torch_tensor(s_idx, dtype = torch::torch_long())
  jt <- torch::torch_tensor(j_idx, dtype = torch::torch_long())

  prior <- function(p) {
    eta <- p$mu + p$u[st] + p$b[jt]
    -(yt * eta - eta$exp())$sum() +
      0.5 * (p$u / p$lsu$exp())$pow(2)$sum() + G * p$lsu +
      0.5 * (p$b / p$lsb$exp())$pow(2)$sum() + J * p$lsb +
      0.5 * p$mu$pow(2)$sum()
  }
  par <- list(mu = f64(0.1), lsu = f64(-0.4), lsb = f64(-0.5), u = f64(rep(0, G)), b = f64(rep(0, J)))
  q <- G + J

  # Exact crossed sparsity pattern: compact triplet list(q, i, j) and logical matrix
  pairs <- unique(cbind(s_idx, G + j_idx))
  nz_trip <- list(q = q, i = as.integer(pairs[, 1L]), j = as.integer(pairs[, 2L]))
  nz_mat <- matrix(FALSE, q, q)
  nz_mat[pairs] <- TRUE
  nz_mat[pairs[, 2:1]] <- TRUE
  diag(nz_mat) <- TRUE

  # Reference: dense (no colouring)
  old_nc <- Sys.getenv("LUMOS_NO_COLOUR")
  on.exit(Sys.setenv(LUMOS_NO_COLOUR = old_nc), add = TRUE)
  Sys.setenv(LUMOS_NO_COLOUR = "1")
  ref <- lumos:::um_psi(lumos:::um_engine_d0(prior = prior), c("u", "b"))$eval(par)
  Sys.setenv(LUMOS_NO_COLOUR = "")

  # 1. Compact triplet hint: 0 dense probes, source == "hint", exact match
  eng_trip <- lumos:::um_engine_d0(prior = prior, nz_pattern = nz_trip)
  r_trip <- lumos:::um_psi(eng_trip, c("u", "b"))$eval(par)
  ci_trip <- eng_trip$colour_info()
  expect_true(ci_trip$used)
  expect_identical(ci_trip$source, "hint")
  expect_identical(ci_trip$n_dense_probe, 0L)
  expect_equal(c(r_trip$f, r_trip$g), c(ref$f, ref$g), tolerance = 1e-10)

  # 2. Logical matrix hint via lumos_setup + lumos_fit
  mod <- list(d = 0L, psi = c("u", "b"), par = par, data = list(), prior = prior)
  fit_hint <- lumos_setup(mod, nz_pattern = nz_mat) |> lumos_fit(se = FALSE, threads = 1L)
  expect_true(isTRUE(fit_hint$records$psi_colour$used))
  expect_identical(fit_hint$records$psi_colour$source, "hint")
  expect_identical(fit_hint$records$psi_colour$n_dense_probe, 0L)

  # 3. Deliberately incomplete hint (diagonal only, missing u-b edges): caught by HVP check -> safe dense fallback
  nz_bad <- list(q = q, i = integer(0), j = integer(0))
  eng_bad <- lumos:::um_engine_d0(prior = prior, nz_pattern = nz_bad)
  r_bad <- lumos:::um_psi(eng_bad, c("u", "b"))$eval(par)
  ci_bad <- eng_bad$colour_info()
  expect_true(ci_bad$used)
  expect_identical(ci_bad$source, "dense")
  expect_gte(ci_bad$n_dense_probe, 1L)
  expect_equal(c(r_bad$f, r_bad$g), c(ref$f, ref$g), tolerance = 1e-10)
})
