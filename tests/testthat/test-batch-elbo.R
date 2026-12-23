f64 <- function(x, ...) torch::torch_tensor(x, dtype = torch::torch_float64(), ...)$clone()
num <- function(x) as.numeric(x$cpu())
fd1 <- function(f, x, h = 1e-5) (f(x + h) - f(x - h)) / (2 * h)

test_that("lumos_eval_batch matches sequential eval for d >= 1 (with and without psi), fixed masks, bounds, and d = 0", {
  skip_if_no_torch()
  testthat::skip_if_not(lumos_ad_available(), "lumos built without the function transforms")
  set.seed(71)
  n <- 40L
  J <- 4L
  y <- f64(matrix(rbinom(n * J, 1L, 0.5), n, J))

  # 1. d = 1, no psi (lumos_fit + engine, parallel C++ threads = 2)
  mod <- list(
    d = 1L, points = 9L,
    data = list(y = y),
    par = list(b = f64(rep(0, J))),
    lower = rep(-5, J), upper = rep(5, J),
    lj = function(par, u, dat) {
      v <- u$squeeze(3L)
      eta <- v$unsqueeze(3L) - par$b$view(c(1L, 1L, J))
      (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) -
        0.5 * v$pow(2) - 0.5 * log(2 * pi)
    },
    prior = function(par) par$b$pow(2)$sum() * 0.5
  )
  fit <- lumos_setup(mod) |> lumos_fit(se = FALSE, threads = 1L)
  x_hat <- lumos_pack(fit$par)
  P_mat <- rbind(
    x_hat,
    x_hat + 0.1,
    x_hat - 0.15,
    x_hat + c(0.2, -0.1, 0.05, -0.2),
    c(10, 0, 0, 0),       # OOB (> upper = 5)
    c(NA, 0, 0, 0)        # non-finite
  )
  bt_par <- lumos_eval_batch(fit, P_mat, grad = TRUE, threads = 2L)
  expect_true(bt_par$parallel)
  expect_identical(bt_par$ok, c(TRUE, TRUE, TRUE, TRUE, FALSE, FALSE))
  expect_true(all(is.na(bt_par$f[5:6])))
  for (s in 1:4) {
    r_seq <- fit$engine$eval(lumos_unpack(P_mat[s, ], fit$par), grad = TRUE)
    expect_equal(bt_par$f[s], r_seq$f, tolerance = 1e-12)
    expect_equal(bt_par$g[s, ], r_seq$g, tolerance = 1e-12)
  }
  bt_f <- lumos_eval_batch(fit, P_mat[1:4, , drop = FALSE], grad = FALSE, threads = 2L)
  expect_null(bt_f$g)
  expect_equal(bt_f$f, bt_par$f[1:4], tolerance = 1e-12)

  # 2. Fixed-parameter lumos_fit: free-column par_mat AND single-free-parameter lumos_profile via batch
  fit_fx <- lumos_setup(mod) |> lumos_fit(se = FALSE, threads = 2L, fixed = list(b = c(NA, 0, 0, 0)))
  z_free <- matrix(c(-0.5, 0.0, 0.5), ncol = 1L)
  bt_fx <- lumos_eval_batch(fit_fx, z_free, grad = TRUE, threads = 2L)
  expect_true(all(bt_fx$ok))
  expect_identical(ncol(bt_fx$g), 1L)
  prof <- lumos_profile(fit_fx, "b", index = 1L, grid = c(-0.5, 0.0, 0.5), threads = 2L)
  expect_equal(prof$table$value, bt_fx$f, tolerance = 1e-12)

  # 3. d = 1 + psi Laplace: lumos_eval_batch + um_psi_se multi-threaded vs single-threaded
  mod_psi <- list(
    d = 1L, points = 9L, psi = "b",
    data = list(y = y),
    par = list(mu = f64(0), lsb = f64(-0.2), b = f64(rep(0, J))),
    lj = function(par, u, dat) {
      v <- u$squeeze(3L)
      eta <- par$mu + v$unsqueeze(3L) - par$b$view(c(1L, 1L, J))
      (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) -
        0.5 * v$pow(2) - 0.5 * log(2 * pi)
    },
    prior = function(par) {
      (par$b / par$lsb$exp())$pow(2)$sum() * 0.5 + par$lsb * J + par$mu$pow(2)$sum() * 0.5 + par$lsb$pow(2)$sum() * 0.5
    }
  )
  fit_psi <- lumos_setup(mod_psi) |> lumos_fit(se = FALSE, threads = 1L)
  th_hat <- lumos_pack(fit_psi$par[c("mu", "lsb")])
  P_psi <- rbind(th_hat, th_hat + c(0.1, 0), th_hat + c(0, 0.1), th_hat - c(0.05, 0.05))
  bt_psi <- lumos_eval_batch(fit_psi, P_psi, grad = TRUE, threads = 2L)
  expect_true(bt_psi$parallel)
  expect_true(all(bt_psi$ok))
  expect_identical(dim(bt_psi$psi), c(4L, J))
  for (s in 1:4) {
    cur <- fit_psi$par
    cur[c("mu", "lsb")] <- lumos_unpack(P_psi[s, ], fit_psi$par[c("mu", "lsb")])
    r_seq <- fit_psi$engine$eval(cur, grad = TRUE)
    expect_equal(bt_psi$f[s], r_seq$f, tolerance = 1e-10)
    expect_equal(bt_psi$g[s, ], r_seq$g, tolerance = 1e-10)
    expect_equal(bt_psi$psi[s, ], lumos_pack(r_seq$par["b"]), tolerance = 1e-10)
  }

  se1_fwd <- lumos:::um_psi_se(fit_psi$engine, fit_psi$par, c("mu", "lsb"), "b", side = "forward", threads = 1L)
  se2_fwd <- lumos:::um_psi_se(fit_psi$engine, fit_psi$par, c("mu", "lsb"), "b", side = "forward", threads = 2L)
  expect_equal(se2_fwd$vcov, se1_fwd$vcov, tolerance = 1e-10)

  se1_cen <- lumos:::um_psi_se(fit_psi$engine, fit_psi$par, c("mu", "lsb"), "b", side = "central", threads = 1L)
  se2_cen <- lumos:::um_psi_se(fit_psi$engine, fit_psi$par, c("mu", "lsb"), "b", side = "central", threads = 2L)
  expect_equal(se2_cen$vcov, se1_cen$vcov, tolerance = 1e-10)

  # 4. d = 0 R engine fallback
  eng0 <- lumos:::um_engine_d0(prior = function(p) 0.5 * (p$a - 1)$pow(2)$sum() + (p$b + 2)$pow(2)$sum())
  bt0 <- lumos_eval_batch(eng0, rbind(c(1, -2), c(2, -1)), grad = TRUE, threads = 2L, par = list(a = f64(0), b = f64(0)))
  expect_false(bt0$parallel)
  expect_true(all(bt0$ok))
  expect_equal(bt0$f, c(0, 1.5), tolerance = 1e-12)
  expect_equal(bt0$g, rbind(c(0, 0), c(1, 2)), tolerance = 1e-12)
})

test_that("ELBO (K = 1, M > 1): rows_hess and fixed_hess work for outer p and psi (C++ & R) with exact 3rd-order derivatives", {
  skip_if_no_torch()
  testthat::skip_if_not(lumos_ad_available(), "lumos built without the function transforms")
  set.seed(72)
  n <- 36L
  J <- 4L
  M <- 6L
  y <- f64(matrix(rbinom(n * J, 1L, 0.5), n, J))
  nd <- lumos_nodes(1L, "elbo", points = M, seed = 1L)
  zq <- nd$z$reshape(c(nd$M * nd$K, 1L))$t()$contiguous()
  lw <- nd$logw$reshape(-1L)

  lj_p <- function(p, psi, u, y_dat) {
    v <- u$squeeze(3L)$t()                           # [n, Q]
    eta <- p[1:J]$exp()$view(c(1L, 1L, J)) * v$unsqueeze(3L) - p[(J + 1):(2 * J)]$view(c(1L, 1L, J))
    (y_dat$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) -
      0.5 * v$pow(2) - 0.5 * log(2 * pi)
  }
  p0 <- f64(c(rep(0.1, J), seq(-0.4, 0.4, length.out = J)))
  f_elbo <- lumos_unit_marginal_data(lj_p, list(y), zq, lw, p0 * 0, chunk = 18L, wm = nd$wm)
  r_fix <- f_elbo("hess_fixed", p0)
  used <- num(r_fix[[2L]])
  expect_equal(used[1L], used[2L])                   # all chunks use rows_hess for M > 1 ELBO!
  expect_identical(lumos:::lumos_unit_marginal_rows_why(f_elbo, 0L), character(0))
  Hf <- matrix(num(r_fix[[1L]]), 2L * J)
  expect_equal(Hf, t(Hf), tolerance = 1e-12)

  # Direct R verification of fixed-node ELBO Hessian: zero covariance term, linear weighted sum
  lj_r <- function(par, u, dat) {
    v <- u$squeeze(3L)
    eta <- par$la$exp()$view(c(1L, 1L, J)) * v$unsqueeze(3L) - par$b$view(c(1L, 1L, J))
    (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) -
      0.5 * v$pow(2) - 0.5 * log(2 * pi)
  }
  par_r <- list(la = p0[1:J], b = p0[(J + 1):(2 * J)])
  eng_r <- lumos:::um_engine(lj_r, list(y = y), n, 1L, nd, chunk = n)
  psi_r_fix <- lumos:::um_psi(eng_r, c("la", "b"), hess = "fixed")
  Hr_fix <- as.matrix(psi_r_fix$gh(par_r)$H$cpu())
  expect_equal(Hf, Hr_fix, tolerance = 1e-10)

  # ELBO + psi: C++ rows = "fixed" matches R um_psi(hess = "fixed") AND 3rd-order outer matches FD
  lj_psi <- function(p, psi, u, y_dat) {
    v <- u$squeeze(3L)$t()
    eta <- p[1L] + v$unsqueeze(3L) - psi$view(c(1L, 1L, J))
    (y_dat$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) -
      0.5 * v$pow(2) - 0.5 * log(2 * pi)
  }
  psi0 <- f64(c(-0.4, -0.1, 0.2, 0.5))
  f_psi_fix <- lumos_unit_marginal_data(lj_psi, list(y), zq, lw, f64(0), psi0 * 0, chunk = n, wm = nd$wm, rows = "fixed")
  f_psi_def <- lumos_unit_marginal_data(lj_psi, list(y), zq, lw, f64(0), psi0 * 0, chunk = n, wm = nd$wm, rows = TRUE)
  H_cpp_fix <- matrix(num(f_psi_fix("fgh", f64(0.2), psi0)[[3L]]), J)
  expect_identical(lumos:::lumos_unit_marginal_rows_why(f_psi_fix, 1L), character(0))

  # Compare against R um_psi(hess = "fixed")
  lj_psi_r <- function(par, u, dat) {
    v <- u$squeeze(3L)
    eta <- par$mu + v$unsqueeze(3L) - par$b$view(c(1L, 1L, J))
    (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) -
      0.5 * v$pow(2) - 0.5 * log(2 * pi)
  }
  eng_pr <- lumos:::um_engine(lj_psi_r, list(y = y), n, 1L, nd, chunk = n)
  H_r_fix <- as.matrix(lumos:::um_psi(eng_pr, "b", hess = "fixed")$gh(list(mu = f64(0.2), b = psi0))$H$cpu())
  expect_equal(H_cpp_fix, H_r_fix, tolerance = 1e-10)

  # 3rd-order outer derivatives under ELBO rows = "fixed" match central FD
  M_wt <- f64(diag(J) * 0.25 + 0.04)
  g_fn <- function(pv, sv) {
    sum(num(M_wt) * num(f_psi_fix("fgh", f64(pv), f64(sv))[[3L]])) / 2 + num(f_psi_fix("f", f64(pv), f64(sv))[[1L]])
  }
  o <- lapply(f_psi_fix("outer", f64(0.2), psi0, M_wt), num)
  expect_equal(o[[1L]], fd1(\(v) g_fn(v, num(psi0)), 0.2), tolerance = 1e-6)
  for (k in c(1L, J)) {
    expect_equal(o[[2L]][k], fd1(\(v) g_fn(0.2, replace(num(psi0), k, v)), num(psi0)[k]), tolerance = 1e-6)
  }

  # Default rows = TRUE safely checks against moving-node general(2) and records rows_why if off
  invisible(f_psi_def("fgh", f64(0.2), psi0))
  expect_true(length(lumos:::lumos_unit_marginal_rows_why(f_psi_def, 1L)) >= 1L)

  # End-to-end lumos_fit with objective = "elbo", M = 6, psi = "b", hessian = "fixed"
  mod_elbo <- list(
    d = 1L, psi = "b", data = list(y = y),
    par = list(mu = f64(0), lsb = f64(-0.3), b = f64(rep(0, J))),
    lj = lj_psi_r,
    prior = function(par) (par$b / par$lsb$exp())$pow(2)$sum() * 0.5 + par$lsb * J + par$mu$pow(2)$sum() * 0.5 + par$lsb$pow(2)$sum() * 0.5
  )
  fit_elbo <- expect_warning(
    lumos_setup(mod_elbo, embedding = "solved", objective = "elbo", points = M, hessian = "fixed") |>
      lumos_fit(se = TRUE, threads = 1L),
    "no sandwich correction yet"
  )
  expect_true(all(is.finite(fit_elbo$se)))
  expect_null(fit_elbo$records$psi_rows_why)
})

test_that("Multi-set IWAE (M > 1, K > 1): rows_hess and fixed_hess match R exact fixed-node IWAE Hessian", {
  skip_if_no_torch()
  testthat::skip_if_not(lumos_ad_available(), "lumos built without the function transforms")
  set.seed(73)
  n <- 30L
  J <- 4L
  M <- 3L
  K <- 8L
  y <- f64(matrix(rbinom(n * J, 1L, 0.5), n, J))
  nd <- lumos_nodes(1L, "iwae", K = K, M = M, seed = 2L)
  zq <- nd$z$reshape(c(M * K, 1L))$t()$contiguous()
  lw <- nd$logw$reshape(-1L)

  lj_cpp <- function(p, psi, u, y_dat) {
    v <- u$squeeze(3L)$t()
    eta <- p[1L] + v$unsqueeze(3L) - psi$view(c(1L, 1L, J))
    (y_dat$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) -
      0.5 * v$pow(2) - 0.5 * log(2 * pi)
  }
  lj_r <- function(par, u, dat) {
    v <- u$squeeze(3L)
    eta <- par$mu + v$unsqueeze(3L) - par$b$view(c(1L, 1L, J))
    (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) -
      0.5 * v$pow(2) - 0.5 * log(2 * pi)
  }
  psi0 <- f64(c(-0.3, 0.1, 0.4, -0.2))
  f_iw <- lumos_unit_marginal_data(lj_cpp, list(y), zq, lw, f64(0), psi0 * 0, chunk = n, wm = nd$wm, rows = "fixed")
  H_cpp <- matrix(num(f_iw("fgh", f64(0.15), psi0)[[3L]]), J)
  expect_identical(lumos:::lumos_unit_marginal_rows_why(f_iw, 1L), character(0))

  eng_r <- lumos:::um_engine(lj_r, list(y = y), n, 1L, nd, chunk = n)
  H_r <- as.matrix(lumos:::um_psi(eng_r, "b", hess = "fixed")$gh(list(mu = f64(0.15), b = psi0))$H$cpu())
  expect_equal(H_cpp, H_r, tolerance = 1e-10)

  # Outer hess_fixed on multi-set IWAE
  lj_p <- function(p, psi, u, y_dat) {
    v <- u$squeeze(3L)$t()
    eta <- v$unsqueeze(3L) - p$view(c(1L, 1L, J))
    (y_dat$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) -
      0.5 * v$pow(2) - 0.5 * log(2 * pi)
  }
  f_iwp <- lumos_unit_marginal_data(lj_p, list(y), zq, lw, psi0 * 0, chunk = n, wm = nd$wm)
  r_fix <- f_iwp("hess_fixed", psi0)
  expect_equal(num(r_fix[[2L]])[1L], num(r_fix[[2L]])[2L])

  # 3rd-order outer derivatives on multi-set IWAE match central FD
  M_wt <- f64(diag(J) * 0.2 + 0.03)
  g_fn <- function(pv, sv) {
    sum(num(M_wt) * num(f_iw("fgh", f64(pv), f64(sv))[[3L]])) / 2 + num(f_iw("f", f64(pv), f64(sv))[[1L]])
  }
  o <- lapply(f_iw("outer", f64(0.15), psi0, M_wt), num)
  expect_equal(o[[1L]], fd1(\(v) g_fn(v, num(psi0)), 0.15), tolerance = 1e-6)
  expect_equal(o[[2L]][2L], fd1(\(v) g_fn(0.15, replace(num(psi0), 2L, v)), num(psi0)[2L]), tolerance = 1e-6)
})
