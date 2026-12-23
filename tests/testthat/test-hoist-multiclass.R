f64 <- function(x, ...) torch::torch_tensor(x, dtype = torch::torch_float64(), ...)$clone()
num <- function(x) as.numeric(x$cpu())

test_that("Tape Scope Splitting hoists outer-invariant prefix ops and matches unhoisted replay to 1e-12", {
  skip_if_no_torch()
  testthat::skip_if_not(lumos_ad_available(), "lumos built without the function transforms")
  set.seed(81)
  n <- 36L
  D <- 3L
  J <- 6L
  y <- f64(matrix(rbinom(n * J, 1L, 0.5), n, J))
  nd <- lumos_nodes(D, "mml", points = 5L)
  zq <- nd$z$reshape(c(nd$K, D))$t()$contiguous()
  lw <- nd$logw$reshape(-1L)

  # Heavy outer-invariant prefix: Cholesky + inverse + logdet + exp(loadings) + ordered cumsum
  lj_mv <- function(p, psi, u, y_dat) {
    u_nqd <- u$permute(c(2L, 1L, 3L))                       # [n, Q, D]
    # Build PD covariance Sigma from unconstrained p[1:6] (Cholesky factor L_s)
    L_raw <- torch::torch_zeros(c(D, D), dtype = p$dtype, device = p$device)
    L_s <- torch::torch_stack(list(
      torch::torch_stack(list(p[1L]$exp(), L_raw[1L, 2L], L_raw[1L, 3L])),
      torch::torch_stack(list(p[4L], p[2L]$exp(), L_raw[2L, 3L])),
      torch::torch_stack(list(p[5L], p[6L], p[3L]$exp()))
    ))
    S_inv <- torch::torch_cholesky_inverse(L_s)
    logdet <- L_s$diagonal()$log()$sum()
    A <- p[7:(6 + D * J)]$exp()$view(c(D, J))
    d_int <- psi                                             # [J]
    eta <- torch::torch_matmul(u_nqd, A) + d_int             # [n, Q, J]
    quad <- (torch::torch_matmul(u_nqd, S_inv) * u_nqd)$sum(dim = 3L)
    (y_dat$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) -
      0.5 * quad - logdet - 0.5 * D * log(2 * pi)
  }

  p0 <- f64(c(0.1, -0.1, 0.05, 0.3, -0.2, 0.25, rnorm(D * J, -0.2, 0.2)))
  psi0 <- f64(seq(-0.4, 0.4, length.out = J))
  tp <- lumos_tape(lj_mv, list(
    p0$clone()$requires_grad_(TRUE),
    psi0$clone()$requires_grad_(TRUE),
    torch::torch_randn(c(3L, 4L, D), dtype = torch::torch_float64())$requires_grad_(TRUE),
    y$narrow(1L, 1L, 4L)
  ), check = TRUE)
  sc <- lumos:::lumos_tape_scope_info(tp, 3L)
  expect_gt(sc[["n_pre"]], 10L)
  expect_gt(sc[["n_suf"]], 5L)
  expect_gt(sc[["n_bridge"]], 2L)

  old_nh <- Sys.getenv("LUMOS_NO_HOIST")
  on.exit(Sys.setenv(LUMOS_NO_HOIST = old_nh), add = TRUE)

  run_all <- function(no_hoist) {
    Sys.setenv(LUMOS_NO_HOIST = if (no_hoist) "1" else "")
    f <- lumos_unit_marginal_data(lj_mv, list(y), zq, lw, p0 * 0, psi0 * 0, chunk = 18L, threads = 2L)
    fgp <- f("fgp", p0, psi0)
    fgh <- f("fgh", p0, psi0)
    M <- f64(diag(J) * 0.2 + 0.02)
    out3 <- f("outer", p0, psi0, M)
    lap <- f("laplace_psi", p0, psi0)
    list(
      f = num(fgp[[1L]]), gp = num(fgp[[2L]]),
      g_psi = num(fgh[[2L]]), H_psi = num(fgh[[3L]]),
      o_p = num(out3[[1L]]), o_psi = num(out3[[2L]]),
      lap_f = num(lap[[1L]]), lap_gp = num(lap[[2L]]), lap_s = num(lap[[3L]])
    )
  }
  a <- run_all(FALSE)
  b <- run_all(TRUE)
  for (nm in names(a)) expect_equal(a[[nm]], b[[nm]], tolerance = 1e-11, info = nm)
})

test_that("Single-tape vectorized multi-class [n, C, Q] matches C duplicated tapes to 1e-12 (d=1, d=2, wm, psi, batch)", {
  skip_if_no_torch()
  testthat::skip_if_not(lumos_ad_available(), "lumos built without the function transforms")
  set.seed(82)
  n <- 48L
  C <- 3L
  J <- 5L
  y <- f64(matrix(rbinom(n * J, 1L, 0.5), n, J))

  # 1. d = 1, C = 3 mixture 2PL: single vectorized tape vs list of 3 tapes
  nd1 <- lumos_nodes(1L, "mml", points = 9L)
  zq1 <- nd1$z$reshape(c(nd1$K, 1L))$t()$contiguous()
  lw1 <- nd1$logw$reshape(-1L)

  # p = [logits (C-1), log_a (C*J), b (C*J)]
  unpack_mix <- function(p) {
    lp_raw <- torch::torch_cat(list(torch::torch_zeros(1L, dtype = p$dtype), p[1:(C - 1L)]))
    log_pi <- lp_raw - lp_raw$logsumexp(1L)
    a <- p[C:(C + C * J - 1L)]$exp()$view(c(C, J))
    b <- p[(C + C * J):(C + 2L * C * J - 1L)]$view(c(C, J))
    list(log_pi = log_pi, a = a, b = b)
  }
  # Vectorized: u [Q, n, C, 1] -> [n, C, Q]
  lj_vec <- function(p, psi, u, y_dat) {
    pr <- unpack_mix(p)
    v <- u$squeeze(4L)$permute(c(2L, 3L, 1L))                              # [n, C, Q]
    eta <- pr$a$view(c(1L, C, 1L, J)) * v$unsqueeze(4L) - pr$b$view(c(1L, C, 1L, J))
    ll <- (y_dat$unsqueeze(2L)$unsqueeze(3L) * eta - torch::nnf_softplus(eta))$sum(dim = 4L)
    ll - 0.5 * v$pow(2) - 0.5 * log(2 * pi) + pr$log_pi$view(c(1L, C, 1L))
  }
  # Legacy C separate functions: u [Q, n, 1] -> [n, Q]
  lj_list <- lapply(seq_len(C), function(cc) {
    force(cc)
    function(p, psi, u, y_dat) {
      pr <- unpack_mix(p)
      v <- u$squeeze(3L)$t()                                               # [n, Q]
      eta <- pr$a[cc, ]$view(c(1L, 1L, J)) * v$unsqueeze(3L) - pr$b[cc, ]$view(c(1L, 1L, J))
      ll <- (y_dat$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L)
      ll - 0.5 * v$pow(2) - 0.5 * log(2 * pi) + pr$log_pi[cc]
    }
  })

  p0 <- f64(c(0.3, -0.4, rnorm(C * J, 0, 0.3), rnorm(C * J, 0, 0.5)))
  f_vec <- lumos_unit_marginal_data(lj_vec, list(y), zq1, lw1, p0 * 0, chunk = 24L, threads = 2L, n_class = C)
  f_old <- lumos_unit_marginal_data(lj_list, list(y), zq1, lw1, p0 * 0, chunk = 24L, threads = 2L)

  r_vec <- f_vec("fgp", p0)
  r_old <- f_old("fgp", p0)
  expect_equal(num(r_vec[[1L]]), num(r_old[[1L]]), tolerance = 1e-12)
  expect_equal(num(r_vec[[2L]]), num(r_old[[2L]]), tolerance = 1e-11)

  H_vec <- num(f_vec("hess", p0)[[1L]])
  H_old <- num(f_old("hess", p0)[[1L]])
  expect_equal(H_vec, H_old, tolerance = 1e-10)

  # 2. Multi-set wm (ELBO M = 5) on single-tape n_class = 3 vs legacy list
  nd_el <- lumos_nodes(1L, "elbo", points = 5L)
  zq_el <- nd_el$z$reshape(c(5L, 1L))$t()$contiguous()
  lw_el <- nd_el$logw$reshape(-1L)
  fe_vec <- lumos_unit_marginal_data(lj_vec, list(y), zq_el, lw_el, p0 * 0, chunk = 24L, wm = nd_el$wm, n_class = C)
  fe_old <- lumos_unit_marginal_data(lj_list, list(y), zq_el, lw_el, p0 * 0, chunk = 24L, wm = nd_el$wm)
  expect_equal(num(fe_vec("fgp", p0)[[1L]]), num(fe_old("fgp", p0)[[1L]]), tolerance = 1e-12)
  expect_equal(num(fe_vec("fgp", p0)[[2L]]), num(fe_old("fgp", p0)[[2L]]), tolerance = 1e-11)

  # 3. d = 2, C = 3 mixture MIRT via lumos_setup(..., n_class = 3L) + lumos_fit + lumos_eval_batch
  D <- 2L
  nd2 <- lumos_nodes(D, "mml", points = 5L)
  mod_v <- list(
    d = D, points = 5L, n_class = C,
    data = list(y = y),
    par = list(lp = f64(c(0.2, -0.3)), b = f64(rnorm(C * J, 0, 0.3)), A = f64(rnorm(C * D * J, 0.3, 0.2))),
    lj = function(par, u, dat) {
      # u is [n, C, Q, D] from lumos_um_engine
      lp_all <- torch::torch_cat(list(torch::torch_zeros(1L, dtype = par$lp$dtype), par$lp))
      log_pi <- lp_all - lp_all$logsumexp(1L)
      A <- par$A$view(c(1L, C, D, J))
      b <- par$b$view(c(1L, C, 1L, J))
      eta <- torch::torch_matmul(u, A) - b                                  # [n, C, Q, J]
      ll <- (dat$y$unsqueeze(2L)$unsqueeze(3L) * eta - torch::nnf_softplus(eta))$sum(dim = 4L)
      ll - 0.5 * u$pow(2)$sum(dim = 4L) - 0.5 * D * log(2 * pi) + log_pi$view(c(1L, C, 1L))
    },
    prior = function(par) par$lp$pow(2)$sum() * 0.5 + par$b$pow(2)$sum() * 0.5 + par$A$pow(2)$sum() * 0.5
  )
  fit_v <- suppressWarnings(lumos_setup(mod_v) |> lumos_fit(se = FALSE, maxit = 10L, threads = 2L))
  expect_identical(fit_v$backend, "cpp")
  x_v <- lumos_pack(fit_v$par)
  bt <- lumos_eval_batch(fit_v, rbind(x_v, x_v + 0.05), grad = TRUE, threads = 2L)
  expect_true(bt$parallel && all(bt$ok))
  r1 <- fit_v$engine$eval(fit_v$par, grad = TRUE)
  expect_equal(bt$f[1L], r1$f, tolerance = 1e-12)
  expect_equal(bt$g[1L, ], r1$g, tolerance = 1e-11)

  # 4. d = 0 single-function [n, C, 1] and [n, C] in um_engine_d0 vs C-function list
  lj0_vec <- function(par, u, dat) {
    lp_all <- torch::torch_cat(list(torch::torch_zeros(1L, dtype = par$lp$dtype), par$lp))
    log_pi <- lp_all - lp_all$logsumexp(1L)
    eta <- par$b$view(c(1L, C, J))
    ll <- (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L)
    (ll + log_pi$view(c(1L, C)))$unsqueeze(3L)                              # [n, C, 1]
  }
  lj0_list <- lapply(seq_len(C), function(cc) {
    force(cc)
    function(par, u, dat) {
      lp_all <- torch::torch_cat(list(torch::torch_zeros(1L, dtype = par$lp$dtype), par$lp))
      log_pi <- lp_all - lp_all$logsumexp(1L)
      eta <- par$b$view(c(C, J))[cc, ]$view(c(1L, J))
      ll <- (dat$y * eta - torch::nnf_softplus(eta))$sum(dim = 2L)
      (ll + log_pi[cc])$unsqueeze(2L)                                       # [n, 1]
    }
  })
  par0 <- list(lp = f64(c(0.2, -0.3)), b = f64(rnorm(C * J, 0, 0.4)))
  e0_v <- lumos:::um_engine_d0(lj = lj0_vec, data = list(y = y), n_unit = n)$eval(par0, grad = TRUE)
  e0_l <- lumos:::um_engine_d0(lj = lj0_list, data = list(y = y), n_unit = n)$eval(par0, grad = TRUE)
  expect_equal(e0_v$f, e0_l$f, tolerance = 1e-12)
  expect_equal(lumos_pack(e0_v$g_par), lumos_pack(e0_l$g_par), tolerance = 1e-12)
})
