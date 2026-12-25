# Tests for Block 3: lumos C++ CVI primitives, OA-CVI solver (lumos_cvi / psi_method = "cvi"),
# Profiled / Linear-Response SE, and lumos_callback_psi_check().

test_that("C++ CSC sparse triangular solve (cvi_tri_fwd) solves L^T delta = Z", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  skip_if_not_installed("Matrix")

  set.seed(2026)
  q <- 6L
  S <- 4L
  L <- diag(exp(rnorm(q, 0, 0.3)))
  L[2, 1] <- -0.4; L[4, 1] <- 0.25; L[3, 2] <- 0.5; L[5, 3] <- -0.35; L[6, 4] <- 0.6; L[6, 5] <- -0.2
  Lsp <- methods::as(Matrix::Matrix(L, sparse = TRUE), "CsparseMatrix")
  cp <- as.integer(Lsp@p)
  ri <- as.integer(Lsp@i)
  lv <- as.numeric(Lsp@x)
  Z <- matrix(rnorm(q * S), q, S)

  delta <- lumos:::cvi_tri_fwd(cp, ri, lv, Z)
  expect_equal(t(L) %*% delta, Z, tolerance = 1e-12)
})

test_that("C++ lumos_cvi_batch matches R fg_both/fgh averaging (dense & sparse H, 1 vs 4 threads)", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  skip_if_not_installed("Matrix")

  set.seed(101)
  N <- 24L
  R <- 12L
  r1 <- ((seq_len(N) - 1L) %% R) + 1L
  r2 <- (r1 %% R) + 1L
  rater <- cbind(r1, r2)
  y <- matrix(rbinom(N * 2L, 1L, 0.5), N, 2L)

  y_t <- lumos::lumos_tensor(y)
  r_t <- torch::torch_tensor(rater, dtype = torch::torch_long())$clone()

  lj <- function(par, u, dat) {
    # par: list(b0, lsd_th, lsd_r, u_r); u: [n, Q, 1]
    th <- u$squeeze(3L)
    sd_th <- par$lsd_th$exp()
    ur <- lumos::lumos_index_select(par$u_r, 1L, dat$r$reshape(-1L))$reshape(c(-1L, 2L))
    eta <- par$b0 + th$unsqueeze(3L) + ur$unsqueeze(2L)
    ll <- (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(3L)
    ll - 0.5 * (th / sd_th)$pow(2) - par$lsd_th - 0.5 * log(2 * pi)
  }
  prior <- function(par) {
    sd_r <- par$lsd_r$exp()
    (0.5 * (par$u_r / sd_r)$pow(2) + par$lsd_r + 0.5 * log(2 * pi))$sum() +
      0.5 * (par$b0 / 5)$pow(2)
  }
  par0 <- list(
    b0 = lumos::lumos_tensor(0.1),
    lsd_th = lumos::lumos_tensor(0.0),
    lsd_r = lumos::lumos_tensor(0.0),
    u_r = lumos::lumos_tensor(rep(0, R))
  )
  nd <- lumos::lumos_nodes(1L, points = 5L)
  eng <- lumos::lumos_um_engine(lj, list(y = y_t, r = r_t), 1L, nd, par0, psi = "u_r", prior = prior, threads = 1L)

  nz <- list(q = R, i = seq_len(R), j = (seq_len(R) %% R) + 1L)
  cp <- lumos:::cvi_resolve_chol_pattern(NULL, nz, R)
  nz_pairs <- lumos:::cvi_sparse_pairs(nz, cp)
  S <- 6L
  Z <- lumos:::cvi_antithetic_Z(R, S, seed = 7L)
  L_v <- rep(0, cp$nnz); L_v[cp$diag_pos] <- 1.3
  p_v <- c(0.15, -0.1, 0.05)
  mu_p <- seq(-0.2, 0.2, length.out = R)

  workers <- lapply(seq_len(S), \(.) lumos::lumos_unit_marginal_clone(eng$um_fn, threads = 1L))
  handles <- lapply(workers, \(fn) attr(fn, "um_live", exact = TRUE)())

  r1 <- .Call(lumos:::C_lumos_cvi_batch, handles, p_v, mu_p, cp$col_ptr, as.integer(cp$li - 1L), L_v,
              as.integer(cp$perm - 1L), as.integer(cp$inv_perm - 1L), Z, 0L, 16L, NULL, NULL, 1L)
  r4 <- .Call(lumos:::C_lumos_cvi_batch, handles, p_v, mu_p, cp$col_ptr, as.integer(cp$li - 1L), L_v,
              as.integer(cp$perm - 1L), as.integer(cp$inv_perm - 1L), Z, 0L, 16L, NULL, NULL, 4L)
  expect_equal(r1[[1L]], r4[[1L]], tolerance = 1e-12)
  expect_equal(r1[[2L]], r4[[2L]], tolerance = 1e-12)
  expect_equal(r1[[3L]], r4[[3L]], tolerance = 1e-12)

  # Compare sparse H extraction against dense H extraction
  hd <- .Call(lumos:::C_lumos_cvi_batch, handles, p_v, mu_p, cp$col_ptr, as.integer(cp$li - 1L), L_v,
              as.integer(cp$perm - 1L), as.integer(cp$inv_perm - 1L), Z, 1L, 16L, NULL, NULL, 4L)
  hs <- .Call(lumos:::C_lumos_cvi_batch, handles, p_v, mu_p, cp$col_ptr, as.integer(cp$li - 1L), L_v,
              as.integer(cp$perm - 1L), as.integer(cp$inv_perm - 1L), Z, 1L, 16L,
              as.integer(nz_pairs$i - 1L), as.integer(nz_pairs$j - 1L), 4L)
  expect_equal(hd[[1L]], hs[[1L]], tolerance = 1e-12)
  expect_equal(hs[[2L]], as.numeric(hd[[2L]][cbind(nz_pairs$i, nz_pairs$j)]), tolerance = 1e-12)
})

test_that("lumos_cvi end-to-end (warm vs cold start, Profiled SE, fixed params, psi_check)", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  skip_if_not_installed("Matrix")

  set.seed(20261224)
  N <- 40L
  R <- 12L
  r1 <- ((seq_len(N) - 1L) %% R) + 1L
  r2 <- (r1 %% R) + 1L
  rater <- cbind(r1, r2)
  th_t <- rnorm(N, 0, 1.0)
  u_t <- rnorm(R, 0, 1.0)
  y <- matrix(rbinom(N * 2L, 1L, plogis(0.2 + th_t + u_t[rater])), N, 2L)

  mod <- list(
    d = 1L, points = 5L, psi = "u_r",
    data = list(y = lumos::lumos_tensor(y), r = torch::torch_tensor(rater, dtype = torch::torch_long())$clone()),
    par = list(
      b0 = lumos::lumos_tensor(0.0),
      lsd_th = lumos::lumos_tensor(0.0),
      lsd_r = lumos::lumos_tensor(0.0),
      u_r = lumos::lumos_tensor(rep(0, R))
    ),
    lj = function(par, u, dat) {
      th <- u$squeeze(3L)
      sd_th <- par$lsd_th$exp()
      ur <- lumos::lumos_index_select(par$u_r, 1L, dat$r$reshape(-1L))$reshape(c(-1L, 2L))
      eta <- par$b0 + th$unsqueeze(3L) + ur$unsqueeze(2L)
      ll <- (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(3L)
      ll - 0.5 * (th / sd_th)$pow(2) - par$lsd_th - 0.5 * log(2 * pi)
    },
    prior = function(par) {
      sd_r <- par$lsd_r$exp()
      (0.5 * (par$u_r / sd_r)$pow(2) + par$lsd_r + 0.5 * log(2 * pi))$sum() +
        0.5 * (par$b0 / 5)$pow(2) + 0.5 * par$lsd_th$pow(2) + 0.5 * par$lsd_r$pow(2)
    },
    psi_nz_pattern = list(q = R, i = seq_len(R), j = (seq_len(R) %% R) + 1L)
  )

  # 1) Warm-start CVI with Profiled SE + psi_check callback
  fit_warm <- lumos::lumos_cvi(
    mod, S = 16L, warm_start = "laplace", se = TRUE, threads = 2L, seed = 11L,
    callbacks = list(lumos::lumos_callback_psi_check(S_mult = 2L, warn = FALSE))
  )
  expect_s3_class(fit_warm, "lumos_fit")
  expect_equal(fit_warm$convergence, 0L)
  expect_false(is.null(fit_warm$vcov))
  expect_equal(dim(fit_warm$vcov), c(3L, 3L))
  expect_true(all(diag(fit_warm$vcov) > 0))
  expect_identical(fit_warm$records$se_kind, "CVI profiled linear response")
  expect_false(is.null(fit_warm$records$psi_check))
  expect_identical(fit_warm$records$psi_check$mode, "cvi_double_S")
  expect_true(is.finite(fit_warm$records$psi_check$shift_se))

  # 2) Cold-start CVI converges to the same ELBO and outer estimates
  fit_cold <- lumos::lumos_cvi(
    mod, S = 16L, warm_start = "cold", se = FALSE, threads = 2L, seed = 11L
  )
  expect_equal(fit_cold$convergence, 0L)
  expect_equal(fit_cold$value, fit_warm$value, tolerance = 5e-2)
  expect_equal(as.numeric(lumos::lumos_pack(fit_cold$par[c("b0", "lsd_th", "lsd_r")])),
               as.numeric(lumos::lumos_pack(fit_warm$par[c("b0", "lsd_th", "lsd_r")])),
               tolerance = 5e-2)

  # 3) Fixed outer parameter mask works under CVI
  fit_fix <- lumos::lumos_cvi(
    mod, S = 16L, warm_start = "cold", se = TRUE, threads = 2L, seed = 11L,
    fixed = list(b0 = 0.0)
  )
  expect_equal(as.numeric(fit_fix$par$b0$cpu()), 0.0, tolerance = 1e-12)
  expect_equal(diag(fit_fix$vcov)[1L], 0.0)
  expect_true(all(diag(fit_fix$vcov)[2:3] > 0))

  # 3b) A parameter that ends on its bound: the others are where they are when it is fixed there
  mod_b <- mod
  mod_b$lower <- c(1, -Inf, -Inf)
  mod_b$upper <- rep(Inf, 3L)
  mod_b$par$b0 <- lumos::lumos_tensor(1)
  fit_b <- lumos::lumos_cvi(mod_b, S = 16L, warm_start = "laplace", se = FALSE, threads = 2L, seed = 11L)
  fit_1 <- lumos::lumos_cvi(mod, S = 16L, warm_start = "laplace", se = FALSE, threads = 2L, seed = 11L, fixed = list(b0 = 1))
  expect_equal(fit_b$convergence, 0L)
  expect_equal(as.numeric(fit_b$par$b0), 1)
  expect_equal(as.numeric(lumos::lumos_pack(fit_b$par[c("lsd_th", "lsd_r")])), as.numeric(lumos::lumos_pack(fit_1$par[c("lsd_th", "lsd_r")])),
    tolerance = 5e-3)

  # 4) psi_check callback on a Laplace fit (laplace_to_cvi diagnostic)
  st_lap <- lumos::lumos_setup(mod, psi_method = "laplace")
  fit_lap <- lumos::lumos_fit(
    st_lap, se = TRUE, threads = 2L,
    callbacks = list(lumos::lumos_callback_psi_check(S = 16L, warn = FALSE))
  )
  expect_false(is.null(fit_lap$records$psi_check))
  expect_identical(fit_lap$records$psi_check$mode, "laplace_to_cvi")
  expect_true(is.finite(fit_lap$records$psi_check$shift_se))
})
