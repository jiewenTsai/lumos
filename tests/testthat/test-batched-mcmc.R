test_that("lumos_batched_mala and lumos_chees_hmc recover correlated 8D MVN accurately", {
  skip_if_not_installed("torch")
  D <- 8L
  mu_t <- seq(-1.5, 1.5, length.out = D)
  # Correlated AR(1) covariance (rho = 0.6) with varying scales
  sds <- seq(0.5, 2.0, length.out = D)
  R <- outer(seq_len(D), seq_len(D), \(i, j) 0.6^abs(i - j))
  Sigma <- outer(sds, sds) * R
  Prec <- solve(Sigma)
  mu_t_t <- torch::torch_tensor(mu_t, dtype = torch::torch_float64())
  Prec_t <- torch::torch_tensor(Prec, dtype = torch::torch_float64())

  lp_fn <- function(z) {
    dz <- z - mu_t_t$unsqueeze(1L)
    -0.5 * torch::torch_sum(torch::torch_matmul(dz, Prec_t) * dz, dim = 2L)
  }

  # 1. Preconditioned Batched MALA (full covariance)
  res_mala <- lumos_batched_mala(lp_fn, init = rep(0, D), n_chains = 32L,
    n_warmup = 150L, n_samples = 200L, precond = Sigma, seed = 1L)
  expect_s3_class(res_mala, "lumos_mcmc")
  expect_lt(max(abs(res_mala$summary$mean - mu_t)), 0.12)
  expect_lt(max(abs(res_mala$summary$sd - sds)), 0.12)
  expect_lt(max(res_mala$summary$rhat), 1.03)
  expect_gt(min(res_mala$summary$ess), 200)

  # 2. Preconditioned Batched ChEES-HMC (diagonal auto-adapted mass, no precond given)
  res_hmc <- lumos_chees_hmc(lp_fn, init = rep(0, D), n_chains = 32L,
    n_warmup = 200L, n_samples = 200L, max_leapfrog = 20L, seed = 2L)
  expect_s3_class(res_hmc, "lumos_mcmc")
  expect_lt(max(abs(res_hmc$summary$mean - mu_t)), 0.12)
  expect_lt(max(abs(res_hmc$summary$sd - sds)), 0.12)
  # 3. External val_grad_fn callback (used by jaba.torch outer objectives)
  vg_cb <- function(z_mat) {
    dz <- sweep(z_mat, 2L, mu_t, "-")
    g <- -(dz %*% Prec)
    lp <- -0.5 * rowSums((dz %*% Prec) * dz)
    list(lp = lp, grad = g)
  }
  res_cb <- lumos_batched_mala(val_grad_fn = vg_cb, init = mu_t, n_chains = 16L,
    n_warmup = 100L, n_samples = 150L, step_size = 0.8, precond = Sigma,
    init_sd = 0.05, seed = 3L)
  expect_lt(max(abs(res_cb$summary$mean - mu_t)), 0.15)
  expect_lt(max(abs(res_cb$summary$sd - sds)), 0.18)
  expect_lt(max(res_cb$summary$rhat), 1.05)
})

test_that("lumos_chees_hmc handles 8-Schools non-centered hierarchical funnel", {
  skip_if_not_installed("torch")
  y_obs <- c(28, 8, -3, 7, -1, 1, 18, 12)
  s_obs <- c(15, 10, 16, 11, 9, 11, 10, 18)
  y_t <- torch::torch_tensor(y_obs, dtype = torch::torch_float64())$unsqueeze(1L)
  s_t <- torch::torch_tensor(s_obs, dtype = torch::torch_float64())$unsqueeze(1L)

  # z[,1] = mu, z[,2] = log(tau), z[,3:10] = eta_raw (NCP)
  lp_8s <- function(z) {
    mu <- z[, 1L, drop = FALSE]
    log_tau <- z[, 2L, drop = FALSE]
    tau <- torch::torch_exp(log_tau)
    eta <- z[, 3:10]
    theta <- mu + tau * eta
    # Priors: mu ~ N(0, 5), tau ~ Half-Cauchy(0, 5) + log Jacobian, eta ~ N(0, 1)
    lp_mu <- -0.5 * (mu[, 1L] / 5)^2
    lp_tau <- -torch::torch_log1p((tau[, 1L] / 5)^2) + log_tau[, 1L]
    lp_eta <- -0.5 * torch::torch_sum(eta^2, dim = 2L)
    lp_y <- -0.5 * torch::torch_sum(((y_t - theta) / s_t)^2, dim = 2L)
    lp_mu + lp_tau + lp_eta + lp_y
  }

  res <- lumos_chees_hmc(lp_8s, init = c(4, 1, rep(0, 8)), n_chains = 32L,
    n_warmup = 250L, n_samples = 250L, max_leapfrog = 24L, seed = 42L)
  # Known exact 8-Schools posterior: E[mu] ~ 4.4, SD(mu) ~ 3.3, E[log_tau] ~ 0.9
  expect_true(res$summary$mean[1L] > 3.5 && res$summary$mean[1L] < 5.5)
  expect_true(res$summary$sd[1L] > 2.5 && res$summary$sd[1L] < 4.2)
  expect_lt(max(res$summary$rhat), 1.03)
})

test_that("lumos_batched_mala handles n_chains = 1 and escapes out-of-bounds initial chains", {
  skip_if_not_installed("torch")
  # 1. n_chains = 1 with adapt_mass = TRUE and precond = NULL must not NaN/crash
  vg_1d <- function(z) list(lp = -0.5 * rowSums(z^2), grad = -z)
  r1 <- lumos_batched_mala(val_grad_fn = vg_1d, init = c(0, 0), n_chains = 1L,
    n_warmup = 40L, n_samples = 40L, precond = NULL, adapt_mass = TRUE, seed = 7L)
  expect_true(all(is.finite(r1$summary$mean)))
  expect_true(all(is.na(r1$summary$rhat)))

  # 2. Explicit matrix init with chain 1 outside box (cur$lp = -Inf) must escape, not freeze
  vg_box <- function(z) {
    ok <- apply(abs(z) <= 2.0, 1L, all)
    lp <- ifelse(ok, -0.5 * rowSums(z^2), -Inf)
    gr <- ifelse(ok, -z, 0.0)
    list(lp = lp, grad = matrix(gr, nrow = nrow(z), ncol = ncol(z)))
  }
  init_m <- rbind(c(2.5, 0.0), matrix(0.0, nrow = 7L, ncol = 2L))
  rb <- lumos_batched_mala(val_grad_fn = vg_box, init = init_m, n_chains = 8L,
    n_warmup = 100L, n_samples = 150L, step_size = 0.5, precond = diag(2), seed = 11L)
  expect_true(all(abs(rb$draws[, 1L, ]) <= 2.0))
  expect_lt(max(rb$summary$rhat), 1.06)
  expect_lt(max(abs(rb$summary$mean)), 0.15)

  # 3. Vector init near box boundary (init = 14.9, box +-15) sanitizes non-finite jittered chains
  vg_b15 <- function(z) {
    ok <- apply(abs(z) <= 15.0, 1L, all)
    lp <- ifelse(ok, -0.5 * rowSums((z - 14.5)^2), -Inf)
    gr <- ifelse(ok, -(z - 14.5), 0.0)
    list(lp = lp, grad = matrix(gr, nrow = nrow(z), ncol = ncol(z)))
  }
  rb15 <- lumos_batched_mala(val_grad_fn = vg_b15, init = c(14.9, 14.9), n_chains = 16L,
    n_warmup = 120L, n_samples = 200L, step_size = 0.6, precond = diag(2), init_sd = 0.5, seed = 13L)
  expect_true(all(abs(rb15$draws) <= 15.0))
  expect_lt(max(rb15$summary$rhat), 1.06)
})

test_that("the samplers seed their own run and restore the caller's torch generator", {
  skip_if_not_installed("torch")
  lp_fn <- function(z) -0.5 * torch::torch_sum(z * z, dim = 2L)
  for (sampler in list(lumos_batched_mala, lumos_chees_hmc)) {
    torch::torch_manual_seed(123L)
    ref <- as.numeric(torch::torch_randn(3L))
    torch::torch_manual_seed(123L)
    a <- sampler(lp_fn, init = c(0, 0), n_chains = 4L, n_warmup = 10L, n_samples = 10L, seed = 7L)
    after <- as.numeric(torch::torch_randn(3L))
    expect_equal(after, ref)
    b <- sampler(lp_fn, init = c(0, 0), n_chains = 4L, n_warmup = 10L, n_samples = 10L, seed = 7L)
    expect_equal(a$summary$mean, b$summary$mean)
  }
})


test_that("lumos_ghmc (dual averaging and MEADS) recovers a correlated Gaussian", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(1)
  D <- 6L
  Q <- qr.Q(qr(matrix(rnorm(D * D), D)))
  sdv <- exp(seq(log(0.2), log(5), length.out = D))
  Sig <- Q %*% diag(sdv^2) %*% t(Q)
  mu <- seq(-1, 1, length.out = D)
  Pt <- torch::torch_tensor(solve(Sig), dtype = torch::torch_float64())
  mut <- torch::torch_tensor(mu, dtype = torch::torch_float64())
  lp <- function(z) {
    x <- z - mut$unsqueeze(1L)
    -0.5 * (torch::torch_matmul(x, Pt) * x)$sum(dim = 2L)
  }
  for (ad in c("dual_averaging", "meads")) {
    r <- lumos_ghmc(log_prob_fn = lp, init = rep(0, D), n_chains = 32L, n_warmup = 200L, n_samples = 300L,
      precond = Sig, seed = 3L, adapt = ad)
    expect_s3_class(r, "lumos_mcmc")
    expect_identical(r$method, if (ad == "meads") "meads" else "ghmc")
    expect_equal(dim(r$draws), c(300L, 32L, D))
    x <- matrix(r$draws, ncol = D)
    expect_lt(max(abs(colMeans(x) - mu) / sqrt(diag(Sig))), 0.15)
    expect_true(all(abs(apply(x, 2, sd) / sqrt(diag(Sig)) - 1) < 0.15))
    expect_lt(max(r$summary$rhat), 1.05)
    expect_true(r$accept_rate > 0.5 && r$accept_rate <= 1)
  }
  # 同一個種子兩次結果相同；呼叫前後全域 torch 亂數狀態不變
  st <- torch::torch_get_rng_state()
  a <- lumos_ghmc(log_prob_fn = lp, init = rep(0, D), n_chains = 8L, n_warmup = 20L, n_samples = 10L, precond = Sig, seed = 5L, adapt = "meads", n_folds = 4L)
  b <- lumos_ghmc(log_prob_fn = lp, init = rep(0, D), n_chains = 8L, n_warmup = 20L, n_samples = 10L, precond = Sig, seed = 5L, adapt = "meads", n_folds = 4L)
  expect_identical(a$draws, b$draws)
  expect_true(torch::torch_equal(st, torch::torch_get_rng_state()))
  expect_error(lumos_ghmc(log_prob_fn = lp, init = rep(0, D), n_chains = 6L, adapt = "meads"), "needs at least 8 chains")
})
