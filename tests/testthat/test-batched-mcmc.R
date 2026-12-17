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
