# 任務 2 與 B+C PoC 驗證（lab/jaba_torch/eng_BC_poc.md；TD18 + TD48 + TD49 + Z4-P1）
# 驗證：P-K-1（全方法 float64）、P-K-2（rsample 一步帶梯度 Newton 誤差 <= 1e-6）、
# K-SM-1（負權重 signed_mixture cdf/icdf 往返 < 1e-6）、
# B+C PoC（P-J1-5 / P-K-3 常態玩具 cut、SMI eta 路徑、二元 2PL 的 TMC 免費三階平均修正）。

expect_f64_tensor <- function(x) {
  expect_true(inherits(x, "torch_tensor"))
  expect_true(x$dtype == torch::torch_float64())
}

test_that("P-K-1: all distribution classes and methods return float64 tensors and follow duck typing", {
  skip_if_no_torch()

  # 1. jaba_laplace_normal（單變量與多變量）
  ln1 <- lumos_laplace_normal(loc = c(-0.5, 0.2, 1.0), scale = c(0.4, 0.7, 0.5))
  expect_s3_class(ln1, "jaba_laplace_normal")
  expect_true(ln1$has_rsample)
  expect_equal(ln1$batch_shape, 3L)
  expect_equal(ln1$event_shape, integer(0))
  expect_f64_tensor(ln1$mean)
  expect_f64_tensor(ln1$variance)
  expect_f64_tensor(ln1$stddev)
  expect_f64_tensor(ln1$log_prob(c(0, 0, 0)))
  expect_f64_tensor(ln1$cdf(c(0, 0, 0)))
  expect_f64_tensor(ln1$icdf(c(0.25, 0.5, 0.75)))
  expect_f64_tensor(ln1$sample(5L))
  expect_f64_tensor(ln1$rsample(5L))
  expect_lt(max(abs(torch::as_array(ln1$cdf(ln1$icdf(c(0.1, 0.5, 0.9)))) - c(0.1, 0.5, 0.9))), 1e-12)

  # 多變量 prec_tril 模式
  l_mat <- matrix(c(2.0, 0.5, 0.0, 1.5), 2L, 2L)
  ln2 <- lumos_laplace_normal(loc = c(0.3, -0.4), prec_tril = l_mat)
  expect_equal(ln2$event_shape, 2L)
  expect_f64_tensor(ln2$mean)
  expect_f64_tensor(ln2$variance)
  expect_f64_tensor(ln2$stddev)
  expect_f64_tensor(ln2$covariance_matrix)
  expect_f64_tensor(ln2$log_prob(c(0.1, -0.2)))
  expect_f64_tensor(ln2$sample(4L))
  expect_f64_tensor(ln2$rsample(4L))

  # 2. jaba_signed_mixture
  sm <- lumos_signed_mixture(
    weights = c(0.6, 0.6, -0.2),
    locs = c(-1.0, 0.5, 2.0),
    scales = c(0.6, 0.8, 0.5)
  )
  expect_s3_class(sm, "jaba_signed_mixture")
  expect_false(sm$has_rsample)
  expect_true(sm$has_negative_weights)
  expect_f64_tensor(sm$mean)
  expect_f64_tensor(sm$variance)
  expect_f64_tensor(sm$stddev)
  expect_f64_tensor(sm$log_prob(c(-0.5, 0.2, 1.0)))
  expect_f64_tensor(sm$cdf(c(-0.5, 0.2, 1.0)))
  expect_f64_tensor(sm$icdf(c(0.1, 0.5, 0.9)))
  expect_error(sm$sample(10L), "sir_weights")
  sm_sir_1 <- lumos_signed_mixture(
    weights = c(0.6, 0.5, -0.1),
    locs = c(-1.0, 0.5, 2.0),
    scales = c(0.6, 0.8, 0.5),
    sir_weights = c(0.55, 0.45, 0.0)
  )
  expect_f64_tensor(sm_sir_1$sample(10L))
  expect_error(sm$rsample(5L), "does not support")

  # 3. jaba_latent_marginal（批次 N = 4）
  w4 <- c(0.25, 0.5, 0.25)
  locs4 <- matrix(c(-1, 0, 1, -0.5, 0.2, 0.8, 0, 0.5, 1.2, -0.2, 0.1, 0.4), nrow = 4L, ncol = 3L, byrow = TRUE)
  sds4 <- matrix(0.4, nrow = 4L, ncol = 3L)
  lm <- lumos_latent_marginal(weights = w4, locs = locs4, scales = sds4)
  expect_s3_class(lm, "jaba_latent_marginal")
  expect_equal(lm$batch_shape, 4L)
  expect_f64_tensor(lm$mean)
  expect_f64_tensor(lm$variance)
  expect_f64_tensor(lm$stddev)
  expect_f64_tensor(lm$log_prob(rep(0, 4L)))
  expect_f64_tensor(lm$cdf(rep(0, 4L)))
  expect_f64_tensor(lm$icdf(rep(0.5, 4L)))
  expect_f64_tensor(lm$sample(6L))

  # 4. jaba_outer_marginal
  om <- lumos_outer_marginal(nodes = c(-1.0, 0.0, 1.0), weights = c(0.25, 0.5, 0.25))
  expect_s3_class(om, "jaba_outer_marginal")
  expect_f64_tensor(om$mean)
  expect_f64_tensor(om$variance)
  expect_f64_tensor(om$stddev)
  expect_error(om$log_prob(c(-0.5, 0.5)), "no continuous `log_prob\\(\\)`")
  expect_f64_tensor(om$cdf(c(-0.5, 0.5)))
  expect_f64_tensor(om$icdf(c(0.2, 0.8)))
  expect_f64_tensor(om$sample(10L))

  # 5. jaba_posterior 與四個 S3 包裝
  post <- lumos_posterior(
    phi_nodes = matrix(c(-1.0, 0.0, 1.0, 0.2, 0.5, 0.8), nrow = 3L, ncol = 2L),
    phi_weights = c(0.25, 0.5, 0.25),
    phi_names = c("mu", "tau"),
    phi_scales = list(0.2, 0.1),
    psi_names = "theta",
    psi_locs = list(theta = locs4),
    psi_scales = list(theta = sds4),
    cond_fn = function(phi) lumos_laplace_normal(loc = phi[1L]$expand(4L), scale = rep(0.5, 4L))
  )
  expect_s3_class(post, "jaba_posterior")
  expect_false(post$has_rsample)
  expect_equal(post$event_shape, 6L)
  expect_equal(as.logical(torch::as_array(post$reparam)), c(FALSE, FALSE, TRUE, TRUE, TRUE, TRUE))
  expect_f64_tensor(post$mean)
  expect_f64_tensor(post$variance)
  expect_f64_tensor(post$stddev)
  expect_f64_tensor(post$sample(8L))
  # K-PO-2: d_phi > 1 無 joint_log_prob_fn 時不可偷渡獨立假設
  expect_error(post$log_prob(c(0.0, 0.5)), "joint `log_prob\\(\\)`")
  expect_error(post$rsample(5L), "conditional")
  expect_s3_class(post$marginal("mu"), "jaba_outer_marginal")
  expect_s3_class(post$marginal("theta"), "jaba_latent_marginal")
  expect_s3_class(post$conditional(c(0.1, 0.5)), "jaba_laplace_normal")

  # S3 包裝：jaba_dpost / jaba_ppost / jaba_qpost / jaba_rpost
  expect_true(is.numeric(lumos_dpost(post, c(-0.2, 0.3), par = "mu")))
  expect_true(is.numeric(lumos_ppost(post, c(-0.2, 0.3), par = "mu")))
  expect_true(is.numeric(lumos_qpost(post, c(0.25, 0.75), par = "mu")))
  expect_equal(dim(lumos_rpost(post, n = 12L)), c(12L, 6L))
})

test_that("K-SM-1: jaba_signed_mixture handles negative weights accurately with cdf/icdf roundtrip < 1e-6", {
  skip_if_no_torch()
  w <- c(0.6, 0.6, -0.2)
  locs <- c(-0.8, 0.6, 1.8)
  sds <- c(0.7, 0.8, 0.6)
  sm <- lumos_signed_mixture(weights = w, locs = locs, scales = sds)

  # 解析動差比對
  ref_mean <- sum(w * locs)
  ref_var <- sum(w * (sds^2 + locs^2)) - ref_mean^2
  expect_lt(abs(as.numeric(sm$mean$item()) - ref_mean), 1e-14)
  expect_lt(abs(as.numeric(sm$variance$item()) - ref_var), 1e-14)

  # 解析帶號 log_prob 與 cdf 比對（對照 base R）
  xs <- c(-1.5, -0.3, 0.4, 1.2)
  ref_cdf <- vapply(xs, function(x) sum(w * stats::pnorm(x, locs, sds)), numeric(1))
  ref_lp <- vapply(xs, function(x) log(sum(w * stats::dnorm(x, locs, sds))), numeric(1))
  expect_lt(max(abs(torch::as_array(sm$cdf(xs)) - ref_cdf)), 1e-13)
  expect_lt(max(abs(torch::as_array(sm$log_prob(xs)) - ref_lp)), 1e-13)

  # cdf / icdf 往返誤差 < 1e-6
  ps <- c(0.05, 0.25, 0.5, 0.75, 0.95)
  qs <- sm$icdf(ps)
  expect_f64_tensor(qs)
  err_rt <- max(abs(torch::as_array(sm$cdf(qs)) - ps))
  expect_lt(err_rt, 1e-6)

  # K-PO-4: 含負權重且未提供 sir_weights 時 sample() 必須明確報錯，不得靜默 clamp(min = 0)
  expect_error(sm$sample(200L), "sir_weights")

  sm_sir <- lumos_signed_mixture(
    weights = w, locs = locs, scales = sds,
    sir_weights = c(0.5, 0.5, 0.0)
  )
  samp <- sm_sir$sample(200L)
  expect_f64_tensor(samp)
  expect_true(all(is.finite(torch::as_array(samp))))
})

test_that("P-K-2: jaba_laplace_normal$rsample() autograd matches central finite differences <= 1e-6", {
  skip_if_no_torch()

  # 非線性內層（二元 2PL，U = 12 人 × J = 5 題）
  set.seed(42)
  n_u <- 12L
  n_j <- 5L
  th_true <- stats::rnorm(n_u)
  b_true <- seq(-1, 1, length.out = n_j)
  y_mat <- matrix(
    stats::rbinom(n_u * n_j, 1L, stats::plogis(outer(th_true, b_true, "-"))),
    nrow = n_u,
    ncol = n_j
  )
  y_t <- td_as_f64(y_mat)
  b_t <- td_as_f64(b_true)

  neg_log_joint <- function(z, phi) {
    # phi = c(log_a, mu_theta)
    a <- torch::torch_exp(phi[1L])
    mu <- phi[2L]
    eta <- (z$unsqueeze(2L) - b_t$unsqueeze(1L)) * a
    ll_y <- torch::torch_sum(y_t * eta - torch::nnf_softplus(eta), dim = 2L)
    ll_prior <- -(z - mu) * (z - mu) * td_scalar(0.5)
    -(ll_y + ll_prior)
  }

  eval_objective <- function(phi_val) {
    phi_t <- td_as_f64(phi_val)$requires_grad_(TRUE)
    cond <- lumos_laplace_normal(
      phi = phi_t,
      neg_log_joint = neg_log_joint,
      z_hat = rep(0, n_u),
      solve_mode = TRUE
    )
    torch::torch_manual_seed(2026L)
    z_samp <- cond$rsample(64L)
    loss <- torch::torch_mean(torch::torch_sum(z_samp * z_samp, dim = 2L))
    grad <- torch::autograd_grad(loss, list(phi_t))[[1L]]
    list(val = as.numeric(loss$item()), grad = torch::as_array(grad))
  }

  phi0 <- c(0.2, -0.15)
  res0 <- eval_objective(phi0)

  h <- 1e-5
  num_g <- numeric(length(phi0))
  for (k in seq_along(phi0)) {
    dp <- replace(numeric(length(phi0)), k, h)
    fp <- eval_objective(phi0 + dp)$val
    fm <- eval_objective(phi0 - dp)$val
    num_g[k] <- (fp - fm) / (2 * h)
  }
  rel_err <- max(abs(res0$grad - num_g)) / max(1, max(abs(num_g)))
  expect_lt(rel_err, 1e-6)
})

test_that("B+C PoC (a): deterministic cut posterior on normal toy satisfies P-J1-5 and P-K-3", {
  skip_if_no_torch()

  # 完全重現 test-l4-cut.R:137-147 的 cut_normal_toy()
  set.seed(11)
  n <- 50L
  n_item <- 4L
  x <- as.vector(scale(stats::rnorm(n)))
  th <- 0.6 * x + stats::rnorm(n)
  b0 <- c(-1, 0, 0.5, 1)
  person <- rep(seq_len(n), times = n_item)
  item <- rep(seq_len(n_item), each = n)
  y <- th[person] + b0[item] + stats::rnorm(n * n_item)
  y_mat <- matrix(y, nrow = n, ncol = n_item)

  # 模組 1（測量模式）：給定 sigma_theta = 1（對應 theta ~ N(0, 1)），b ~ N(0, 10^2)
  # 邊際 y_i ~ N(b, I_J + 1 1^T)，精確後驗為多元常態 N(mu_b, Sigma_b)
  j_ones <- matrix(1, n_item, n_item)
  v_inv <- solve(diag(n_item) + j_ones)
  h_b <- n * v_inv + diag(1 / 100, n_item)
  sig_b <- solve(h_b)
  mu_b <- as.vector(sig_b %*% (v_inv %*% colSums(y_mat)))

  # 模組 2（結構模式）：b 先經 detach() 切斷回饋；積掉 theta_i ~ N(beta * x_i, 1)
  y_t <- td_as_f64(y_mat)
  x_t <- td_as_f64(x)
  s2_bar <- td_scalar(1 + 1 / n_item)
  prior_prec <- td_scalar(1 / 100)

  mod2_neg_log_joint <- function(beta_z, b_phi) {
    # 每個樣本列 i 的殘差平均
    y_bar <- torch::torch_mean(y_t - b_phi$unsqueeze(1L), dim = 2L)
    resid <- y_bar - x_t * beta_z[1L]
    torch::torch_sum(resid * resid) * td_scalar(0.5) / s2_bar +
      beta_z[1L] * beta_z[1L] * prior_prec * td_scalar(0.5)
  }

  # 1. 確定性節點混合版（P-J1-5）：對 b 的後驗主軸取 7 點 Gauss-Hermite 節點（線性高斯下 1D 足以覆蓋 b 的均值軸）
  gh <- elgm_gh(7L)
  w_gh <- gh$w / sqrt(pi)
  e_b <- eigen(sig_b, symmetric = TRUE)
  # 沿 b 的第一主軸（即 1 向量方向，唯一與 y_bar 相關的組合）取節點，並加上 detach()
  b_nodes <- matrix(0, nrow = length(w_gh), ncol = n_item)
  loc_k <- numeric(length(w_gh))
  sd_k <- numeric(length(w_gh))
  for (k in seq_along(w_gh)) {
    bk_raw <- mu_b + sqrt(2) * gh$x[k] * sqrt(e_b$values[1L]) * e_b$vectors[, 1L]
    bk_det <- td_as_f64(bk_raw)$detach()
    b_nodes[k, ] <- torch::as_array(bk_det)
    cond_k <- lumos_laplace_normal(
      phi = bk_det,
      neg_log_joint = mod2_neg_log_joint,
      z_hat = 0,
      solve_mode = TRUE
    )
    loc_k[k] <- as.numeric(cond_k$mean$item())
    sd_k[k] <- as.numeric(cond_k$stddev$item())
  }
  cut_mix <- lumos_latent_marginal(weights = w_gh, locs = loc_k, scales = sd_k)
  beta_mean_mix <- as.numeric(cut_mix$mean$item())
  beta_sd_mix <- as.numeric(cut_mix$stddev$item())

  expect_lt(abs(beta_mean_mix - 0.52171), 1e-3)
  expect_lt(abs(beta_sd_mix - 0.15970) / 0.15970, 0.01)

  # 2. 梯度版 cut 變異數（P-K-3）：E Var + J Sigma_bb J^T，J 由一步帶梯度 Newton 算得
  b_hat_t <- td_as_f64(mu_b)$requires_grad_(TRUE)
  cond_hat <- lumos_laplace_normal(
    phi = b_hat_t,
    neg_log_joint = mod2_neg_log_joint,
    z_hat = 0,
    solve_mode = TRUE
  )
  j_vec <- torch::as_array(torch::autograd_grad(cond_hat$mean$sum(), list(b_hat_t))[[1L]])
  var_grad <- as.numeric(cond_hat$variance$item()) + as.numeric(t(j_vec) %*% sig_b %*% j_vec)
  sd_grad <- sqrt(var_grad)

  expect_lt(abs(sd_grad - 0.15970) / 0.15970, 0.005)
})

test_that("B+C PoC (b): SMI eta path reproduces cut at eta = 0 and joint at eta = 1 on binary IRT toy", {
  skip_if_no_torch()

  # 二元 IRT 測量－結構衝突玩具：
  # 模組 1（測量）：y_{ij} ~ Bern(logit(theta_i - b_j))，b_j ~ N(0, 2^2)，theta_i ~ N(0, 1)
  # 模組 2（結構，含偏移衝突）：在受試者外生分數 z_i 上，結構假設 z_i ~ N(beta * bar_b_bias, ...)，
  # 簡化為單一共享參數 b（整體測驗難度位移）與結構斜率 beta，確保精確 1D 格點可檢核。
  set.seed(123)
  n_u <- 40L
  n_j <- 5L
  th_true <- stats::rnorm(n_u)
  b_true <- 0.3
  y_mat <- matrix(
    stats::rbinom(n_u * n_j, 1L, stats::plogis(outer(th_true, rep(b_true, n_j), "-"))),
    nrow = n_u,
    ncol = n_j
  )
  # 刻意製造模組 2 結構衝突：觀測到的外部結果 w 偏向較大的 b（反映測量－結構衝突）
  w_obs <- 2.2 + 0.5 * stats::rnorm(n_u)

  # 模組 1 邊際對數密度 log p_1(y | b) + log p(b)（以 15 點 GH 積掉 theta_i）
  gh15 <- elgm_gh(15L)
  th_grid <- sqrt(2) * gh15$x
  lw_th <- log(gh15$w) - 0.5 * log(pi)
  log_p1_b <- function(b_val) {
    ll_tot <- 0
    for (i in seq_len(n_u)) {
      s_i <- sum(y_mat[i, ])
      eta_q <- th_grid - b_val
      ll_q <- s_i * eta_q - n_j * log1p(exp(pmin(eta_q, 30))) - pmax(eta_q - 30, 0) * n_j
      m <- max(lw_th + ll_q)
      ll_tot <- ll_tot + m + log(sum(exp(lw_th + ll_q - m)))
    }
    ll_tot + stats::dnorm(b_val, 0, 2, log = TRUE)
  }

  # 模組 2：w_i | (b, beta) ~ N(b + beta, 1.0^2)，beta ~ N(0, 0.8^2)
  # 給定 b 時，beta 的精確條件後驗 N(mu_beta(b), sd_beta^2) 與邊際 log p_2(w | b) 皆為閉式
  tau_beta <- n_u / 1.0 + 1 / (0.8^2)
  sd_beta <- 1 / sqrt(tau_beta)
  w_bar <- mean(w_obs)
  mu_beta_of_b <- function(b_val) (n_u * (w_bar - b_val)) / tau_beta
  log_p2_w_given_b <- function(b_val) {
    # 邊際 w_bar ~ N(b, 1/n_u + 0.8^2)（略去與 b 無關常數）
    -0.5 * (w_bar - b_val)^2 / (1 / n_u + 0.8^2)
  }

  b_grid <- seq(-1.5, 2.5, length.out = 81L)
  lp1 <- vapply(b_grid, log_p1_b, numeric(1))
  lp2 <- vapply(b_grid, log_p2_w_given_b, numeric(1))
  mu_b_grid <- vapply(b_grid, mu_beta_of_b, numeric(1))
  sd_b_grid <- rep(sd_beta, length(b_grid))

  smi_beta_summary <- function(eta) {
    lw <- lp1 + eta * lp2
    lw <- lw - max(lw)
    w_norm <- exp(lw) / sum(exp(lw))
    mix <- lumos_latent_marginal(weights = w_norm, locs = mu_b_grid, scales = sd_b_grid)
    c(mean = as.numeric(mix$mean$item()), sd = as.numeric(mix$stddev$item()))
  }

  etas <- c(0, 0.25, 0.5, 0.75, 1)
  path <- t(vapply(etas, smi_beta_summary, numeric(2)))

  # 驗證 eta = 0 等於確定性 cut（只用 lp1），eta = 1 等於聯合模式（lp1 + lp2）
  w_cut <- exp(lp1 - max(lp1))
  w_cut <- w_cut / sum(w_cut)
  cut_ref <- lumos_latent_marginal(weights = w_cut, locs = mu_b_grid, scales = sd_b_grid)
  w_joint <- exp((lp1 + lp2) - max(lp1 + lp2))
  w_joint <- w_joint / sum(w_joint)
  joint_ref <- lumos_latent_marginal(weights = w_joint, locs = mu_b_grid, scales = sd_b_grid)

  expect_lt(abs(path[1L, "mean"] - as.numeric(cut_ref$mean$item())), 1e-12)
  expect_lt(abs(path[1L, "sd"] - as.numeric(cut_ref$stddev$item())), 1e-12)
  expect_lt(abs(path[5L, "mean"] - as.numeric(joint_ref$mean$item())), 1e-12)
  expect_lt(abs(path[5L, "sd"] - as.numeric(joint_ref$stddev$item())), 1e-12)
  # 衝突存在且路徑單調平滑移動
  expect_gt(abs(path[1L, "mean"] - path[5L, "mean"]), 0.05)
  diffs <- diff(path[, "mean"])
  expect_true(all(diffs > 0) || all(diffs < 0))
})

test_that("B+C PoC (c) / K-TMC-1: free third-order mean correction (-v) improves 2PL latent mean and exceedance rate", {
  skip_if_no_torch()

  # 短測驗二元 2PL（N = 80 人 × J = 4 題，高斜率 a = 2.0 使後驗明顯偏態）
  set.seed(2026)
  n_u <- 80L
  n_j <- 4L
  th_true <- stats::rnorm(n_u, mean = 0.2, sd = 1.0)
  a_item <- c(1.8, 2.0, 2.2, 1.9)
  b_item <- c(-1.0, -0.3, 0.4, 1.1)
  y_mat <- matrix(
    stats::rbinom(n_u * n_j, 1L, stats::plogis(outer(th_true, rep(1, n_j)) * rep(a_item, each = n_u) - rep(b_item, each = n_u))),
    nrow = n_u,
    ncol = n_j
  )
  y_t <- td_as_f64(y_mat)
  a_t <- td_as_f64(a_item)
  b_t <- td_as_f64(b_item)

  neg_log_joint <- function(z, phi) {
    eta <- z$unsqueeze(2L) * a_t$unsqueeze(1L) - b_t$unsqueeze(1L)
    ll_y <- torch::torch_sum(y_t * eta - torch::nnf_softplus(eta), dim = 2L)
    ll_prior <- -(z * z) * td_scalar(0.5)
    -(ll_y + ll_prior)
  }

  lap_raw <- lumos_laplace_normal(
    phi = td_as_f64(0),
    neg_log_joint = neg_log_joint,
    z_hat = rep(0, n_u),
    solve_mode = TRUE,
    tmc = FALSE
  )
  lap_tmc <- lumos_laplace_normal(
    phi = td_as_f64(0),
    neg_log_joint = neg_log_joint,
    z_hat = rep(0, n_u),
    solve_mode = TRUE,
    tmc = TRUE
  )

  # 用 stats::integrate() 算每人的精確後驗平均與達標機率 P(theta_i > c_thr | y_i)
  c_thr <- 0.5
  exact_mean <- numeric(n_u)
  exact_exc <- numeric(n_u)
  for (i in seq_len(n_u)) {
    yi <- y_mat[i, ]
    unnorm <- function(t) {
      vapply(t, function(ti) {
        eta <- a_item * ti - b_item
        exp(sum(stats::dbinom(yi, 1L, stats::plogis(eta), log = TRUE)) + stats::dnorm(ti, log = TRUE))
      }, numeric(1))
    }
    z_norm <- stats::integrate(unnorm, -Inf, Inf, rel.tol = 1e-11)$value
    exact_mean[i] <- stats::integrate(function(t) t * unnorm(t), -Inf, Inf, rel.tol = 1e-11)$value / z_norm
    exact_exc[i] <- stats::integrate(unnorm, c_thr, Inf, rel.tol = 1e-11)$value / z_norm
  }

  mean_raw <- torch::as_array(lap_raw$mean)
  mean_tmc <- torch::as_array(lap_tmc$mean)
  mae_raw <- mean(abs(mean_raw - exact_mean))
  mae_tmc <- mean(abs(mean_tmc - exact_mean))

  exc_raw <- mean(1 - torch::as_array(lap_raw$cdf(rep(c_thr, n_u))))
  exc_tmc <- mean(1 - torch::as_array(lap_tmc$cdf(rep(c_thr, n_u))))
  exc_exact <- mean(exact_exc)

  expect_lt(mae_tmc, mae_raw)
  expect_lt(abs(exc_tmc - exc_exact), abs(exc_raw - exc_exact))
})

test_that("Phase 4 (K-PO-1..K-PO-5): discrete outer sample SD, psi_tril cov, jaba_post() & converters", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  # 1) K-PO-1: 離散 k = 5 格點無 KDE 膨脹，sample SD 吻合 $stddev
  torch::torch_manual_seed(101L)
  gh <- elgm_gh(5L)
  w_gh <- gh$w / sqrt(pi)
  x_gh <- sqrt(2) * gh$x
  om_k5 <- lumos_outer_marginal(nodes = x_gh, weights = w_gh)
  sd_target <- as.numeric(om_k5$stddev$item())
  samp_k5 <- torch::as_array(om_k5$sample(4000L))
  expect_lt(abs(stats::sd(samp_k5) - sd_target) / sd_target, 0.05)

  # 2) K-PO-3: psi_tril 保留多維潛在變數組內相關性 (rho = 0.7)
  rho <- 0.7
  l_mat <- matrix(c(1.0, rho, 0.0, sqrt(1 - rho^2)), nrow = 2L, ncol = 2L)
  tril_arr <- array(l_mat, dim = c(2L, 2L, 1L))
  tril_arr <- aperm(tril_arr, c(3L, 1L, 2L)) # [G=1, d=2, d=2]
  post_cov <- lumos_posterior(
    phi_nodes = matrix(0.0, nrow = 1L, ncol = 1L),
    phi_weights = 1.0,
    phi_names = "mu",
    psi_names = "u",
    psi_locs = list(u = matrix(c(0.0, 0.0), nrow = 2L, ncol = 1L)),
    psi_scales = list(u = matrix(c(1.0, 1.0), nrow = 2L, ncol = 1L)),
    psi_tril = list(u = tril_arr),
    phi_scales = list(0.1)
  )
  torch::torch_manual_seed(202L)
  z_draw <- torch::as_array(post_cov$sample(4000L))
  cor_emp <- stats::cor(z_draw[, 2L], z_draw[, 3L])
  expect_lt(abs(cor_emp - rho), 0.05)

})
