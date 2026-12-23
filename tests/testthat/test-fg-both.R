# Tests for Block 2: lumos unit-marginal mode = "fg_both" (mode 13)
# Single k = 1 pass returning {f, df/dp, df/dpsi}, plus multi-threaded batching for CVI.

test_that("fg_both matches fgp and fg to machine precision (single & batched, 1 vs 4 threads)", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())

  set.seed(20261224)
  N <- 40L
  J <- 4L
  Q_psi <- 10L
  rater <- matrix(sample.int(Q_psi, N * J, replace = TRUE), N, J)
  y <- matrix(rbinom(N * J, 1L, 0.5), N, J)

  y_t <- lumos::lumos_tensor(y)
  r_t <- torch::torch_tensor(rater, dtype = torch::torch_long())$clone()

  lj <- function(p, psi, u, y_d, r_d) {
    # p = c(intercept, log_sd_theta, log_sd_psi); u: [Q, n, 1]
    beta0 <- p[1L]
    sd_th <- p[2L]$exp()
    th <- u$squeeze(3L)$transpose(1L, 2L) # [n, Q]
    psi_ij <- lumos::lumos_index_select(psi, 1L, r_d$reshape(-1L))$reshape(c(-1L, J)) # [n, J]
    eta <- beta0 + th$unsqueeze(3L) + psi_ij$unsqueeze(2L) # [n, Q, J]
    ll <- (y_d$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(3L)
    lp_th <- -0.5 * (th / sd_th)$pow(2) - p[2L] - 0.5 * log(2 * pi)
    ll + lp_th
  }

  extra <- function(p, psi) {
    sd_psi <- p[3L]$exp()
    (-0.5 * (psi / sd_psi)$pow(2) - p[3L] - 0.5 * log(2 * pi))$sum() - 0.5 * p[1L]$pow(2)
  }

  gh <- lumos::lumos_ghq_1d(7L)
  nodes <- lumos::lumos_tensor(matrix(gh$nodes, nrow = 1L))
  logw <- lumos::lumos_tensor(gh$log_weights)

  p0 <- lumos::lumos_tensor(c(0.2, -0.1, -0.3))
  psi0 <- lumos::lumos_tensor(seq(-0.4, 0.4, length.out = Q_psi))

  um <- lumos::lumos_unit_marginal_data(
    lj, data = list(y_t, r_t), nodes = nodes, logw = logw, p = p0, psi = psi0,
    extra = extra, chunk = 20L, threads = 1L
  )

  r_both <- um("fg_both", p0, psi0)
  r_fgp <- um("fgp", p0, psi0)
  r_fg <- um("fg", p0, psi0)

  expect_length(r_both, 3L)
  expect_equal(as.numeric(r_both[[1L]]$cpu()), as.numeric(r_fgp[[1L]]$cpu()), tolerance = 1e-11)
  expect_equal(as.numeric(r_both[[1L]]$cpu()), as.numeric(r_fg[[1L]]$cpu()), tolerance = 1e-11)
  expect_equal(as.numeric(r_both[[2L]]$cpu()), as.numeric(r_fgp[[2L]]$cpu()), tolerance = 1e-11)
  expect_equal(as.numeric(r_both[[3L]]$cpu()), as.numeric(r_fg[[2L]]$cpu()), tolerance = 1e-11)

  # Central finite difference verification on both p and psi
  eps <- 1e-5
  p_num <- as.numeric(p0$cpu())
  psi_num <- as.numeric(psi0$cpu())
  fd_p <- numeric(length(p_num))
  for (k in seq_along(p_num)) {
    pp <- p_num; pp[k] <- pp[k] + eps
    pm <- p_num; pm[k] <- pm[k] - eps
    fd_p[k] <- (as.numeric(um("f", lumos::lumos_tensor(pp), psi0)[[1L]]$cpu()) -
                as.numeric(um("f", lumos::lumos_tensor(pm), psi0)[[1L]]$cpu())) / (2 * eps)
  }
  fd_psi <- numeric(length(psi_num))
  for (k in seq_along(psi_num)) {
    sp <- psi_num; sp[k] <- sp[k] + eps
    sm <- psi_num; sm[k] <- sm[k] - eps
    fd_psi[k] <- (as.numeric(um("f", p0, lumos::lumos_tensor(sp))[[1L]]$cpu()) -
                  as.numeric(um("f", p0, lumos::lumos_tensor(sm))[[1L]]$cpu())) / (2 * eps)
  }
  expect_equal(as.numeric(r_both[[2L]]$cpu()), fd_p, tolerance = 1e-6)
  expect_equal(as.numeric(r_both[[3L]]$cpu()), fd_psi, tolerance = 1e-6)

  # Multi-worker clone + lumos_unit_marginal_batch with threads = 1 vs threads = 4
  S <- 8L
  workers1 <- lapply(seq_len(S), \(.) lumos::lumos_unit_marginal_clone(um, threads = 1L))
  workers4 <- lapply(seq_len(S), \(.) lumos::lumos_unit_marginal_clone(um, threads = 1L))
  p_list <- rep(list(p0), S)
  psi_list <- lapply(seq_len(S), \(s) lumos::lumos_tensor(psi_num + 0.15 * sin(seq_len(Q_psi) + s)))

  b1 <- lumos::lumos_unit_marginal_batch(workers1, "fg_both", p_list, psi_list, threads = 1L)
  b4 <- lumos::lumos_unit_marginal_batch(workers4, "fg_both", p_list, psi_list, threads = 4L)

  expect_length(b1, S)
  expect_length(b4, S)
  for (s in seq_len(S)) {
    ref_p <- um("fgp", p0, psi_list[[s]])
    ref_u <- um("fg", p0, psi_list[[s]])
    expect_equal(as.numeric(b1[[s]][[1L]]$cpu()), as.numeric(b4[[s]][[1L]]$cpu()), tolerance = 1e-12)
    expect_equal(as.numeric(b1[[s]][[2L]]$cpu()), as.numeric(b4[[s]][[2L]]$cpu()), tolerance = 1e-12)
    expect_equal(as.numeric(b1[[s]][[3L]]$cpu()), as.numeric(b4[[s]][[3L]]$cpu()), tolerance = 1e-12)
    expect_equal(as.numeric(b4[[s]][[1L]]$cpu()), as.numeric(ref_p[[1L]]$cpu()), tolerance = 1e-11)
    expect_equal(as.numeric(b4[[s]][[2L]]$cpu()), as.numeric(ref_p[[2L]]$cpu()), tolerance = 1e-11)
    expect_equal(as.numeric(b4[[s]][[3L]]$cpu()), as.numeric(ref_u[[2L]]$cpu()), tolerance = 1e-11)
  }
})

test_that("fg_both handles extra independent of psi or p, and vectorized multi-class", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())

  set.seed(42)
  N <- 20L
  C <- 3L
  y_t <- lumos::lumos_tensor(rbinom(N, 1L, 0.5))

  # extra depends only on p (not psi), while lj depends on both p and psi
  lj_mc <- function(p, psi, u, y_d) {
    # u: [Q, n, C, 1] -> [n, C, Q]
    th <- u$squeeze(4L)$permute(c(2L, 3L, 1L))
    cl_off <- p$narrow(1L, 1L, C)$reshape(c(1L, C, 1L))
    eta <- cl_off + th + psi[1L]
    yv <- y_d$unsqueeze(2L)$unsqueeze(3L)
    (yv * eta - torch::nnf_softplus(eta)) - 0.5 * th$pow(2) - log(C)
  }
  extra_p_only <- function(p, psi) -0.5 * p$pow(2)$sum()

  gh <- lumos::lumos_ghq_1d(5L)
  nodes <- lumos::lumos_tensor(matrix(gh$nodes, nrow = 1L))
  logw <- lumos::lumos_tensor(gh$log_weights)
  p0 <- lumos::lumos_tensor(c(-0.3, 0.0, 0.4))
  psi0 <- lumos::lumos_tensor(c(0.25))

  um <- lumos::lumos_unit_marginal_data(
    lj_mc, data = list(y_t), nodes = nodes, logw = logw, p = p0, psi = psi0,
    extra = extra_p_only, chunk = 10L, threads = 1L, n_class = C
  )
  rb <- um("fg_both", p0, psi0)
  rp <- um("fgp", p0, psi0)
  ru <- um("fg", p0, psi0)
  expect_equal(as.numeric(rb[[1L]]$cpu()), as.numeric(rp[[1L]]$cpu()), tolerance = 1e-11)
  expect_equal(as.numeric(rb[[2L]]$cpu()), as.numeric(rp[[2L]]$cpu()), tolerance = 1e-11)
  expect_equal(as.numeric(rb[[3L]]$cpu()), as.numeric(ru[[2L]]$cpu()), tolerance = 1e-11)
})
