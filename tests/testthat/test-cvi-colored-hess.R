test_that("C++ distance-2 CPR colored sparse Hessian matches dense moving & fixed Hessian on a ring", {
  skip_if_not(lumos_ad_available())
  set.seed(2026)
  q <- 30L
  N <- 30L
  # Ring graph: unit i reads psi[i] and psi[(i %% q) + 1]
  idx1 <- torch::torch_tensor(seq_len(q), dtype = torch::torch_long())
  idx2 <- torch::torch_tensor((seq_len(q) %% q) + 1L, dtype = torch::torch_long())
  y <- torch::torch_tensor(rbinom(N, 1L, 0.5), dtype = torch::torch_float64())

  lj <- function(p, psi, u, i1, i2, y) {
    u1 <- u$squeeze(3L)
    eta <- p[1L] + lumos_index_select(psi, 1L, i1)$unsqueeze(1L) +
      lumos_index_select(psi, 1L, i2)$unsqueeze(1L) + u1
    # Bernoulli log-likelihood + N(0, 1) prior on u
    ll <- y$unsqueeze(1L) * eta - torch::nnf_softplus(eta) - 0.5 * u1^2
    ll$transpose(1L, 2L)
  }
  extra <- function(p, psi) {
    0.5 * (psi^2)$sum() + 0.5 * (p^2)$sum()
  }

  gh <- lumos_ghq_1d(5L)
  nodes <- torch::torch_tensor(gh$nodes, dtype = torch::torch_float64())$view(c(1L, 1L, 5L))
  logw <- torch::torch_tensor(gh$log_weights, dtype = torch::torch_float64())$view(c(1L, 5L))
  p <- torch::torch_tensor(0.25, dtype = torch::torch_float64())
  psi <- torch::torch_tensor(rnorm(q, 0, 0.3), dtype = torch::torch_float64())

  fn <- lumos_unit_marginal_data(lj, list(i1 = idx1, i2 = idx2, y = y), nodes, logw, p, psi,
    extra = extra, chunk = N, rows = "fixed", threads = 1L)

  nz_ring <- list(i = c(seq_len(q), seq_len(q)), j = c(seq_len(q), (seq_len(q) %% q) + 1L))

  # 1. Fixed-node CPR colored sparse Hessian vs dense fixed Hessian
  sp_fix <- lumos_unit_marginal_sparse_hess(fn, p, psi, nz_ring, fixed = TRUE, verify = TRUE)
  expect_true(sp_fix$verified)
  expect_true(sp_fix$used_cpr)
  expect_lte(sp_fix$n_colors, 6L)

  dn_fix <- fn("fgh", p, psi)
  H_dn_fix <- as.matrix(dn_fix[[3L]])
  H_sp_fix <- matrix(0, q, q)
  for (k in seq_along(sp_fix$x)) {
    H_sp_fix[sp_fix$i[k], sp_fix$j[k]] <- sp_fix$x[k]
    H_sp_fix[sp_fix$j[k], sp_fix$i[k]] <- sp_fix$x[k]
  }
  expect_equal(sp_fix$f, as.numeric(dn_fix[[1L]]$item()), tolerance = 1e-10)
  expect_equal(sp_fix$g, as.numeric(dn_fix[[2L]]), tolerance = 1e-10)
  expect_equal(H_sp_fix, H_dn_fix, tolerance = 1e-8)

  # 2. Exact moving-node CPR colored sparse Hessian vs dense moving-node Hessian (rows = FALSE)
  fn_exact <- lumos_unit_marginal_data(lj, list(i1 = idx1, i2 = idx2, y = y), nodes, logw, p, psi,
    extra = extra, chunk = N, rows = FALSE, threads = 1L)
  sp_ex <- lumos_unit_marginal_sparse_hess(fn_exact, p, psi, nz_ring, fixed = FALSE, verify = TRUE)
  expect_true(sp_ex$verified)
  expect_true(sp_ex$used_cpr)
  dn_ex <- fn_exact("fgh", p, psi)
  H_dn_ex <- as.matrix(dn_ex[[3L]])
  H_sp_ex <- matrix(0, q, q)
  for (k in seq_along(sp_ex$x)) {
    H_sp_ex[sp_ex$i[k], sp_ex$j[k]] <- sp_ex$x[k]
    H_sp_ex[sp_ex$j[k], sp_ex$i[k]] <- sp_ex$x[k]
  }
  expect_equal(H_sp_ex, H_dn_ex, tolerance = 1e-8)

  # 3. Incomplete sparsity pattern is caught by 3-probe verification and safely falls back
  nz_bad <- list(i = seq_len(q), j = seq_len(q))
  sp_bad <- lumos_unit_marginal_sparse_hess(fn, p, psi, nz_bad, fixed = TRUE, verify = TRUE)
  expect_false(sp_bad$verified)
  expect_false(sp_bad$used_cpr)
  expect_equal(sp_bad$x, diag(H_dn_fix), tolerance = 1e-8)
})
