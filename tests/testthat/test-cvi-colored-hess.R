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

# one CVI start on a model where each unit reads two elements of the shared layer: coloured against dense Hessian
same_hessian <- function(R, rater) {
  N <- nrow(rater)
  y <- matrix(rbinom(N * 2L, 1L, plogis(0.2 + rnorm(N)[row(rater)] + 0.7 * rnorm(R)[rater])), N, 2L)
  mod <- list(
    d = 1L, points = 5L, psi = "u_r",
    data = list(y = lumos_tensor(y), r = torch::torch_tensor(rater, dtype = torch::torch_long())$clone()),
    par = list(b0 = lumos_tensor(0.0), lsd_th = lumos_tensor(0.0), lsd_r = lumos_tensor(0.0), u_r = lumos_tensor(rep(0, R))),
    lj = function(par, u, dat) {
      th <- u$squeeze(3L)
      ur <- lumos_index_select(par$u_r, 1L, dat$r$reshape(-1L))$reshape(c(-1L, 2L))
      eta <- par$b0 + th$unsqueeze(3L) + ur$unsqueeze(2L)
      ll <- (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(3L)
      ll - 0.5 * (th / par$lsd_th$exp())$pow(2) - par$lsd_th - 0.5 * log(2 * pi)
    },
    prior = function(par) {
      (0.5 * (par$u_r / par$lsd_r$exp())$pow(2) + par$lsd_r + 0.5 * log(2 * pi))$sum() +
        0.5 * (par$b0 / 5)$pow(2) + 0.5 * par$lsd_th$pow(2) + 0.5 * par$lsd_r$pow(2)
    },
    psi_nz_pattern = list(q = R, i = rater[, 1L], j = rater[, 2L])
  )
  old <- Sys.getenv("LUMOS_CVI_NO_CPR", unset = NA)
  on.exit(if (is.na(old)) Sys.unsetenv("LUMOS_CVI_NO_CPR") else Sys.setenv(LUMOS_CVI_NO_CPR = old), add = TRUE)
  # max_rounds = 0：只做起點的平衡（幾批 Hessian），兩條路徑的輸入完全相同
  first <- function(dense) {
    if (dense) Sys.setenv(LUMOS_CVI_NO_CPR = "1") else Sys.unsetenv("LUMOS_CVI_NO_CPR")
    f <- suppressWarnings(lumos_cvi(mod, S = 8L, warm_start = "laplace", se = FALSE, threads = 1L, seed = 11L, max_rounds = 0L))
    f$records$cvi
  }
  a <- first(FALSE)
  b <- first(TRUE)
  # psi_mean is where L-BFGS-B stops (factr = 1e6). A change of 1e-15 in its input moves it by 1e-12 as a rule and by up to
  # 5e-8 in one of five runs, and machines differ by as much. The wrong path was off by 7e-3.
  expect_equal(a$H_psi, b$H_psi, tolerance = 1e-9)
  expect_equal(a$psi_mean, b$psi_mean, tolerance = 1e-6)
  expect_equal(a$elbo, b$elbo, tolerance = 1e-9)
}

test_that("CVI gets the same average Hessian from the coloured and the dense path when fixed nodes are not accurate", {
  skip_if_no_torch()
  skip_if_not(lumos_ad_available())
  skip_if_not_installed("Matrix")
  # 每個單位讀共用層的兩個元素，共用層 60 維。CVI 的抽樣點離眾數有一段距離，
  # 固定節點的 Hessian 在這裡差到千分之七，引擎的檢查會改算精確版。著色路徑要做同一個檢查，不能一律用固定節點
  set.seed(20261284)
  R <- 60L
  r1 <- rep(seq_len(R), 5L)
  same_hessian(R, cbind(r1, ((r1 + rep(seq_len(5L), each = R) - 1L) %% R) + 1L))
})

test_that("CVI gets the same average Hessian with more than 24 colours", {
  skip_if_no_torch()
  skip_if_not(lumos_ad_available())
  skip_if_not_installed("Matrix")
  # 120 elements in random pairs, 10 units each: 28 colours, below a quarter of the elements
  set.seed(2)
  same_hessian(120L, t(replicate(600L, sample.int(120L, 2L))))
})
