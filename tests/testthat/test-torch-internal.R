test_that("torch_internal_check() passes including R6 inheritance and lock_objects = FALSE (P-K-4)", {
  skip_if_no_torch()
  old_th <- torch::torch_get_num_threads()
  torch::torch_set_num_threads(1L)
  on.exit(torch::torch_set_num_threads(old_th), add = TRUE)

  chk <- torch_internal_check(test_inherit = TRUE)
  expect_true(isTRUE(chk$ok))
  expect_length(chk$missing_fns, 0L)
  expect_true(isTRUE(chk$dist_ok))
  expect_true(isTRUE(chk$msf_ok))
  expect_true(isTRUE(chk$inherit_ok))
  expect_null(chk$inherit_error)
  expect_true(is.character(chk$lock_objects_error) && nzchar(chk$lock_objects_error))

  # 驗證基底類別名稱與 lock_objects = FALSE
  dist_cls <- t_distribution_class()
  msf_cls <- t_mixture_same_family_class()
  expect_identical(dist_cls$classname, "torch_Distribution")
  expect_identical(msf_cls$classname, "torch_MixtureSameFamily")
  expect_false(dist_cls$lock_objects)
  expect_false(msf_cls$lock_objects)

  # 驗證不存在的符號會給出明確錯誤
  expect_error(torch_internal_fn("torch_nonexistent_symbol_xyz"), "not available")
})

test_that("all 7 special function wrappers return float64 and match R references", {
  skip_if_no_torch()
  old_th <- torch::torch_get_num_threads()
  torch::torch_set_num_threads(1L)
  on.exit(torch::torch_set_num_threads(old_th), add = TRUE)

  dt <- torch::torch_float64()
  f64 <- function(v) torch::torch_tensor(v, dtype = dt)$clone()

  z <- c(-3.5, -0.4, 0.0, 1.2, 4.0)
  out_lnd <- t_log_ndtr(f64(z))
  out_nd <- t_ndtr(f64(z))
  expect_true(out_lnd$dtype == dt)
  expect_true(out_nd$dtype == dt)
  expect_lt(max(abs(as.numeric(out_lnd) - stats::pnorm(z, log.p = TRUE))), 1e-13)
  expect_lt(max(abs(as.numeric(out_nd) - stats::pnorm(z))), 1e-13)

  p <- c(0.01, 0.25, 0.5, 0.85, 0.995)
  out_ndi <- t_ndtri(f64(p))
  out_lgt <- t_logit(f64(p))
  expect_true(out_ndi$dtype == dt)
  expect_true(out_lgt$dtype == dt)
  expect_lt(max(abs(as.numeric(out_ndi) - stats::qnorm(p))), 1e-12)
  expect_lt(max(abs(as.numeric(out_lgt) - stats::qlogis(p))), 1e-12)

  x_pos <- c(0.5, 2.0, 10.0)
  out_erfcx <- t_erfcx(f64(x_pos))
  expect_true(out_erfcx$dtype == dt)
  # erfcx(x) = exp(x^2) * erfc(x) = 2 * exp(x^2) * pnorm(-sqrt(2) * x)
  ref_erfcx <- 2 * exp(x_pos^2 + stats::pnorm(-sqrt(2) * x_pos, log.p = TRUE))
  expect_lt(max(abs(as.numeric(out_erfcx) - ref_erfcx) / ref_erfcx), 1e-12)

  x_v <- c(0.0, 1.5, -2.0)
  y_v <- c(0.0, 0.25, 1e-8)
  out_xl <- t_xlog1py(f64(x_v), f64(y_v))
  expect_true(out_xl$dtype == dt)
  ref_xl <- ifelse(x_v == 0, 0, x_v * log1p(y_v))
  expect_lt(max(abs(as.numeric(out_xl) - ref_xl)), 1e-14)

  a_v <- c(3.5, 5.0, 10.0)
  p_dim <- 3L
  out_mg <- t_multigammaln(f64(a_v), p_dim)
  expect_true(out_mg$dtype == dt)
  ref_mg <- vapply(
    a_v,
    function(a) {
      p_dim * (p_dim - 1) / 4 * log(pi) +
        sum(lgamma(a + (1 - seq_len(p_dim)) / 2))
    },
    numeric(1)
  )
  expect_lt(max(abs(as.numeric(out_mg) - ref_mg) / abs(ref_mg)), 1e-13)
})

test_that("t_log_ndtr at extreme tail -40 has accurate float64 value and 1st/2nd derivatives", {
  skip_if_no_torch()
  old_th <- torch::torch_get_num_threads()
  torch::torch_set_num_threads(1L)
  on.exit(torch::torch_set_num_threads(old_th), add = TRUE)

  dt <- torch::torch_float64()
  x0 <- -40
  xt <- torch::torch_tensor(x0, dtype = dt, requires_grad = TRUE)

  val_t <- t_log_ndtr(xt)
  g1_t <- torch::autograd_grad(val_t, xt, create_graph = TRUE)[[1L]]
  g2_t <- torch::autograd_grad(g1_t, xt)[[1L]]

  expect_true(val_t$dtype == dt)
  expect_true(g1_t$dtype == dt)
  expect_true(g2_t$dtype == dt)

  val <- as.numeric(val_t)
  g1 <- as.numeric(g1_t)
  g2 <- as.numeric(g2_t)

  expect_true(is.finite(val))
  expect_true(is.finite(g1))
  expect_true(is.finite(g2))

  # 高精度參照：
  # 1) 值：stats::pnorm(-40, log.p = TRUE)
  # 2) 一階導數 h(x) = phi(x)/Phi(x) = exp(dnorm(x, log=TRUE) - pnorm(x, log.p=TRUE))
  # 3) 二階導數 h'(x) = -h(x) * (h(x) + x)，並以 Laplace 連分數無消去算 d(z) = h(-z) - z
  ref_val <- stats::pnorm(x0, log.p = TRUE)
  ref_g1_log <- exp(stats::dnorm(x0, log = TRUE) - stats::pnorm(x0, log.p = TRUE))

  z <- -x0
  cf_tail <- 0
  for (k in 60:2) {
    cf_tail <- k / (z + cf_tail)
  }
  d_mills <- 1 / (z + cf_tail)
  ref_g1_cf <- z + d_mills
  ref_g2_cf <- -ref_g1_cf * d_mills

  expect_lt(abs(ref_g1_log - ref_g1_cf) / abs(ref_g1_cf), 1e-13)

  rel_val <- abs(val - ref_val) / abs(ref_val)
  rel_g1 <- abs(g1 - ref_g1_cf) / abs(ref_g1_cf)
  rel_g2 <- abs(g2 - ref_g2_cf) / abs(ref_g2_cf)

  expect_lte(rel_val, 1e-10)
  expect_lte(rel_g1, 1e-10)
  # 二階導數的容許值是 float64 的極限，不是公式錯（0.5.0 查過）：
  # - 參考值用 mpmath（60 位）核對過：f'' = -0.99937733162140861，連分數的 ref_g2 差 1e-16。
  # - torch 的一階導數是 exp(log phi(x) - log Phi(x))。log Phi(-40) = -804.6 的相對誤差在 eps 等級，
  #   但絕對誤差約 |log Phi| * eps（實測 1.3e-13），經 exp 變成 g1 的相對誤差（實測 1.27e-13）。
  # - f'' = -g1 (g1 + x)，g1 + x = 0.025 是相消：g1 的相對誤差放大 1 + g1 / (g1 + x) = 1604 倍，
  #   預測 2.04e-10，實測 2.05e-10。
  # 所以容許值取 4 * eps * |log Phi(x)| * (1 + g1 / (g1 + x))（這裡約 1.1e-9）。
  # 4 是兩個誤差來源（log Phi 和 log phi，各約 |log| * eps）乘上 2 倍的餘裕
  amp <- 1 + ref_g1_cf / (ref_g1_cf + x0)
  tol_g2 <- 4 * .Machine$double.eps * abs(ref_val) * amp
  expect_lte(rel_g2, tol_g2)
})

test_that("t_ldl_factor/solve and t_lu_factor/solve match R solve() in float64", {
  skip_if_no_torch()
  old_th <- torch::torch_get_num_threads()
  torch::torch_set_num_threads(1L)
  on.exit(torch::torch_set_num_threads(old_th), add = TRUE)

  dt <- torch::torch_float64()
  f64 <- function(v) torch::torch_tensor(v, dtype = dt)$clone()

  set.seed(2026)
  n <- 6L
  m <- matrix(stats::rnorm(n * n), n, n)

  # 1) 對稱正定矩陣（LDL）
  a_spd <- crossprod(m) + diag(n) * 0.5
  b_mat <- matrix(stats::rnorm(n * 3L), n, 3L)
  fac_spd <- t_ldl_factor(f64(a_spd))
  sol_spd <- t_ldl_solve(fac_spd[[1L]], fac_spd[[2L]], f64(b_mat))
  expect_true(sol_spd$dtype == dt)
  ref_spd <- solve(a_spd, b_mat)
  expect_lte(max(abs(as.matrix(sol_spd) - ref_spd)), 1e-12)

  # 2) 對稱不定矩陣（LDL）
  a_indef <- 0.5 * (m + t(m)) + diag(c(2, -3, 1.5, -2.5, 4, -1))
  b_vec <- matrix(stats::rnorm(n), n, 1L)
  fac_indef <- t_ldl_factor(f64(a_indef))
  sol_indef <- t_ldl_solve(fac_indef[[1L]], fac_indef[[2L]], f64(b_vec))
  expect_true(sol_indef$dtype == dt)
  ref_indef <- solve(a_indef, b_vec)
  expect_lte(max(abs(as.matrix(sol_indef) - ref_indef)), 1e-12)

  # 3) 一般非對稱矩陣（LU，單欄與多欄 RHS）
  a_gen <- m + diag(n) * 2.0
  fac_lu <- t_lu_factor(f64(a_gen))
  sol_lu <- t_lu_solve(fac_lu[[1L]], fac_lu[[2L]], f64(b_mat))
  expect_true(sol_lu$dtype == dt)
  ref_lu <- solve(a_gen, b_mat)
  expect_lte(max(abs(as.matrix(sol_lu) - ref_lu)), 1e-12)

  # 4) 批次非對稱矩陣（LU，[3, 4, 4]）
  b_cnt <- 3L
  k <- 4L
  a_arr <- array(0, dim = c(b_cnt, k, k))
  rhs_arr <- array(0, dim = c(b_cnt, k, 2L))
  ref_arr <- array(0, dim = c(b_cnt, k, 2L))
  for (i in seq_len(b_cnt)) {
    ai <- matrix(stats::rnorm(k * k), k, k) + diag(k) * 2.5
    bi <- matrix(stats::rnorm(k * 2L), k, 2L)
    a_arr[i, , ] <- ai
    rhs_arr[i, , ] <- bi
    ref_arr[i, , ] <- solve(ai, bi)
  }
  fac_b <- t_lu_factor(f64(a_arr))
  sol_b <- t_lu_solve(fac_b[[1L]], fac_b[[2L]], f64(rhs_arr))
  expect_true(sol_b$dtype == dt)
  expect_lte(max(abs(as.array(sol_b) - ref_arr)), 1e-12)
})

test_that("new special wrappers (t_xlogy, t_entr, t_gammainc, t_gammaincc) match R in float64", {
  skip_if_no_torch()
  old_th <- torch::torch_get_num_threads()
  torch::torch_set_num_threads(1L)
  on.exit(torch::torch_set_num_threads(old_th), add = TRUE)

  dt <- torch::torch_float64()
  f64 <- function(v) torch::torch_tensor(v, dtype = dt)$clone()

  # t_xlogy: 0 * log(0) == 0 without NaN
  xv <- c(0.0, 0.0, 1.5, 3.0)
  yv <- c(0.0, 2.0, 0.5, 4.0)
  out_xly <- t_xlogy(f64(xv), f64(yv))
  expect_true(out_xly$dtype == dt)
  ref_xly <- ifelse(xv == 0, 0, xv * log(yv))
  expect_lt(max(abs(as.numeric(out_xly) - ref_xly)), 1e-14)

  # t_entr: -x * log(x) with entr(0) == 0
  pv <- c(0.0, 0.1, 0.5, 1.0, 2.5)
  out_ent <- t_entr(f64(pv))
  expect_true(out_ent$dtype == dt)
  ref_ent <- ifelse(pv == 0, 0, -pv * log(pv))
  expect_lt(max(abs(as.numeric(out_ent) - ref_ent)), 1e-14)

})

test_that("t_gammainc and t_gammaincc match R in float64", {
  skip_if_no_torch()
  skip_if_not(lumos_ad_available(), "t_gammainc() and t_gammaincc() are operators of the C++ engine, which is not loaded")
  dt <- torch::torch_float64()
  f64 <- function(v) torch::torch_tensor(v, dtype = dt)$clone()
  av <- c(0.5, 1.0, 2.5, 5.0)
  qv <- c(0.1, 1.0, 3.5, 8.0)
  out_gi <- t_gammainc(f64(av), f64(qv))
  out_gic <- t_gammaincc(f64(av), f64(qv))
  expect_true(out_gi$dtype == dt)
  expect_true(out_gic$dtype == dt)
  expect_lt(max(abs(as.numeric(out_gi) - stats::pgamma(qv, shape = av))), 1e-12)
  expect_lt(max(abs(as.numeric(out_gic) - stats::pgamma(qv, shape = av, lower.tail = FALSE))), 1e-12)
  expect_lt(max(abs(as.numeric(out_gi + out_gic) - 1)), 1e-13)
})

test_that("new linalg wrappers (cholesky_ex, solve_triangular, slogdet, eigh, eigvalsh) match R and support autograd", {
  skip_if_no_torch()
  old_th <- torch::torch_get_num_threads()
  torch::torch_set_num_threads(1L)
  on.exit(torch::torch_set_num_threads(old_th), add = TRUE)

  dt <- torch::torch_float64()
  f64 <- function(v) torch::torch_tensor(v, dtype = dt)$clone()

  set.seed(20261214)
  n <- 5L
  m <- matrix(stats::rnorm(n * n), n, n)
  a_spd <- crossprod(m) + diag(n) * 0.8
  b_mat <- matrix(stats::rnorm(n * 2L), n, 2L)

  # 1) t_cholesky_ex: PD succeeds with info == 0; non-PD returns info > 0 without throwing
  ch_ok <- t_cholesky_ex(f64(a_spd))
  expect_true(ch_ok[[1L]]$dtype == dt)
  expect_equal(as.integer(ch_ok[[2L]]), 0L)
  L_ref <- t(chol(a_spd))
  expect_lt(max(abs(as.matrix(ch_ok[[1L]]) - L_ref)), 1e-12)

  a_bad <- a_spd
  a_bad[1, 1] <- -1.0
  ch_bad <- t_cholesky_ex(f64(a_bad))
  expect_gt(as.integer(ch_bad[[2L]]), 0L)

  # 2) t_solve_triangular: lower & upper, plus autograd through solve
  a_t <- torch::torch_tensor(a_spd, dtype = dt, requires_grad = TRUE)
  L_t <- t_cholesky_ex(a_t)[[1L]]
  sol_y <- t_solve_triangular(L_t, f64(b_mat), upper = FALSE)
  sol_x <- t_solve_triangular(L_t$t(), sol_y, upper = TRUE)
  expect_true(sol_x$dtype == dt)
  expect_lt(max(abs(as.matrix(sol_x) - solve(a_spd, b_mat))), 1e-12)
  g_a <- torch::autograd_grad(sol_x$sum(), a_t)[[1L]]
  expect_true(all(is.finite(as.numeric(g_a))))

  # 3) t_slogdet: positive and negative determinant
  sd_pos <- t_slogdet(f64(a_spd))
  det_ref <- determinant(a_spd, logarithm = TRUE)
  expect_equal(as.numeric(sd_pos[[1L]]), as.numeric(det_ref$sign))
  expect_lt(abs(as.numeric(sd_pos[[2L]]) - as.numeric(det_ref$modulus)), 1e-12)

  a_neg <- a_spd
  a_neg[1, ] <- -a_neg[1, ]
  sd_neg <- t_slogdet(f64(a_neg))
  expect_equal(as.numeric(sd_neg[[1L]]), -1)
  expect_lt(abs(as.numeric(sd_neg[[2L]]) - as.numeric(det_ref$modulus)), 1e-12)

  # 4) t_eigh & t_eigvalsh: match R eigen(symmetric = TRUE)
  eg_ref <- eigen(a_spd, symmetric = TRUE)
  eg_t <- t_eigh(f64(a_spd))
  ev_t <- t_eigvalsh(f64(a_spd))
  expect_true(eg_t[[1L]]$dtype == dt)
  expect_true(ev_t$dtype == dt)
  expect_lt(max(abs(as.numeric(eg_t[[1L]]) - rev(eg_ref$values))), 1e-12)
  expect_lt(max(abs(as.numeric(ev_t) - rev(eg_ref$values))), 1e-12)
  recon <- eg_t[[2L]]$matmul(torch::torch_diag(eg_t[[1L]]))$matmul(eg_t[[2L]]$t())
  expect_lt(max(abs(as.matrix(recon) - a_spd)), 1e-12)
})

test_that("new special and linalg wrappers handle edge cases, batched mixed PD/non-PD, and autograd", {
  skip_if_no_torch()
  old_th <- torch::torch_get_num_threads()
  torch::torch_set_num_threads(1L)
  on.exit(torch::torch_set_num_threads(old_th), add = TRUE)

  dt <- torch::torch_float64()
  f64 <- function(v) torch::torch_tensor(v, dtype = dt)$clone()

  # Edge cases at 0 and 1e-300 + autograd for t_xlogy, t_entr, t_gammainc
  x0 <- f64(c(0, 1e-300, 1e-10, 1, 1e6))
  expect_true(all(is.finite(as.numeric(t_xlogy(x0, x0)))))
  expect_equal(as.numeric(t_xlogy(x0, x0)[1L]), 0)
  expect_true(all(is.finite(as.numeric(t_entr(x0)))))
  expect_equal(as.numeric(t_entr(x0)[1L]), 0)

  if (lumos_ad_available()) {  # t_gammainc() is an operator of the C++ engine
    a_wide <- c(0.05, 0.5, 1.0, 10.0, 50.0)
    x_wide <- c(1e-4, 0.2, 1.0, 12.0, 65.0)
    xt <- torch::torch_tensor(x_wide, dtype = dt, requires_grad = TRUE)
    g_gi <- torch::autograd_grad(t_gammainc(f64(a_wide), xt)$sum(), xt)[[1L]]
    expect_lt(max(abs(as.numeric(g_gi) - stats::dgamma(x_wide, shape = a_wide))), 1e-11)
  }

  # Batched [6, 4, 4] t_cholesky_ex with mixed PD / non-PD slices + left=FALSE solve_triangular
  set.seed(2026)
  B <- 6L; d <- 4L
  A_arr <- array(0, c(B, d, d))
  for (b in seq_len(B)) {
    m <- matrix(stats::rnorm(d * d), d, d)
    A_arr[b, , ] <- crossprod(m) + diag(d) * 0.5
  }
  A_arr[2, 1, 1] <- -2.0
  A_arr[5, , ] <- -A_arr[5, , ]
  ch <- t_cholesky_ex(f64(A_arr))
  expect_identical(as.integer(ch[[2L]]) > 0L, c(FALSE, TRUE, FALSE, FALSE, TRUE, FALSE))

  A_t <- torch::torch_tensor(A_arr[c(1, 3, 4, 6), , ], dtype = dt, requires_grad = TRUE)
  L_t <- t_cholesky_ex(A_t)[[1L]]
  rhs_r <- f64(array(stats::rnorm(4 * 2 * d), c(4, 2, d)))
  sol_r <- t_solve_triangular(L_t, rhs_r, upper = FALSE, left = FALSE)
  expect_lt(as.numeric((torch::torch_matmul(sol_r, L_t) - rhs_r)$abs()$max()), 1e-12)
  g_A <- torch::autograd_grad((sol_r$sum() + t_slogdet(A_t)[[2L]]$sum() + t_eigh(A_t)[[1L]]$sum()), A_t)[[1L]]
  expect_true(all(is.finite(as.numeric(g_A))))
})

test_that("special, linalg, and solver primitives preserve CUDA float64 device and accuracy", {
  skip_if_no_torch()
  skip_if_not(torch::cuda_is_available(), "CUDA GPU not available")

  dev <- torch::torch_device("cuda")
  dt <- torch::torch_float64()
  f64g <- function(v) torch::torch_tensor(v, dtype = dt, device = dev)

  # Special functions on CUDA float64
  xv <- c(0, 1e-300, 0.5, 2.0)
  yv <- c(0, 1e-300, 1.5, 4.0)
  ox <- t_xlogy(f64g(xv), f64g(yv))
  oe <- t_entr(f64g(xv))
  expect_identical(ox$device$type, "cuda")
  expect_true(ox$dtype == dt)
  expect_lt(max(abs(as.numeric(ox$to(device = "cpu")) - ifelse(xv == 0, 0, xv * log(yv)))), 1e-13)
  expect_lt(max(abs(as.numeric(oe$to(device = "cpu")) - ifelse(xv == 0, 0, -xv * log(xv)))), 1e-13)

  av <- c(0.5, 1.0, 5.0, 20.0)
  qv <- c(0.1, 1.0, 6.0, 25.0)
  gi <- t_gammainc(f64g(av), f64g(qv))
  gic <- t_gammaincc(f64g(av), f64g(qv))
  expect_identical(gi$device$type, "cuda")
  expect_lt(max(abs(as.numeric(gi$to(device = "cpu")) - stats::pgamma(qv, shape = av))), 1e-12)
  expect_lt(max(abs(as.numeric(gic$to(device = "cpu")) - stats::pgamma(qv, shape = av, lower.tail = FALSE))), 1e-12)

  # Batched linalg on CUDA float64 with autograd
  set.seed(2026)
  B <- 4L; d <- 4L
  A_arr <- array(0, c(B, d, d))
  for (b in seq_len(B)) {
    m <- matrix(stats::rnorm(d * d), d, d)
    A_arr[b, , ] <- crossprod(m) + diag(d) * 0.6
  }
  A_g <- torch::torch_tensor(A_arr, dtype = dt, device = dev, requires_grad = TRUE)
  L_g <- t_cholesky_ex(A_g)[[1L]]
  rhs_g <- f64g(array(stats::rnorm(B * d * 2), c(B, d, 2)))
  sol_g <- t_solve_triangular(L_g, rhs_g, upper = FALSE)
  expect_identical(sol_g$device$type, "cuda")
  expect_lt(as.numeric((torch::torch_matmul(L_g, sol_g) - rhs_g)$abs()$max()$to(device = "cpu")), 1e-12)
  sd_g <- t_slogdet(A_g)
  ev_g <- t_eigvalsh(A_g)
  g_A <- torch::autograd_grad((sol_g$sum() + sd_g[[2L]]$sum() + ev_g$sum()), A_g)[[1L]]
  expect_identical(g_A$device$type, "cuda")
  expect_true(all(is.finite(as.numeric(g_A$to(device = "cpu")))))
})
