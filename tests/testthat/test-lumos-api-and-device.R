test_that("lumos primary lumos_* API, backward-compatible jaba_* aliases, error prefixes, and device propagation work", {
  skip_if_not_installed("torch")
  torch::torch_set_num_threads(1L)

  # 1. lumos_laplace_normal, lumos_signed_mixture, lumos_latent_marginal, lumos_outer_marginal, lumos_posterior
  ln <- lumos_laplace_normal(loc = c(1.0, -0.5), scale = c(0.4, 0.8))
  expect_s3_class(ln, "lumos_laplace_normal")
  expect_s3_class(ln, "jaba_laplace_normal")
  s_ln <- ln$rsample(5L)
  expect_equal(as.integer(s_ln$shape), c(5L, 2L))

  sm <- lumos_signed_mixture(
    weights = c(1.2, -0.2),
    locs = c(0.0, 0.5),
    scales = c(1.0, 0.8),
    sir_weights = c(0.85, 0.15)
  )
  expect_s3_class(sm, "lumos_signed_mixture")
  expect_s3_class(sm, "jaba_signed_mixture")
  expect_error(sm$rsample(), "^lumos:")

  lm_d <- lumos_latent_marginal(weights = c(0.4, 0.6), locs = c(-1, 1), scales = c(0.5, 0.5))
  expect_s3_class(lm_d, "lumos_latent_marginal")
  expect_s3_class(lm_d, "jaba_latent_marginal")

  om <- lumos_outer_marginal(nodes = c(-1, 0, 1), weights = c(0.25, 0.5, 0.25), scales = c(0.4, 0.4, 0.4))
  expect_s3_class(om, "lumos_outer_marginal")
  expect_s3_class(om, "jaba_outer_marginal")

  post <- lumos_posterior(
    phi_nodes = matrix(c(-0.5, 0.0, 0.5), ncol = 1L),
    phi_weights = c(0.2, 0.6, 0.2),
    phi_names = "theta",
    phi_scales = list(c(0.2, 0.2, 0.2))
  )
  expect_s3_class(post, "lumos_posterior")
  expect_s3_class(post, "jaba_posterior")
  expect_equal(lumos_qpost(post, 0.5, par = "theta"), 0.0, tolerance = 1e-6)
  expect_equal(lumos_ppost(post, 0.0, par = "theta"), 0.5, tolerance = 1e-6)
  expect_gt(lumos_dpost(post, 0.0, par = "theta"), lumos_dpost(post, 2.0, par = "theta"))
  expect_length(lumos_rpost(post, n = 25L, par = "theta"), 25L)

  # 2. Clean lumos: error prefixes across internal / densities / post
  expect_error(torch_internal_fn(""), "^lumos:")
  expect_error(td_norm_cens(x = 1.0, mean = 0.0, sd = 1.0, status = 99L), "^lumos:")
  expect_error(post$marginal("nonexistent"), "^lumos:")

  # 3. Device propagation on non-CPU (meta device) across td_* density primitives
  x_meta <- torch::torch_empty(4L, dtype = torch::torch_float64(), device = "meta")
  e_meta <- torch::torch_empty(4L, dtype = torch::torch_float64(), device = "meta")
  s_meta <- torch::torch_empty(4L, dtype = torch::torch_float64(), device = "meta")
  st_meta <- torch::torch_empty(4L, dtype = torch::torch_long(), device = "meta")

  expect_equal(td_device_of(1.0, x_meta)$type, "meta")
  expect_equal(td_scalar(1.0, device = "meta")$device$type, "meta")
  expect_equal(td_as_f64(c(1, 2), device = "meta")$device$type, "meta")
  expect_equal(td_as_long(c(1L, 2L), device = "meta")$device$type, "meta")
  expect_equal(td_norm_core(x_meta, e_meta, s_meta)$device$type, "meta")
  expect_equal(td_bern_probit(x_meta, e_meta)$device$type, "meta")
  expect_equal(td_pois_log(x_meta, e_meta)$device$type, "meta")
  expect_equal(td_nbinom_log(x_meta, e_meta, s_meta)$device$type, "meta")

  if (torch::cuda_is_available()) {
    xc <- torch::torch_tensor(c(0, 1), dtype = torch::torch_float64(), device = "cuda")
    ec <- torch::torch_tensor(c(-0.5, 0.8), dtype = torch::torch_float64(), device = "cuda")
    expect_equal(td_bern_cloglog(xc, ec)$device$type, "cuda")
    ln_c <- lumos_laplace_normal(loc = ec, scale = torch::torch_ones_like(ec))
    expect_equal(ln_c$rsample(3L)$device$type, "cuda")
  }
})
