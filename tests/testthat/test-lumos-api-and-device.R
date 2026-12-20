test_that("lumos error prefixes and device propagation work", {
  skip_if_not_installed("torch")
  torch::torch_set_num_threads(1L)

  # 1. Clean lumos: error prefixes across internal / densities
  expect_error(torch_internal_fn(""), "^lumos:")
  expect_error(td_norm_cens(x = 1.0, mean = 0.0, sd = 1.0, status = 99L), "^lumos:")

  # 2. Device propagation on non-CPU (meta device) across td_* density primitives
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
  }
})
