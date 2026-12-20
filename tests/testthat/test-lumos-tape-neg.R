# 一元負號 -x 在 R torch 是 torch_zeros_like(x) - x：錄帶時 zeros_like 的結果成了固定形狀的常數，換 batch 形狀重播就壞。
# lumos 的密度與 bijector 一律用 x$neg()，錄一次就能在任何 batch 形狀重播（jaba.torch 直接重用它們的前提）。
skip_if_no_ad_tape <- function() {
  skip_if_not(torch::torch_is_installed(), "torch not installed")
  skip_if_not(lumos_ad_available(), "lumos built without the function transforms or against another torch")
}
f64t <- function(x) torch::torch_tensor(x, dtype = torch::torch_float64())

test_that("densities and bijectors recorded at one batch size replay at others", {
  skip_if_no_ad_tape()
  fs <- list(
    probit = function(x, e) td_bern_probit(x, e)$sum(),
    cloglog = function(x, e) td_bern_cloglog(x, e * 4)$sum(),
    norm_core = function(x, e) td_norm_core(x, e, e$exp())$sum(),
    norm_trunc = function(x, e) td_norm_trunc(x * 0.1, e * 0.1, e$exp(), lo = -0.5, hi = 0.5)$sum(),
    log_ndtr_diff = function(x, e) td_log_ndtr_diff_safe(e - 1, e + x + 0.5, e * 0, e$exp())$sum(),
    nbinom = function(x, e) td_nbinom_log(x * 3, e, e * 0.5)$sum(),
    log1mexp = function(x, e) td_log1mexp((e$abs() + 0.1)$neg())$sum(),
    unit = function(x, e) lumos_bijector_unit(e)$jac,
    bounds = function(x, e) lumos_bijector_bounds(e, -1, 2)$jac
  )
  set.seed(3)
  for (nm in names(fs)) {
    e5 <- f64t(rnorm(5))$requires_grad_(TRUE)
    x5 <- f64t(rbinom(5, 1, 0.5))
    tp <- lumos_tape(fs[[nm]], list(x5, e5))
    for (n in c(1L, 7L, 12L)) {
      en <- f64t(rnorm(n))
      xn <- f64t(rbinom(n, 1, 0.5))
      expect_equal(as.numeric(tp(xn, en)), as.numeric(fs[[nm]](xn, en)), tolerance = 1e-12, info = paste(nm, n))
    }
  }
})
