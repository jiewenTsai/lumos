# 純 float64 的 torch 對數密度與設限／截斷原語（T3a 核心零件，對齊 audit_Z6 與 distributions.md §2）。
# 慣例：
# - 所有函數回傳 float64（torch_float64()）張量，且支援一階與二階 autograd_grad(..., create_graph = TRUE)。
# - 絕不將 R 純量置於張量運算左側，所有常數一律以 td_scalar() 封裝為 0 維 float64 張量。
# - 所有 torch_where 分支皆採雙重遮罩，確保非作用分支不出現 Inf/NaN 而污染反傳梯度。

td_device_of <- function(...) {
  args <- list(...)
  for (a in args) {
    if (inherits(a, "torch_tensor")) return(a$device)
  }
  NULL
}

td_scalar <- function(val, device = NULL) {
  if (is.null(device)) {
    torch::torch_scalar_tensor(as.numeric(val), dtype = torch::torch_float64())
  } else {
    torch::torch_scalar_tensor(as.numeric(val), dtype = torch::torch_float64(), device = device)
  }
}

td_as_f64 <- function(x, device = NULL) {
  dt <- torch::torch_float64()
  if (inherits(x, "torch_tensor")) {
    if (!is.null(device) && x$device != device) {
      x$to(dtype = dt, device = device)
    } else if (x$dtype == dt) {
      x
    } else {
      x$to(dtype = dt)
    }
  } else {
    if (is.integer(x) || is.logical(x)) {
      storage.mode(x) <- "double"
    }
    if (is.null(device)) {
      torch::torch_tensor(x, dtype = dt)$clone()
    } else {
      torch::torch_tensor(x, dtype = dt, device = device)$clone()
    }
  }
}

td_as_long <- function(x, device = NULL) {
  dt <- torch::torch_long()
  if (inherits(x, "torch_tensor")) {
    if (!is.null(device) && x$device != device) {
      x$to(dtype = dt, device = device)
    } else if (x$dtype == dt) {
      x
    } else {
      x$to(dtype = dt)
    }
  } else {
    if (is.null(device)) {
      torch::torch_tensor(as.integer(x), dtype = dt)$clone()
    } else {
      torch::torch_tensor(as.integer(x), dtype = dt, device = device)$clone()
    }
  }
}

# 穩定計算 log(1 - exp(a))（a < 0），依 Mächler (2012) 在 -log(2) 分段並以雙重 where 防 NaN 反傳
td_log1mexp <- function(a) {
  av <- td_as_f64(a)
  cut <- td_scalar(-log(2), device = av$device)
  mask <- av >= cut
  a_hi <- torch::torch_where(mask, av, cut)
  a_lo <- torch::torch_where(mask, cut, av)
  torch::torch_where(
    mask,
    torch::torch_log(torch::torch_expm1(a_hi)$neg()),
    torch::torch_log1p(torch::torch_exp(a_lo)$neg())
  )
}

# 標準常態對數密度（內部共用核心）
td_norm_core <- function(xv, meanv, sdv) {
  dev <- td_device_of(xv, meanv, sdv)
  half <- td_scalar(0.5, device = dev)
  half_log2pi <- td_scalar(0.5 * log(2 * pi), device = dev)
  z <- (xv - meanv) / sdv
  (z * z)$neg() * half - torch::torch_log(sdv) - half_log2pi
}

# 穩定計算 log(Phi((hi - mean) / sd) - Phi((lo - mean) / sd))，支援 ±Inf 邊界與一／二階 autograd
td_log_ndtr_diff_safe <- function(lo, hi, mean, sd) {
  dev <- td_device_of(lo, hi, mean, sd)
  # 不先 torch_broadcast_tensors()：展開後的形狀會被 lumos_tape 當常數錄下，換 batch 形狀就不能重播。
  # 下面每一步的 torch_where／四則運算都會自己廣播，結果形狀相同
  lov <- td_as_f64(lo, device = dev)
  hiv <- td_as_f64(hi, device = dev)
  meanv <- td_as_f64(mean, device = dev)
  sdv <- td_as_f64(sd, device = dev)

  zero <- td_scalar(0, device = dev)
  one <- td_scalar(1, device = dev)

  lo_inf <- torch::torch_isneginf(lov)
  hi_inf <- torch::torch_isposinf(hiv)
  both_inf <- lo_inf & hi_inf
  only_hi <- lo_inf & (!hi_inf)
  only_lo <- (!lo_inf) & hi_inf
  both_fin <- (!lo_inf) & (!hi_inf)

  # 在除以 sd 之前先將 ±Inf 換為有限常數，避免反傳對 sd 出現 0 * Inf = NaN
  lov_safe <- torch::torch_where(lo_inf, meanv$detach(), lov)
  hiv_safe <- torch::torch_where(hi_inf, meanv$detach() + one, hiv)

  z_lo <- (lov_safe - meanv) / sdv
  z_hi <- (hiv_safe - meanv) / sdv

  z_lo_only <- torch::torch_where(only_lo, z_lo, zero)
  z_hi_only <- torch::torch_where(only_hi, z_hi, zero)

  # 兩端皆有限時確保非作用位置維持嚴格 a < b（0 < 1）
  a_fin <- torch::torch_where(both_fin, z_lo, zero)
  b_fin <- torch::torch_where(both_fin, z_hi, one)

  # 利用對稱性 Phi(b) - Phi(a) = Phi(-a) - Phi(-b)，當 a + b > 0 時翻轉到左半以避免 log_ndtr 下溢為 0
  flip <- (a_fin + b_fin) > zero
  hi_arg <- torch::torch_where(flip, a_fin$neg(), b_fin)
  lo_arg <- torch::torch_where(flip, b_fin$neg(), a_fin)

  log_hi <- t_log_ndtr(hi_arg)
  log_lo <- t_log_ndtr(lo_arg)
  ll_fin <- log_hi + td_log1mexp(log_lo - log_hi)

  ll_only_hi <- t_log_ndtr(z_hi_only)
  ll_only_lo <- t_log_ndtr(z_lo_only$neg())

  torch::torch_where(
    both_inf,
    zero,
    torch::torch_where(
      only_hi,
      ll_only_hi,
      torch::torch_where(only_lo, ll_only_lo, ll_fin)
    )
  )
}

# ---- 1. 二元 probit：x * log Phi(eta) + (1 - x) * log Phi(-eta) ----

td_bern_probit <- function(x, eta) {
  dev <- td_device_of(x, eta)
  xv <- td_as_f64(x, device = dev)
  ev <- td_as_f64(eta, device = dev)
  one <- td_scalar(1, device = dev)
  xv * t_log_ndtr(ev) + (one - xv) * t_log_ndtr(ev$neg())
}

# ---- 2. 二元 cloglog：p = 1 - exp(-exp(eta)) ----

td_bern_cloglog <- function(x, eta) {
  dev <- td_device_of(x, eta)
  xv <- td_as_f64(x, device = dev)
  ev <- td_as_f64(eta, device = dev)
  zero <- td_scalar(0, device = dev)
  one <- td_scalar(1, device = dev)
  half <- td_scalar(0.5, device = dev)
  inv24 <- td_scalar(1 / 24, device = dev)
  cut_left <- td_scalar(-9, device = dev)
  cut_mid <- td_scalar(log(log(2)), device = dev)
  cut_sat <- td_scalar(3.65, device = dev)

  is_left <- ev < cut_left
  is_sat <- ev > cut_sat
  is_right <- ev > cut_mid

  # 左尾 eta < -9：u = exp(eta) < 1.24e-4，展開式 eta - u/2 + u^2/24 之餘項 < 1e-19，無消去誤差
  e_left <- torch::torch_where(is_left, ev, cut_left)
  u_left <- torch::torch_exp(e_left)
  lp_left <- e_left - u_left * half + (u_left * u_left) * inv24

  # 中段 -9 <= eta <= log(log(2))：log(-expm1(-exp(eta)))
  e_mid <- torch::torch_clamp(ev, min = cut_left, max = cut_mid)
  lp_mid <- torch::torch_log(torch::torch_expm1(torch::torch_exp(e_mid)$neg())$neg())

  # 右尾 log(log(2)) < eta <= 3.65：log1p(-exp(-exp(eta)))；eta > 3.65 已飽和為常數 0
  e_right <- torch::torch_clamp(ev, min = cut_mid, max = cut_sat)
  lp_right <- torch::torch_log1p(torch::torch_exp(torch::torch_exp(e_right)$neg())$neg())

  log_p <- torch::torch_where(
    is_left,
    lp_left,
    torch::torch_where(is_sat, zero, torch::torch_where(is_right, lp_right, lp_mid))
  )
  # x == 1 時第二項必須為 0，避免 eta 很大時出現 0 * Inf = NaN
  ev_zero_safe <- torch::torch_where(xv == one, zero, ev)
  term2 <- torch::torch_where(xv == one, zero, (one - xv) * torch::torch_exp(ev_zero_safe))
  xv * log_p - term2
}

# ---- 3. Poisson log-link：x * log_lambda - exp(log_lambda) - lgamma(x + 1) ----

td_pois_log <- function(x, log_lambda) {
  dev <- td_device_of(x, log_lambda)
  xv <- td_as_f64(x, device = dev)
  lv <- td_as_f64(log_lambda, device = dev)
  one <- td_scalar(1, device = dev)
  xv * lv - torch::torch_exp(lv) - torch::torch_lgamma(xv + one)
}

# ---- 4. 負二項（log_mu, log_size）：對齊 stats::dnbinom(x, size = exp(log_size), mu = exp(log_mu), log = TRUE) ----

td_nbinom_log <- function(x, log_mu, log_size) {
  dev <- td_device_of(x, log_mu, log_size)
  xv <- td_as_f64(x, device = dev)
  lm <- td_as_f64(log_mu, device = dev)
  ls <- td_as_f64(log_size, device = dev)
  one <- td_scalar(1, device = dev)
  zero <- td_scalar(0, device = dev)
  size <- torch::torch_exp(ls)
  # 以 logaddexp(0, diff) 直接算 -log(1 + exp(diff))，避開 softplus(threshold=20) 截斷與相減消去
  log_p_size <- torch::torch_logaddexp(zero, lm - ls)$neg()
  log_p_mu <- torch::torch_logaddexp(zero, ls - lm)$neg()
  torch::torch_lgamma(xv + size) -
    torch::torch_lgamma(size) -
    torch::torch_lgamma(xv + one) +
    size * log_p_size +
    xv * log_p_mu
}

# ---- 5. 截斷常態：N(mean, sd^2) 截斷於 [lo, hi] ----

td_norm_trunc <- function(x, mean, sd, lo = -Inf, hi = Inf) {
  dev <- td_device_of(x, mean, sd, lo, hi)
  xv <- td_as_f64(x, device = dev)
  meanv <- td_as_f64(mean, device = dev)
  sdv <- td_as_f64(sd, device = dev)
  lov <- td_as_f64(lo, device = dev)
  hiv <- td_as_f64(hi, device = dev)

  # 隱式廣播（見 td_log_ndtr_diff_safe()）：不展開成固定形狀，lumos_tape 錄一次可換 batch 形狀重播

  ll_base <- td_norm_core(xv, meanv, sdv)
  log_mass <- td_log_ndtr_diff_safe(lov, hiv, meanv, sdv)
  ll_std <- ll_base - log_mass

  # 極窄區間（b - a < 0.05）改走 6 點局部中心化 Gauss-Legendre 公式，消去 -0.5 * mid^2 大數相消
  zero <- td_scalar(0, device = dev)
  half <- td_scalar(0.5, device = dev)
  c001 <- td_scalar(0.01, device = dev)
  c005 <- td_scalar(0.05, device = dev)
  c0005 <- td_scalar(0.005, device = dev)
  lo_fin <- torch::torch_isfinite(lov)
  hi_fin <- torch::torch_isfinite(hiv)
  lo_safe <- torch::torch_where(lo_fin, lov, meanv$detach())
  hi_safe <- torch::torch_where(hi_fin, hiv, meanv$detach() + c001)
  a_raw <- (lo_safe - meanv) / sdv
  b_raw <- (hi_safe - meanv) / sdv
  z_raw <- (xv - meanv) / sdv
  width_raw <- b_raw - a_raw
  is_narrow <- lo_fin & hi_fin & (width_raw < c005) & (width_raw > zero)

  a_n <- torch::torch_where(is_narrow, a_raw, zero)
  b_n <- torch::torch_where(is_narrow, b_raw, c001)
  z_n <- torch::torch_where(is_narrow, z_raw, c0005)
  mid <- (a_n + b_n) * half
  half_w <- (b_n - a_n) * half

  gl_nodes <- td_as_f64(c(
    -0.93246951420315202781, -0.66120938646626451366, -0.23861918608319690863,
     0.23861918608319690863,  0.66120938646626451366,  0.93246951420315202781
  ), device = dev)
  gl_log_w <- td_as_f64(log(c(
    0.17132449237917034504, 0.36076157304813860757, 0.46791393457269104739,
    0.46791393457269104739, 0.36076157304813860757, 0.17132449237917034504
  )), device = dev)
  d_k <- half_w$unsqueeze(-1L) * gl_nodes
  log_sum_w <- torch::torch_logsumexp(
    gl_log_w - mid$unsqueeze(-1L) * d_k - (d_k * d_k) * half,
    dim = -1L
  )
  ll_narrow <- half$neg() * ((z_n - mid) * (z_n + mid)) - torch::torch_log(sdv) - torch::torch_log(half_w) - log_sum_w

  ll <- torch::torch_where(is_narrow, ll_narrow, ll_std)
  out_of_bounds <- (xv < lov) | (xv > hiv)
  torch::torch_where(out_of_bounds, td_scalar(-Inf, device = dev), ll)
}

# ---- 6. 左右／區間設限常態：status = 0 觀測、1 右設限、-1 左設限、2 區間設限 ----

td_norm_cens <- function(x, mean, sd, lo = -Inf, hi = Inf, status) {
  dev <- td_device_of(x, mean, sd, lo, hi, status)
  xv <- td_as_f64(x, device = dev)
  meanv <- td_as_f64(mean, device = dev)
  sdv <- td_as_f64(sd, device = dev)
  lov <- td_as_f64(lo, device = dev)
  hiv <- td_as_f64(hi, device = dev)
  stv <- td_as_long(status, device = dev)

  # 錄製中（lumos_tape）而且資料是錄製的輸入時，值在重播時才知道：不讀回 R 檢查（讀了會被 tape 拒收）
  recording_dyn <- function(t) identical(.Call(C_lumos_tape_is_dyn, t), 1L)
  st_dyn <- inherits(status, "torch_tensor") && recording_dyn(status)
  x_dyn <- inherits(x, "torch_tensor") && recording_dyn(x)
  if (!identical(stv$device$type, "meta") && !st_dyn) {
    st_vals <- as.integer(as.array(stv$to(device = "cpu")))
    if (any(is.na(st_vals) | !(st_vals %in% c(-1L, 0L, 1L, 2L)))) {
      stop("lumos: td_norm_cens() `status` must contain only -1, 0, 1, or 2", call. = FALSE)
    }
  }

  # 隱式廣播（見 td_log_ndtr_diff_safe()）

  zero <- td_scalar(0, device = dev)
  one <- td_scalar(1, device = dev)
  is_obs <- stv == 0L
  is_right <- stv == 1L
  is_left <- stv == -1L
  is_int <- stv == 2L

  x_fin <- torch::torch_isfinite(xv)
  if (!identical(xv$device$type, "meta") && !x_dyn && !st_dyn && isTRUE(as.logical((is_obs & (!x_fin))$any()$item()))) {
    stop("lumos: td_norm_cens() observed rows (status == 0) must have finite x", call. = FALSE)
  }
  anchor <- meanv$detach()

  # 各分支在進入除法前各自清理非作用列與無界設限門檻，避免 0 * Inf = NaN 毒害反傳
  x_obs <- torch::torch_where(is_obs, xv, anchor)

  c_right_raw <- torch::torch_where(x_fin, xv, lov)
  right_unbounded <- is_right & torch::torch_isneginf(c_right_raw)
  c_right <- torch::torch_where(is_right & (!right_unbounded), c_right_raw, anchor)

  c_left_raw <- torch::torch_where(x_fin, xv, hiv)
  left_unbounded <- is_left & torch::torch_isposinf(c_left_raw)
  c_left <- torch::torch_where(is_left & (!left_unbounded), c_left_raw, anchor)

  lo_int <- torch::torch_where(is_int, lov, anchor)
  hi_int <- torch::torch_where(is_int, hiv, anchor + one)

  ll_obs <- td_norm_core(x_obs, meanv, sdv)
  ll_right <- torch::torch_where(right_unbounded, zero, t_log_ndtr((meanv - c_right) / sdv))
  ll_left <- torch::torch_where(left_unbounded, zero, t_log_ndtr((c_left - meanv) / sdv))
  ll_int <- td_log_ndtr_diff_safe(lo_int, hi_int, meanv, sdv)

  torch::torch_where(
    is_obs,
    ll_obs,
    torch::torch_where(
      is_right,
      ll_right,
      torch::torch_where(is_left, ll_left, ll_int)
    )
  )
}

# ---- 7. 多變量常態（批次 Cholesky，低三角 L 滿足 Sigma = L %*% t(L)，支援每列 [R, m]）----

td_mnorm_rows <- function(x, mu, sigma_chol) {
  dev <- td_device_of(x, mu, sigma_chol)
  xv <- td_as_f64(x, device = dev)
  muv <- td_as_f64(mu, device = dev)
  lv <- td_as_f64(sigma_chol, device = dev)

  if (lv$ndim < 2L || lv$size(-1L) != lv$size(-2L)) {
    stop("lumos: td_mnorm_rows() `sigma_chol` must be a square (batched) matrix [..., m, m]", call. = FALSE)
  }
  r <- xv - muv
  m <- r$size(-1L)
  if (lv$size(-1L) != m) {
    stop("lumos: td_mnorm_rows() last dimension of `x - mu` must match `sigma_chol`", call. = FALSE)
  }

  half <- td_scalar(0.5, device = dev)
  c_const <- td_scalar(-0.5 * as.numeric(m) * log(2 * pi), device = dev)

  if (lv$ndim == 2L && r$ndim == 2L) {
    # 共用 [m, m] Cholesky 與 [R, m] 觀測：單次三角求解 L Z^T = R^T，免展開 [R, m, m]
    z_t <- torch::linalg_solve_triangular(lv, r$transpose(-1L, -2L), upper = FALSE)
    quad <- (z_t * z_t)$sum(dim = -2L)
  } else {
    sol <- torch::linalg_solve_triangular(lv, r$unsqueeze(-1L), upper = FALSE)$squeeze(-1L)
    quad <- (sol * sol)$sum(dim = -1L)
  }

  log_det_half <- torch::torch_diagonal(lv, dim1 = -2L, dim2 = -1L)$log()$sum(dim = -1L)
  c_const - log_det_half - quad * half
}
