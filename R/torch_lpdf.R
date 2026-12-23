# 逐元素的對數密度表與連結函數表（float64，可錄製）。名稱與引數名照 BUGS／jaba.ir 的慣例（dnorm(x, mean, sd)、
# dgamma(x, shape, scale)、dinvgamma(x, shape, rate) 等）。引數都是可以互相廣播的張量，回傳每個元素的對數密度。
# 可錄製（lumos_tape() 換一組大小重播仍然正確）：不讀張量的形狀，一元負號一律寫成 $neg()
# （R 的 torch 把 -x 算成 zeros_like(x) - x，錄下來會把大小記成常數）。支撐外回傳 -Inf，梯度是 0。

lumos_lpdf <- function() {
  k <- function(v) torch::torch_scalar_tensor(v, dtype = torch::torch_float64())
  w <- torch::torch_where
  ln <- torch::torch_log
  lg <- torch::torch_lgamma
  sp <- torch::nnf_softplus
  half_log2pi <- 0.5 * log(2 * pi)
  lchoose_t <- function(n, x) lg(n + 1) - lg(x + 1) - lg(n - x + 1)
  # 機率在 (0, 1) 內才取對數；p = 0、p = 1 與超出範圍另外處理
  p_in <- function(p) w((p > 0) & (p < 1), p, k(0.5))
  list(
    dnorm = function(x, mean, sd) {
      z <- (x - mean) / sd
      (z * z) * (-0.5) - ln(sd) - half_log2pi
    },
    dunif = function(x, min, max) w((x < min) | (x > max) | (max <= min), k(-Inf), x * 0 - ln(max - min)),
    dlnorm = function(x, meanlog, sdlog) {
      pos <- x > 0
      lx <- ln(w(pos, x, k(1)))
      z <- (lx - meanlog) / sdlog
      w(pos, (z * z) * (-0.5) - lx - ln(sdlog) - half_log2pi, k(-Inf))
    },
    dexp = function(x, rate) w(x >= 0, ln(rate) - rate * x, k(-Inf)),
    dpc_sd = function(x, u, alpha) {
      lam <- ln(alpha)$neg() / u
      w(x >= 0, ln(lam) - lam * x, k(-Inf))
    },
    dpc_prec = function(x, u, alpha) {
      lam <- ln(alpha)$neg() / u
      pos <- x > 0
      xs <- w(pos, x, k(1))
      w(pos, ln(lam * 0.5) - ln(xs) * 1.5 - lam / xs$sqrt(), k(-Inf))
    },
    dbern = function(x, prob) {
      ps <- p_in(prob)
      lp <- w(prob == 0, w(x == 0, k(0), k(-Inf)), w(prob == 1, w(x == 1, k(0), k(-Inf)),
        x * ln(ps) + (x * (-1) + 1) * ln(ps * (-1) + 1)))
      w((prob >= 0) & (prob <= 1), lp, k(-Inf))
    },
    dbern_logit = function(x, size = 1, eta) x * eta - sp(eta),
    dbern_probit = function(x, size = 1, eta) x * t_log_ndtr(eta) + (x * (-1) + 1) * t_log_ndtr(eta$neg()),
    dbern_cloglog = function(x, size = 1, eta) td_bern_cloglog(x, eta),
    dbin = function(x, prob, size) {
      ps <- p_in(prob)
      lp <- w(prob == 0, w(x == 0, k(0), k(-Inf)), w(prob == 1, w(x == size, k(0), k(-Inf)),
        lchoose_t(size, x) + x * ln(ps) + (size - x) * ln(ps * (-1) + 1)))
      w((prob >= 0) & (prob <= 1), lp, k(-Inf))
    },
    dbin_logit = function(x, size, eta) lchoose_t(size, x) + x * eta - size * sp(eta),
    dbin_probit = function(x, size, eta) {
      lchoose_t(size, x) + x * t_log_ndtr(eta) + (size - x) * t_log_ndtr(eta$neg())
    },
    dbin_cloglog = function(x, size, eta) {
      rem <- size - x
      none <- rem == 0
      lchoose_t(size, x) + x * td_bern_cloglog(k(1), eta) - w(none, k(0), rem * torch::torch_exp(w(none, k(0), eta)))
    },
    dpois = function(x, lambda) {
      pos <- lambda > 0
      ls <- w(pos, lambda, k(1))
      w(lambda < 0, k(-Inf), w(pos, x * ln(ls) - ls - lg(x + 1), w(x == 0, k(0), k(-Inf))))
    },
    dpois_log = function(x, log_lambda) x * log_lambda - torch::torch_exp(log_lambda) - lg(x + 1),
    dzipois = function(x, lambda, zi) {
      pos <- lambda > 0
      ls <- w(pos, lambda, k(1))
      log_p <- w(pos, x * ln(ls) - ls - lg(x + 1), k(-Inf))
      # zi = 0 or 1: the log is taken at a safe value and -Inf put back by where (else 0 * Inf = NaN in the gradient)
      lz <- w(zi > 0, ln(w(zi > 0, zi, k(0.5))), k(-Inf))
      rest <- w(zi < 1, ln(w(zi < 1, zi * (-1) + 1, k(0.5))), k(-Inf))
      w(x == 0, torch::torch_logaddexp(lz + lambda * 0, rest - lambda), rest + log_p)
    },
    dnegbin = function(x, prob, size) {
      ps <- p_in(prob)
      lp <- w(prob == 1, w(x == 0, k(0), k(-Inf)),
        lg(x + size) - lg(size) - lg(x + 1) + size * ln(ps) + x * ln(ps * (-1) + 1))
      w((prob > 0) & (prob <= 1), lp, k(-Inf))
    },
    dgamma = function(x, shape, scale) {
      pos <- x > 0
      xs <- w(pos, x, k(1))
      w(pos, (shape * ln(scale))$neg() - lg(shape) + (shape - 1) * ln(xs) - xs / scale, k(-Inf))
    },
    dinvgamma = function(x, shape, rate) {
      pos <- x > 0
      xs <- w(pos, x, k(1))
      sc <- rate$reciprocal()
      w(pos, shape * ln(sc) - lg(shape) - (shape + 1) * ln(xs) - sc / xs, k(-Inf))
    },
    dbeta = function(x, shape1, shape2) {
      ok <- (x > 0) & (x < 1)
      xs <- w(ok, x, k(0.5))
      w(ok, lg(shape1 + shape2) - lg(shape1) - lg(shape2) + (shape1 - 1) * ln(xs) + (shape2 - 1) * ln(xs * (-1) + 1), k(-Inf))
    },
    dt = function(x, df, mu, sigma) {
      z <- (x - mu) / sigma
      lg((df + 1) * 0.5) - lg(df * 0.5) - ln(df * pi) * 0.5 - (df + 1) * 0.5 * torch::torch_log1p((z * z) / df) - ln(sigma)
    },
    dweib = function(x, shape, scale) {
      pos <- x > 0
      us <- w(pos, x, k(1)) / scale
      at0 <- w(shape == 1, ln(scale)$neg(), w(shape > 1, k(-Inf), k(Inf)))
      w(x < 0, k(-Inf), w(pos, ln(shape) - ln(scale) + (shape - 1) * ln(us) - torch::torch_pow(us, shape), at0))
    },
    dlogis = function(x, location, scale) {
      z <- (x - location) / scale
      z$neg() - ln(scale) - sp(z$neg()) * 2
    },
    dshash = function(x, mu, sigma, nu, tau) {
      z <- (x - mu) / sigma
      r <- torch::torch_sinh(tau * torch::torch_asinh(z) - nu)
      ln(tau) - ln(sigma) - half_log2pi - (r * r) * 0.5 + torch::torch_log1p(r * r) * 0.5 - torch::torch_log1p(z * z) * 0.5
    },
    dald = function(x, mu, sigma, tau) {
      u <- (x - mu) / sigma
      ln(tau) + ln(tau * (-1) + 1) - ln(sigma) - (torch::torch_abs(u) + (tau * 2 - 1) * u) * 0.5
    },
    dflat = function(x) x * 0,
    dhalfflat = function(x) w(x >= 0, x * 0, k(-Inf)),
    dloglik = function(x, ll) ll + x * 0
  )
}

# 逐元素的函數表（BUGS 的名稱）：連結函數與它們的反函數、常用的數學函數、兩成分與多成分的混合
lumos_links <- function() {
  k <- function(v) torch::torch_scalar_tensor(v, dtype = torch::torch_float64())
  w <- torch::torch_where
  f64 <- function(m) m$to(dtype = torch::torch_float64())
  clamp01 <- function(p) torch::torch_clamp(p, min = 1e-15, max = 1 - 1e-15)
  list(
    exp = torch::torch_exp, log = torch::torch_log, log1p = torch::torch_log1p, expm1 = torch::torch_expm1,
    sqrt = torch::torch_sqrt, abs = torch::torch_abs, sign = torch::torch_sign, lgamma = torch::torch_lgamma,
    gamma = function(x) torch::torch_exp(torch::torch_lgamma(x)),
    lfactorial = function(x) torch::torch_lgamma(x + 1),
    tanh = torch::torch_tanh, atanh = torch::torch_atanh, sin = torch::torch_sin, cos = torch::torch_cos,
    ilogit = torch::torch_sigmoid, expit = torch::torch_sigmoid,
    logit = function(p) {
      pt <- clamp01(p)
      torch::torch_log(pt) - torch::torch_log(pt * (-1) + 1)
    },
    phi = function(x) t_ndtr(x), iprobit = function(x) t_ndtr(x),
    probit = function(p) torch::torch_erfinv(clamp01(p) * 2 - 1) * sqrt(2),
    icloglog = function(x) torch::torch_expm1(torch::torch_exp(x)$neg())$neg(),
    cloglog = function(p) torch::torch_log(torch::torch_log1p(clamp01(p)$neg())$neg()),
    step = function(x) f64(x >= 0), nimStep = function(x) f64(x >= 0),
    log_mix = function(p, lp1, lp2) {
      pt <- clamp01(p)
      m <- torch::torch_maximum(lp1, lp2)
      m + torch::torch_log(pt * torch::torch_exp(lp1 - m) + (pt * (-1) + 1) * torch::torch_exp(lp2 - m))
    },
    # 多成分混合：w 的最後一維是成分，各成分的對數密度逐一給
    log_mix_k = function(w, ...) {
      wt <- torch::torch_clamp(w, min = 1e-15)
      lw <- torch::torch_log(wt / wt$sum(-1L, keepdim = TRUE))
      lps <- list(...)
      terms <- lapply(seq_along(lps), \(j) lw$narrow(-1L, j, 1L)$squeeze(-1L) + lps[[j]])
      torch::torch_logsumexp(torch::torch_stack(torch::torch_broadcast_tensors(terms), dim = -1L), dim = -1L)
    },
    stukel = function(x, a1, a2) {
      nz1 <- torch::torch_abs(a1) > 1e-6
      nz2 <- torch::torch_abs(a2) > 1e-6
      s1 <- w(nz1, a1, k(1))
      s2 <- w(nz2, a2, k(1))
      # each half sees only its own side of x (0 on the other): the branch not taken cannot overflow, so its gradient
      # stays 0 and not 0 * Inf = NaN
      xp <- w(x >= 0, x, k(0))
      xn <- w(x >= 0, k(0), x)
      pos <- w(nz1, w(a1 > 0, torch::torch_expm1(s1 * xp) / s1,
        torch::torch_log(torch::torch_clamp((s1 * xp) * (-1) + 1, min = 1e-12))$neg() / s1), xp)
      neg <- w(nz2, w(a2 > 0, torch::torch_expm1((s2 * xn)$neg())$neg() / s2,
        torch::torch_log(torch::torch_clamp(s2 * xn + 1, min = 1e-12)) / s2), xn)
      w(x >= 0, pos, neg)
    }
  )
}
