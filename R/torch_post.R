# 獨立 R6 後驗分配物件（TD18 + TD48 + TD49 + Z4-P1 免費三階平均修正）
# 全部類別名與建構函數採純 tidyverse snake_case，採獨立 R6 + duck typing（不繼承未匯出 torch_Distribution），
# 所有數值張量回傳值嚴格為 Double（torch_float64()）。

post_as_f64 <- function(x, device = NULL) {
  td_as_f64(x, device = device)
}

post_ensure_f64 <- function(x, device = NULL) {
  if (!inherits(x, "torch_tensor")) {
    return(post_as_f64(x, device = device))
  }
  if (!is.null(device) && x$device != device) {
    return(x$to(dtype = torch::torch_float64(), device = device))
  }
  if (x$dtype != torch::torch_float64()) {
    x <- x$to(dtype = torch::torch_float64())
  }
  x
}

post_norm_shape <- function(sample_shape) {
  if (is.null(sample_shape) || length(sample_shape) == 0L) {
    return(integer(0))
  }
  shp <- as.integer(sample_shape)
  if (anyNA(shp) || any(shp <= 0L)) {
    stop("lumos: `sample_shape` must contain positive integers", call. = FALSE)
  }
  shp
}

# 沿最後一維對正權重 probs 抽樣，回傳 1-based long 索引（支援任意前導批次維度與裝置）
post_cat_sample <- function(probs, sample_shape = integer(0)) {
  probs_f <- post_ensure_f64(probs)
  dev <- probs_f$device
  k <- probs_f$shape[probs_f$dim()]
  base_shape <- if (probs_f$dim() > 1L) probs_f$shape[-probs_f$dim()] else integer(0)
  full_shape <- c(sample_shape, base_shape)
  cum_p <- torch::torch_cumsum(probs_f, dim = -1L)
  # 強制最後一個累積機率為 1 避免浮點尾差越界
  cum_p <- cum_p / cum_p$select(-1L, k)$unsqueeze(-1L)
  u <- torch::torch_rand(full_shape, dtype = torch::torch_float64(), device = dev)
  if (length(sample_shape) > 0L) {
    target <- c(sample_shape, probs_f$shape)
    cum_exp <- cum_p$expand(target)
  } else {
    cum_exp <- cum_p
  }
  idx <- torch::torch_sum(u$unsqueeze(-1L) >= cum_exp, dim = -1L)$to(dtype = torch::torch_long()) + 1L
  idx$clamp(min = 1L, max = k)
}

# 逐元素二分法求單調 CDF 反函數（純 float64 張量，64 步精度 < 1e-12）
post_bisect_icdf <- function(cdf_fn, p, lo, hi, n_iter = 64L) {
  p_t <- post_ensure_f64(p)
  lo_t <- post_ensure_f64(lo)$expand_as(p_t)$clone()
  hi_t <- post_ensure_f64(hi)$expand_as(p_t)$clone()
  half <- td_scalar(0.5)
  two <- td_scalar(2)

  # 動態擴界確保包住 p
  for (i in seq_len(20L)) {
    span <- (hi_t - lo_t)$clamp(min = 1)
    too_hi <- cdf_fn(lo_t) > p_t
    too_lo <- cdf_fn(hi_t) < p_t
    if (!as.logical(too_hi$any()$item()) && !as.logical(too_lo$any()$item())) {
      break
    }
    lo_t <- torch::torch_where(too_hi, lo_t - span * two, lo_t)
    hi_t <- torch::torch_where(too_lo, hi_t + span * two, hi_t)
  }

  for (i in seq_len(n_iter)) {
    mid <- (lo_t + hi_t) * half
    cm <- cdf_fn(mid)
    go_right <- cm < p_t
    lo_t <- torch::torch_where(go_right, mid, lo_t)
    hi_t <- torch::torch_where(go_right, hi_t, mid)
  }
  post_ensure_f64((lo_t + hi_t) * half)
}

# 批次 Newton 求解（with_no_grad）：neg_log_joint(z, phi) 回傳 [U] 或純量
post_solve_mode_newton <- function(neg_log_joint, z_init, phi, tol = 1e-10, max_iter = 50L) {
  z <- post_as_f64(z_init)$detach()$clone()
  was_1d <- z$dim() == 1L
  if (was_1d) {
    z <- z$unsqueeze(2L)
  }
  n_unit <- z$shape[1L]
  d <- z$shape[2L]
  phi_d <- if (inherits(phi, "torch_tensor")) phi$detach() else phi

  eval_fgh <- function(z_cur) {
    torch::with_enable_grad({
      z_in <- z_cur$detach()$clone()$requires_grad_(TRUE)
      f_raw <- neg_log_joint(if (was_1d) z_in$squeeze(2L) else z_in, phi_d)
      f_u <- if (f_raw$dim() == 0L) f_raw$unsqueeze(1L) else f_raw
      g <- torch::autograd_grad(f_u$sum(), list(z_in), create_graph = TRUE)[[1L]]
      h_cols <- vector("list", d)
      for (j in seq_len(d)) {
        h_cols[[j]] <- torch::autograd_grad(
          g[, j]$sum(),
          list(z_in),
          retain_graph = (j < d),
          create_graph = FALSE
        )[[1L]]
      }
      h <- torch::torch_stack(h_cols, dim = 3L)
      h <- (h + h$transpose(2L, 3L)) * td_scalar(0.5)
      list(f_u = f_u$detach(), g = g$detach(), h = h$detach())
    })
  }

  for (it in seq_len(max_iter)) {
    ev <- eval_fgh(z)
    gmax <- as.numeric(ev$g$abs()$max()$item())
    if (is.finite(gmax) && gmax <= tol) {
      break
    }
    ch <- torch::linalg_cholesky_ex(ev$h)
    if (as.logical((ch[[2L]] != 0L)$any()$item())) {
      absd <- torch::torch_diagonal(ev$h, dim1 = 2L, dim2 = 3L)$abs()$clamp(min = 1)
      tau <- 1e-6
      for (a in seq_len(12L)) {
        ch <- torch::linalg_cholesky_ex(ev$h + torch::torch_diag_embed(absd * td_scalar(tau)))
        if (!as.logical((ch[[2L]] != 0L)$any()$item())) break
        tau <- tau * 10
      }
    }
    step <- torch::torch_cholesky_solve(ev$g$unsqueeze(3L), ch[[1L]])$squeeze(3L)
    # 回溯確保每個單位下降
    alpha <- torch::torch_ones(n_unit, dtype = torch::torch_float64())
    z_try <- z - step
    f_try <- torch::with_no_grad({
      fr <- neg_log_joint(if (was_1d) z_try$squeeze(2L) else z_try, phi_d)
      if (fr$dim() == 0L) fr$unsqueeze(1L) else fr
    })
    bad <- (!torch::torch_isfinite(f_try)) | (f_try > ev$f_u + ev$f_u$abs() * td_scalar(1e-10))
    if (as.logical(bad$any()$item())) {
      z_new <- torch::torch_where(bad$unsqueeze(2L), z, z_try)
      for (bt in seq_len(25L)) {
        if (!as.logical(bad$any()$item())) break
        alpha <- torch::torch_where(bad, alpha * td_scalar(0.5), alpha)
        zt <- torch::torch_where(bad$unsqueeze(2L), z - step * alpha$unsqueeze(2L), z_new)
        ft <- torch::with_no_grad({
          fr <- neg_log_joint(if (was_1d) zt$squeeze(2L) else zt, phi_d)
          if (fr$dim() == 0L) fr$unsqueeze(1L) else fr
        })
        ok <- bad & torch::torch_isfinite(ft) & (ft <= ev$f_u + ev$f_u$abs() * td_scalar(1e-10))
        z_new <- torch::torch_where(ok$unsqueeze(2L), zt, z_new)
        bad <- bad & torch::torch_logical_not(ok)
      }
      z <- z_new
    } else {
      z <- z_try
    }
  }
  if (was_1d) z$squeeze(2L) else z
}

# ---- 1. jaba_laplace_normal ----

jaba_laplace_normal_cls <- R6::R6Class(
  classname = "jaba_laplace_normal",
  public = list(
    has_rsample = TRUE,
    reparam = NULL,
    tmc = FALSE,
    tmc_shift = NULL,

    initialize = function(
      loc = NULL,
      prec_tril = NULL,
      scale_tril = NULL,
      scale = NULL,
      phi = NULL,
      neg_log_joint = NULL,
      z_hat = NULL,
      solve_mode = FALSE,
      tmc = FALSE,
      tmc_shift = NULL,
      newton_tol = 1e-10,
      newton_max_iter = 50L
    ) {
      self$tmc <- isTRUE(tmc)
      private$.is_scalar_event <- FALSE

      if (!is.null(neg_log_joint)) {
        if (is.null(z_hat)) {
          stop("lumos: `z_hat` (initial or converged mode) is required with `neg_log_joint`", call. = FALSE)
        }
        z_init <- post_as_f64(z_hat)
        if (isTRUE(solve_mode)) {
          z_mode <- post_solve_mode_newton(
            neg_log_joint = neg_log_joint,
            z_init = z_init,
            phi = phi,
            tol = newton_tol,
            max_iter = newton_max_iter
          )
        } else {
          z_mode <- z_init$detach()
        }
        was_1d <- z_mode$dim() == 1L
        z0_mat <- if (was_1d) z_mode$unsqueeze(2L) else z_mode
        d <- z0_mat$shape[2L]

        # 一步帶梯度 Newton：取得隱函數導數 ∂ẑ/∂φ 與完整的 L(ẑ(φ), φ)
        need_grad <- inherits(phi, "torch_tensor") && isTRUE(phi$requires_grad)
        z0 <- z0_mat$detach()$clone()$requires_grad_(TRUE)
        f_raw <- neg_log_joint(if (was_1d) z0$squeeze(2L) else z0, phi)
        f_u <- if (f_raw$dim() == 0L) f_raw$unsqueeze(1L) else f_raw
        g <- torch::autograd_grad(f_u$sum(), list(z0), create_graph = TRUE)[[1L]]
        h_cols <- vector("list", d)
        for (j in seq_len(d)) {
          h_cols[[j]] <- torch::autograd_grad(
            g[, j]$sum(),
            list(z0),
            retain_graph = TRUE,
            create_graph = self$tmc
          )[[1L]]
        }
        h0 <- torch::torch_stack(h_cols, dim = 3L)
        h0 <- (h0 + h0$transpose(2L, 3L)) * td_scalar(0.5)
        lt0 <- torch::linalg_cholesky(h0)
        # 一步帶梯度 Newton：step = H0(detached)^{-1} g(z0, phi)，保留 ∂ẑ/∂φ = -H0^{-1} ∂g/∂φ
        step <- torch::torch_cholesky_solve(g$unsqueeze(3L), lt0$detach())$squeeze(3L)
        z_diff <- z0$detach() - step

        if (need_grad) {
          # 在帶梯度的 z_diff 上重算 H(z_diff, phi)，使 Cholesky L 同時包含 ∂H/∂φ 與 (∂H/∂z)(∂ẑ/∂φ)
          f_d <- neg_log_joint(if (was_1d) z_diff$squeeze(2L) else z_diff, phi)
          f_du <- if (f_d$dim() == 0L) f_d$unsqueeze(1L) else f_d
          g_d <- torch::autograd_grad(f_du$sum(), list(z_diff), create_graph = TRUE)[[1L]]
          hd_cols <- vector("list", d)
          for (j in seq_len(d)) {
            hd_cols[[j]] <- torch::autograd_grad(
              g_d[, j]$sum(),
              list(z_diff),
              retain_graph = TRUE,
              create_graph = TRUE
            )[[1L]]
          }
          h <- torch::torch_stack(hd_cols, dim = 3L)
          h <- (h + h$transpose(2L, 3L)) * td_scalar(0.5)
          lt <- torch::linalg_cholesky(h)
        } else {
          lt <- lt0
        }

        if (self$tmc) {
          if (!is.null(tmc_shift)) {
            shift_t <- post_as_f64(tmc_shift)
            if (was_1d && shift_t$dim() == 1L) shift_t <- shift_t$unsqueeze(2L)
          } else {
            # Chok (2026) 免費三階平均修正：δ_TMC = -v，其中 v = H^{-1} ∇_z(1/2 log det H)
            half_ld <- torch::torch_sum(
              torch::torch_log(torch::torch_diagonal(lt0, dim1 = 2L, dim2 = 3L)),
              dim = 2L
            )
            a_vec <- torch::autograd_grad(
              half_ld$sum(),
              list(z0),
              retain_graph = need_grad,
              create_graph = FALSE
            )[[1L]]
            v_vec <- torch::torch_cholesky_solve(a_vec$unsqueeze(3L), lt0$detach())$squeeze(3L)
            # 註：tmc_shift 為 detached（不含 -d v / d phi 外層梯度）
            shift_t <- (-v_vec)$detach()
          }
          self$tmc_shift <- post_ensure_f64(if (was_1d) shift_t$squeeze(2L) else shift_t)
          loc_mat <- z_diff + shift_t
        } else {
          self$tmc_shift <- NULL
          loc_mat <- z_diff
        }

        if (!need_grad) {
          loc_mat <- loc_mat$detach()
          lt <- lt$detach()
        }

        if (was_1d) {
          private$.is_scalar_event <- TRUE
          private$.loc <- post_ensure_f64(loc_mat$squeeze(2L))
          private$.prec_tril <- post_ensure_f64(lt)
          private$.scale_tril <- NULL
          private$.scale <- post_ensure_f64(td_scalar(1) / lt$squeeze(3L)$squeeze(2L))
          private$.batch_shape <- as.integer(private$.loc$shape)
          private$.event_shape <- integer(0)
          self$reparam <- torch::torch_ones(private$.batch_shape, dtype = torch::torch_bool())
        } else {
          private$.loc <- post_ensure_f64(loc_mat)
          private$.prec_tril <- post_ensure_f64(lt)
          private$.scale_tril <- NULL
          private$.scale <- NULL
          private$.batch_shape <- as.integer(loc_mat$shape[-loc_mat$dim()])
          private$.event_shape <- as.integer(d)
          self$reparam <- torch::torch_ones(d, dtype = torch::torch_bool())
        }
        return(invisible(self))
      }

      if (is.null(loc)) {
        stop("lumos: either `loc` or `neg_log_joint` must be supplied", call. = FALSE)
      }
      loc_t <- post_as_f64(loc)
      if (self$tmc && !is.null(tmc_shift)) {
        shift_t <- post_as_f64(tmc_shift)
        self$tmc_shift <- shift_t
        loc_t <- loc_t + shift_t
      }

      if (!is.null(scale)) {
        sc_t <- post_as_f64(scale)
        b_pair <- torch::torch_broadcast_tensors(list(loc_t, sc_t))
        private$.is_scalar_event <- TRUE
        private$.loc <- post_ensure_f64(b_pair[[1L]])
        private$.scale <- post_ensure_f64(b_pair[[2L]])
        private$.prec_tril <- NULL
        private$.scale_tril <- NULL
        private$.batch_shape <- as.integer(private$.loc$shape)
        private$.event_shape <- integer(0)
        self$reparam <- torch::torch_ones(
          if (length(private$.batch_shape) == 0L) 1L else private$.batch_shape,
          dtype = torch::torch_bool()
        )
      } else if (!is.null(prec_tril)) {
        lt <- post_as_f64(prec_tril)
        d <- as.integer(lt$shape[lt$dim()])
        private$.loc <- post_ensure_f64(loc_t)
        private$.prec_tril <- post_ensure_f64(lt)
        private$.scale_tril <- NULL
        private$.scale <- NULL
        private$.batch_shape <- as.integer(loc_t$shape[-loc_t$dim()])
        private$.event_shape <- d
        self$reparam <- torch::torch_ones(d, dtype = torch::torch_bool())
      } else if (!is.null(scale_tril)) {
        st <- post_as_f64(scale_tril)
        d <- as.integer(st$shape[st$dim()])
        private$.loc <- post_ensure_f64(loc_t)
        private$.scale_tril <- post_ensure_f64(st)
        private$.prec_tril <- NULL
        private$.scale <- NULL
        private$.batch_shape <- as.integer(loc_t$shape[-loc_t$dim()])
        private$.event_shape <- d
        self$reparam <- torch::torch_ones(d, dtype = torch::torch_bool())
      } else {
        stop("lumos: one of `prec_tril`, `scale_tril`, or `scale` must be supplied", call. = FALSE)
      }
      class(self) <- unique(c("lumos_laplace_normal", class(self)))
      invisible(self)
    },

    rsample = function(sample_shape = integer(0)) {
      shp <- post_norm_shape(sample_shape)
      full_shape <- c(shp, private$.batch_shape, private$.event_shape)
      eps <- torch::torch_randn(full_shape, dtype = torch::torch_float64(), device = private$.loc$device)
      if (private$.is_scalar_event) {
        return(post_ensure_f64(private$.loc + eps * private$.scale))
      }
      if (!is.null(private$.scale_tril)) {
        off <- torch::torch_matmul(private$.scale_tril, eps$unsqueeze(-1L))$squeeze(-1L)
        return(post_ensure_f64(private$.loc + off))
      }
      # 精確度下三角 L（H = L L^T）：Σ^{1/2} eps = L^{-T} eps
      lt_t <- private$.prec_tril$transpose(-2L, -1L)
      if (length(shp) > 0L) {
        lt_t <- lt_t$expand(c(shp, lt_t$shape))
      }
      off <- torch::linalg_solve_triangular(lt_t, eps$unsqueeze(-1L), upper = TRUE)$squeeze(-1L)
      post_ensure_f64(private$.loc + off)
    },

    sample = function(sample_shape = integer(0)) {
      torch::with_no_grad(self$rsample(sample_shape))
    },

    log_prob = function(value) {
      val <- post_as_f64(value)
      half <- td_scalar(0.5)
      half_log2pi <- td_scalar(0.5 * log(2 * pi))
      if (private$.is_scalar_event) {
        z <- (val - private$.loc) / private$.scale
        return(post_ensure_f64(-(z * z) * half - torch::torch_log(private$.scale) - half_log2pi))
      }
      diff <- val - private$.loc
      d_val <- td_scalar(as.numeric(private$.event_shape))
      if (!is.null(private$.prec_tril)) {
        # (x - μ)^T L L^T (x - μ) = ||L^T (x - μ)||^2
        lt_t <- private$.prec_tril$transpose(-2L, -1L)
        u <- torch::torch_matmul(lt_t, diff$unsqueeze(-1L))$squeeze(-1L)
        quad <- torch::torch_sum(u * u, dim = -1L)
        half_ld <- torch::torch_sum(
          torch::torch_log(torch::torch_diagonal(private$.prec_tril, dim1 = -2L, dim2 = -1L)),
          dim = -1L
        )
        return(post_ensure_f64(-quad * half + half_ld - d_val * half_log2pi))
      }
      u <- torch::linalg_solve_triangular(private$.scale_tril, diff$unsqueeze(-1L), upper = FALSE)$squeeze(-1L)
      quad <- torch::torch_sum(u * u, dim = -1L)
      half_ld <- torch::torch_sum(
        torch::torch_log(torch::torch_diagonal(private$.scale_tril, dim1 = -2L, dim2 = -1L)),
        dim = -1L
      )
      post_ensure_f64(-quad * half - half_ld - d_val * half_log2pi)
    },

    cdf = function(value) {
      val <- post_as_f64(value)
      z <- (val - self$mean) / self$stddev
      post_ensure_f64(t_ndtr(z))
    },

    icdf = function(value) {
      p <- post_as_f64(value)
      post_ensure_f64(self$mean + t_ndtri(p) * self$stddev)
    }
  ),
  active = list(
    batch_shape = function() private$.batch_shape,
    event_shape = function() private$.event_shape,
    mean = function() post_ensure_f64(private$.loc),
    covariance_matrix = function() {
      if (private$.is_scalar_event) {
        return(post_ensure_f64(private$.scale * private$.scale))
      }
      if (!is.null(private$.scale_tril)) {
        return(post_ensure_f64(torch::torch_matmul(private$.scale_tril, private$.scale_tril$transpose(-2L, -1L))))
      }
      d <- private$.event_shape
      eye <- torch::torch_eye(d, dtype = torch::torch_float64())
      if (length(private$.batch_shape) > 0L) {
        eye <- eye$expand(c(private$.batch_shape, d, d))
      }
      post_ensure_f64(torch::torch_cholesky_solve(eye, private$.prec_tril))
    },
    variance = function() {
      if (private$.is_scalar_event) {
        return(post_ensure_f64(private$.scale * private$.scale))
      }
      cov <- self$covariance_matrix
      post_ensure_f64(torch::torch_diagonal(cov, dim1 = -2L, dim2 = -1L))
    },
    stddev = function() {
      post_ensure_f64(torch::torch_sqrt(self$variance$clamp(min = 1e-30)))
    }
  ),
  private = list(
    .loc = NULL,
    .prec_tril = NULL,
    .scale_tril = NULL,
    .scale = NULL,
    .is_scalar_event = FALSE,
    .batch_shape = integer(0),
    .event_shape = integer(0)
  )
)

lumos_laplace_normal <- function(
  loc = NULL,
  prec_tril = NULL,
  scale_tril = NULL,
  scale = NULL,
  phi = NULL,
  neg_log_joint = NULL,
  z_hat = NULL,
  solve_mode = FALSE,
  tmc = FALSE,
  tmc_shift = NULL,
  newton_tol = 1e-10,
  newton_max_iter = 50L
) {
  jaba_laplace_normal_cls$new(
    loc = loc,
    prec_tril = prec_tril,
    scale_tril = scale_tril,
    scale = scale,
    phi = phi,
    neg_log_joint = neg_log_joint,
    z_hat = z_hat,
    solve_mode = solve_mode,
    tmc = tmc,
    tmc_shift = tmc_shift,
    newton_tol = newton_tol,
    newton_max_iter = newton_max_iter
  )
}

jaba_laplace_normal <- lumos_laplace_normal

# ---- 2. jaba_signed_mixture ----

jaba_signed_mixture_cls <- R6::R6Class(
  classname = "jaba_signed_mixture",
  public = list(
    has_rsample = FALSE,
    reparam = NULL,
    has_negative_weights = FALSE,

    initialize = function(
      weights,
      locs,
      scales,
      sir_weights = NULL,
      sir_locs = NULL,
      sir_scales = NULL
    ) {
      w_t <- post_as_f64(weights)
      m_t <- post_as_f64(locs)
      s_t <- post_as_f64(scales)
      b <- torch::torch_broadcast_tensors(list(w_t, m_t, s_t))
      w_b <- b[[1L]]
      m_b <- b[[2L]]
      s_b <- b[[3L]]
      w_sum <- torch::torch_sum(w_b, dim = -1L, keepdim = TRUE)
      private$.weights <- post_ensure_f64(w_b / w_sum)
      private$.locs <- post_ensure_f64(m_b)
      private$.scales <- post_ensure_f64(s_b)
      self$has_negative_weights <- as.logical((private$.weights < td_scalar(0))$any()$item())

      private$.has_neg_weights <- as.logical((w_t < td_scalar(0))$any()$item())
      if (!is.null(sir_weights)) {
        sw_t <- post_as_f64(sir_weights)
        sm_t <- post_as_f64(if (is.null(sir_locs)) locs else sir_locs)
        ss_t <- post_as_f64(if (is.null(sir_scales)) scales else sir_scales)
        sb <- torch::torch_broadcast_tensors(list(sw_t, sm_t, ss_t))
        sw_pos <- sb[[1L]]$clamp(min = 0)
        private$.sir_weights <- post_ensure_f64(sw_pos / torch::torch_sum(sw_pos, dim = -1L, keepdim = TRUE))
        private$.sir_locs <- post_ensure_f64(sb[[2L]])
        private$.sir_scales <- post_ensure_f64(sb[[3L]])
      } else if (!private$.has_neg_weights) {
        private$.sir_weights <- private$.weights
        private$.sir_locs <- private$.locs
        private$.sir_scales <- private$.scales
      } else {
        private$.sir_weights <- NULL
        private$.sir_locs <- private$.locs
        private$.sir_scales <- private$.scales
      }

      private$.batch_shape <- if (m_b$dim() > 1L) as.integer(m_b$shape[-m_b$dim()]) else integer(0)
      private$.event_shape <- integer(0)
      self$reparam <- torch::torch_zeros(
        if (length(private$.batch_shape) == 0L) 1L else private$.batch_shape,
        dtype = torch::torch_bool()
      )
      class(self) <- unique(c("lumos_signed_mixture", class(self)))
      invisible(self)
    },

    rsample = function(sample_shape = integer(0)) {
      stop("lumos: `lumos_signed_mixture` does not support `rsample()` (discrete mixture)", call. = FALSE)
    },

    sample = function(sample_shape = integer(0)) {
      if (is.null(private$.sir_weights)) {
        stop("lumos: cannot sample from a signed mixture with negative weights without `sir_weights`",
          call. = FALSE)
      }
      shp <- post_norm_shape(sample_shape)
      torch::with_no_grad({
        idx <- post_cat_sample(private$.sir_weights, shp)
        idx_u <- idx$unsqueeze(-1L)
        sl <- private$.sir_locs
        ss <- private$.sir_scales
        if (length(shp) > 0L) {
          sl <- sl$expand(c(shp, sl$shape))
          ss <- ss$expand(c(shp, ss$shape))
        }
        mu_s <- torch::torch_gather(sl, -1L, idx_u)$squeeze(-1L)
        sd_s <- torch::torch_gather(ss, -1L, idx_u)$squeeze(-1L)
        eps <- torch::torch_randn_like(mu_s, dtype = torch::torch_float64())
        post_ensure_f64(mu_s + eps * sd_s)
      })
    },

    log_prob = function(value) {
      x <- post_as_f64(value)$unsqueeze(-1L)
      ll_k <- td_norm_core(x, private$.locs, private$.scales)
      m_max <- ll_k$amax(dim = -1L, keepdim = TRUE)
      dens_scaled <- torch::torch_sum(private$.weights * torch::torch_exp(ll_k - m_max), dim = -1L)
      post_ensure_f64(m_max$squeeze(-1L) + torch::torch_log(dens_scaled$clamp(min = 1e-300)))
    },

    cdf = function(value) {
      x <- post_as_f64(value)$unsqueeze(-1L)
      z <- (x - private$.locs) / private$.scales
      post_ensure_f64(torch::torch_sum(private$.weights * t_ndtr(z), dim = -1L))
    },

    icdf = function(value) {
      p <- post_as_f64(value)
      if (private$.has_neg_weights && private$.locs$dim() == 1L) {
        locs_sorted <- torch::torch_sort(private$.locs)[[1L]]
        cdf_vals <- as.numeric(torch::as_array(self$cdf(locs_sorted)))
        if (any(diff(cdf_vals) < -1e-10)) {
          warning("lumos: signed mixture CDF is non-monotone at component locations", call. = FALSE)
        }
      }
      eight <- td_scalar(8)
      lo <- (private$.locs - private$.scales * eight)$amin(dim = -1L)
      hi <- (private$.locs + private$.scales * eight)$amax(dim = -1L)
      post_bisect_icdf(self$cdf, p, lo, hi, n_iter = 64L)
    }
  ),
  active = list(
    batch_shape = function() private$.batch_shape,
    event_shape = function() private$.event_shape,
    mean = function() {
      post_ensure_f64(torch::torch_sum(private$.weights * private$.locs, dim = -1L))
    },
    variance = function() {
      mu <- self$mean
      second <- torch::torch_sum(
        private$.weights * (private$.scales * private$.scales + private$.locs * private$.locs),
        dim = -1L
      )
      post_ensure_f64((second - mu * mu)$clamp(min = 1e-30))
    },
    stddev = function() {
      post_ensure_f64(torch::torch_sqrt(self$variance))
    }
  ),
  private = list(
    .weights = NULL,
    .locs = NULL,
    .scales = NULL,
    .sir_weights = NULL,
    .sir_locs = NULL,
    .sir_scales = NULL,
    .has_neg_weights = FALSE,
    .batch_shape = integer(0),
    .event_shape = integer(0)
  )
)

lumos_signed_mixture <- function(
  weights,
  locs,
  scales,
  sir_weights = NULL,
  sir_locs = NULL,
  sir_scales = NULL
) {
  jaba_signed_mixture_cls$new(
    weights = weights,
    locs = locs,
    scales = scales,
    sir_weights = sir_weights,
    sir_locs = sir_locs,
    sir_scales = sir_scales
  )
}

jaba_signed_mixture <- lumos_signed_mixture

# ---- 3. jaba_latent_marginal ----

jaba_latent_marginal_cls <- R6::R6Class(
  classname = "jaba_latent_marginal",
  inherit = jaba_signed_mixture_cls,
  public = list(
    initialize = function(
      weights,
      locs,
      scales,
      sir_weights = NULL,
      sir_locs = NULL,
      sir_scales = NULL
    ) {
      super$initialize(
        weights = weights,
        locs = locs,
        scales = scales,
        sir_weights = sir_weights,
        sir_locs = sir_locs,
        sir_scales = sir_scales
      )
      class(self) <- unique(c("lumos_latent_marginal", class(self)))
      invisible(self)
    },

    rsample = function(sample_shape = integer(0)) {
      stop("lumos: `lumos_latent_marginal` does not support `rsample()` (discrete mixture)", call. = FALSE)
    }
  )
)

lumos_latent_marginal <- function(
  weights,
  locs,
  scales,
  sir_weights = NULL,
  sir_locs = NULL,
  sir_scales = NULL
) {
  jaba_latent_marginal_cls$new(
    weights = weights,
    locs = locs,
    scales = scales,
    sir_weights = sir_weights,
    sir_locs = sir_locs,
    sir_scales = sir_scales
  )
}

jaba_latent_marginal <- lumos_latent_marginal

# ---- 4. jaba_outer_marginal ----

jaba_outer_marginal_cls <- R6::R6Class(
  classname = "jaba_outer_marginal",
  public = list(
    has_rsample = FALSE,
    reparam = NULL,

    initialize = function(nodes, weights, scales = NULL, sir_weights = NULL, log_pdf_fn = NULL) {
      x_t <- post_as_f64(nodes)$reshape(-1L)
      w_t <- post_as_f64(weights)$reshape(-1L)
      w_t <- w_t / torch::torch_sum(w_t)
      private$.nodes <- post_ensure_f64(x_t)
      private$.weights <- post_ensure_f64(w_t)
      private$.log_pdf_fn <- log_pdf_fn
      private$.has_neg_weights <- as.logical((w_t < td_scalar(0))$any()$item())

      if (!is.null(scales)) {
        sc_t <- post_as_f64(scales)$expand_as(x_t)
        private$.mix <- jaba_signed_mixture(
          weights = w_t,
          locs = x_t,
          scales = sc_t,
          sir_weights = sir_weights
        )
        private$.grid_mean <- private$.mix$mean
        private$.grid_var <- private$.mix$variance
      } else {
        mu <- torch::torch_sum(w_t * x_t)
        v_raw <- (torch::torch_sum(w_t * (x_t - mu) * (x_t - mu)))$clamp(min = 1e-30)
        private$.grid_mean <- post_ensure_f64(mu)
        private$.grid_var <- post_ensure_f64(v_raw)
        private$.mix <- NULL
        private$.sir_weights <- if (!is.null(sir_weights)) {
          sw <- post_as_f64(sir_weights)$reshape(-1L)$clamp(min = 0)
          post_ensure_f64(sw / torch::torch_sum(sw))
        } else if (!private$.has_neg_weights) {
          private$.weights
        } else {
          NULL
        }
        # 排序節點供離散 CDF / ICDF 分段線性內插使用（無 KDE 膨脹）
        x_r <- as.numeric(torch::as_array(x_t))
        w_r <- as.numeric(torch::as_array(w_t))
        ord <- order(x_r)
        xs <- x_r[ord]
        ws <- w_r[ord]
        # 合併相同 x 節點之權重（如多維乘積格點投影至 1D 邊際）
        ux <- unique(xs)
        uw <- if (length(ux) < length(xs)) {
          as.numeric(tapply(ws, match(xs, ux), sum))
        } else {
          ws
        }
        private$.nodes_sorted <- ux
        private$.cdf_sorted <- cumsum(uw)
      }
      private$.batch_shape <- integer(0)
      private$.event_shape <- integer(0)
      self$reparam <- torch::torch_tensor(FALSE, dtype = torch::torch_bool())
      class(self) <- unique(c("lumos_outer_marginal", class(self)))
      invisible(self)
    },

    rsample = function(sample_shape = integer(0)) {
      stop("lumos: `lumos_outer_marginal` does not support `rsample()`", call. = FALSE)
    },

    sample = function(sample_shape = integer(0)) {
      if (!is.null(private$.mix)) {
        return(private$.mix$sample(sample_shape))
      }
      if (is.null(private$.sir_weights)) {
        stop("lumos: cannot sample from a discrete signed grid with negative weights without `sir_weights`",
          call. = FALSE)
      }
      shp <- post_norm_shape(sample_shape)
      torch::with_no_grad({
        idx <- post_cat_sample(private$.sir_weights, shp)
        out <- private$.nodes$index_select(1L, idx$reshape(-1L))
        post_ensure_f64(if (length(shp) == 0L) out$squeeze(1L) else out$reshape(shp))
      })
    },

    log_prob = function(value) {
      if (!is.null(private$.mix)) {
        return(private$.mix$log_prob(value))
      }
      if (!is.null(private$.log_pdf_fn)) {
        return(post_ensure_f64(private$.log_pdf_fn(post_as_f64(value))))
      }
      stop(
        "lumos: discrete outer marginal without `scales` or `log_pdf_fn` has no continuous `log_prob()`; ",
        "use `cdf()`, `sample()`, or supply `scales`",
        call. = FALSE
      )
    },

    cdf = function(value) {
      if (!is.null(private$.mix)) {
        return(private$.mix$cdf(value))
      }
      val_t <- post_as_f64(value)
      xs <- private$.nodes_sorted
      cs <- private$.cdf_sorted
      if (length(xs) == 1L) {
        return(post_ensure_f64((val_t >= td_scalar(xs[1L]))$to(dtype = torch::torch_float64())))
      }
      span <- max(1e-6, xs[length(xs)] - xs[1L]) * 0.05
      x_pad <- c(xs[1L] - span, xs)
      c_pad <- c(0, cs)
      xr <- as.numeric(torch::as_array(val_t))
      out_r <- stats::approx(x_pad, c_pad, xout = xr, yleft = 0, yright = 1, ties = "ordered")$y
      out_t <- post_as_f64(out_r)
      if (val_t$dim() > 0L) out_t <- out_t$reshape(val_t$shape) else out_t <- out_t$squeeze(1L)
      post_ensure_f64(out_t)
    },

    icdf = function(value) {
      if (!is.null(private$.mix)) {
        return(private$.mix$icdf(value))
      }
      if (private$.has_neg_weights && any(diff(private$.cdf_sorted) < -1e-10)) {
        warning("lumos: discrete signed grid CDF is non-monotone", call. = FALSE)
      }
      p_t <- post_as_f64(value)
      xs <- private$.nodes_sorted
      cs <- private$.cdf_sorted
      if (length(xs) == 1L) {
        return(post_ensure_f64(torch::torch_full_like(p_t, xs[1L])))
      }
      span <- max(1e-6, xs[length(xs)] - xs[1L]) * 0.05
      x_pad <- c(xs[1L] - span, xs)
      c_pad <- c(0, cs)
      pr <- as.numeric(torch::as_array(p_t))
      out_r <- stats::approx(c_pad, x_pad, xout = pr, rule = 2, ties = "ordered")$y
      out_t <- post_as_f64(out_r)
      if (p_t$dim() > 0L) out_t <- out_t$reshape(p_t$shape) else out_t <- out_t$squeeze(1L)
      post_ensure_f64(out_t)
    }
  ),
  active = list(
    batch_shape = function() private$.batch_shape,
    event_shape = function() private$.event_shape,
    mean = function() private$.grid_mean,
    variance = function() private$.grid_var,
    stddev = function() post_ensure_f64(torch::torch_sqrt(private$.grid_var))
  ),
  private = list(
    .nodes = NULL,
    .weights = NULL,
    .sir_weights = NULL,
    .log_pdf_fn = NULL,
    .has_neg_weights = FALSE,
    .nodes_sorted = NULL,
    .cdf_sorted = NULL,
    .grid_mean = NULL,
    .grid_var = NULL,
    .mix = NULL,
    .batch_shape = integer(0),
    .event_shape = integer(0)
  )
)

lumos_outer_marginal <- function(nodes, weights, scales = NULL, sir_weights = NULL, log_pdf_fn = NULL) {
  jaba_outer_marginal_cls$new(
    nodes = nodes,
    weights = weights,
    scales = scales,
    sir_weights = sir_weights,
    log_pdf_fn = log_pdf_fn
  )
}

jaba_outer_marginal <- lumos_outer_marginal

# ---- 5. jaba_posterior ----

jaba_posterior_cls <- R6::R6Class(
  classname = "jaba_posterior",
  public = list(
    has_rsample = FALSE,
    reparam = NULL,
    phi_names = character(0),
    psi_names = character(0),

    initialize = function(
      phi_nodes,
      phi_weights,
      phi_names = NULL,
      psi_names = character(0),
      psi_locs = NULL,
      psi_scales = NULL,
      psi_tril = NULL,
      cond_fn = NULL,
      phi_scales = NULL,
      sir_weights = NULL,
      joint_log_prob_fn = NULL,
      outer_log_pdfs = NULL
    ) {
      pn <- post_as_f64(phi_nodes)
      if (pn$dim() == 1L) {
        pn <- pn$unsqueeze(2L)
      }
      pw <- post_as_f64(phi_weights)$reshape(-1L)
      pw <- pw / torch::torch_sum(pw)
      d_phi <- as.integer(pn$shape[2L])
      if (is.null(phi_names)) {
        phi_names <- paste0("phi", seq_len(d_phi))
      }

      has_neg <- as.logical((pw < td_scalar(0))$any()$item())
      private$.phi_nodes <- post_ensure_f64(pn)
      private$.phi_weights <- post_ensure_f64(pw)
      private$.sir_weights <- if (is.null(sir_weights)) {
        if (has_neg) NULL else private$.phi_weights
      } else {
        sw <- post_as_f64(sir_weights)$reshape(-1L)$clamp(min = 0)
        post_ensure_f64(sw / torch::torch_sum(sw))
      }
      private$.phi_scales <- phi_scales
      private$.psi_locs <- psi_locs
      private$.psi_scales <- psi_scales
      private$.psi_tril <- psi_tril
      private$.cond_fn <- cond_fn
      private$.joint_log_prob_fn <- joint_log_prob_fn
      self$phi_names <- as.character(phi_names)
      self$psi_names <- as.character(psi_names)

      # 計算各邊際物件並快取
      private$.marginals <- list()
      for (j in seq_len(d_phi)) {
        sc_j <- if (!is.null(phi_scales) && length(phi_scales) >= j) phi_scales[[j]] else NULL
        lp_j <- if (!is.null(outer_log_pdfs) && length(outer_log_pdfs) >= j) outer_log_pdfs[[j]] else NULL
        private$.marginals[[self$phi_names[j]]] <- jaba_outer_marginal(
          nodes = pn[, j],
          weights = pw,
          scales = sc_j,
          sir_weights = private$.sir_weights,
          log_pdf_fn = lp_j
        )
      }

      d_psi <- 0L
      for (nm in self$psi_names) {
        loc_v <- post_as_f64(psi_locs[[nm]])
        sc_v <- post_as_f64(psi_scales[[nm]])
        n_el <- if (loc_v$dim() == 1L) 1L else as.integer(loc_v$shape[1L])
        d_psi <- d_psi + n_el
        ctor <- if (has_neg) jaba_signed_mixture else jaba_latent_marginal
        private$.marginals[[nm]] <- ctor(
          weights = pw,
          locs = loc_v,
          scales = sc_v,
          sir_weights = private$.sir_weights
        )
      }

      private$.d_phi <- d_phi
      private$.d_psi <- d_psi
      private$.batch_shape <- integer(0)
      private$.event_shape <- as.integer(d_phi + d_psi)
      self$reparam <- torch::torch_tensor(
        c(rep(FALSE, d_phi), rep(TRUE, d_psi)),
        dtype = torch::torch_bool()
      )
      class(self) <- unique(c("lumos_posterior", class(self)))
      invisible(self)
    },

    marginal = function(name) {
      if (!name %in% names(private$.marginals)) {
        stop(sprintf("lumos: unknown parameter `%s` in posterior", name), call. = FALSE)
      }
      private$.marginals[[name]]
    },

    conditional = function(phi) {
      if (is.null(private$.cond_fn)) {
        stop("lumos: no `cond_fn` supplied for conditional posterior", call. = FALSE)
      }
      private$.cond_fn(post_as_f64(phi))
    },

    rsample = function(sample_shape = integer(0)) {
      stop(
        "lumos: `lumos_posterior` does not support `rsample()`; use `post$conditional(phi)$rsample()`",
        call. = FALSE
      )
    },

    sample = function(sample_shape = integer(0)) {
      if (is.null(private$.sir_weights)) {
        stop("lumos: cannot sample from a posterior with negative weights without `sir_weights`",
          call. = FALSE)
      }
      shp <- post_norm_shape(sample_shape)
      torch::with_no_grad({
        idx <- post_cat_sample(private$.sir_weights, shp)
        flat_idx <- idx$reshape(-1L)
        phi_s <- private$.phi_nodes$index_select(1L, flat_idx)
        parts <- list(phi_s)
        for (nm in self$psi_names) {
          loc_v <- post_as_f64(private$.psi_locs[[nm]])
          tril_v <- if (!is.null(private$.psi_tril)) private$.psi_tril[[nm]] else NULL
          if (!is.null(tril_v)) {
            tril_t <- post_as_f64(tril_v)
            l_s <- tril_t$index_select(1L, flat_idx)
            if (l_s$dim() == 4L) {
              mu_s <- loc_v$permute(c(3L, 1L, 2L))$index_select(1L, flat_idx)
              eps <- torch::torch_randn_like(mu_s, dtype = torch::torch_float64())
              draw <- mu_s + torch::torch_matmul(l_s, eps$unsqueeze(-1L))$squeeze(-1L)
              parts[[length(parts) + 1L]] <- draw$reshape(c(flat_idx$shape[1L], -1L))
            } else {
              mu_s <- loc_v$index_select(2L, flat_idx)$t()
              eps <- torch::torch_randn_like(mu_s, dtype = torch::torch_float64())
              parts[[length(parts) + 1L]] <- mu_s + torch::torch_matmul(l_s, eps$unsqueeze(-1L))$squeeze(-1L)
            }
          } else {
            sc_v <- post_as_f64(private$.psi_scales[[nm]])
            if (loc_v$dim() == 1L) {
              mu_s <- loc_v$index_select(1L, flat_idx)$unsqueeze(2L)
              sd_s <- sc_v$index_select(1L, flat_idx)$unsqueeze(2L)
            } else {
              mu_s <- loc_v$index_select(2L, flat_idx)$t()
              sd_s <- sc_v$index_select(2L, flat_idx)$t()
            }
            eps <- torch::torch_randn_like(mu_s, dtype = torch::torch_float64())
            parts[[length(parts) + 1L]] <- mu_s + eps * sd_s
          }
        }
        out <- torch::torch_cat(parts, dim = 2L)
        if (length(shp) == 0L) {
          out$squeeze(1L)
        } else {
          out$reshape(c(shp, private$.event_shape))
        }
      })
    },

    log_prob = function(value) {
      val <- post_as_f64(value)
      if (private$.d_phi == 1L && private$.d_psi == 0L) {
        return(private$.marginals[[self$phi_names[1L]]]$log_prob(val))
      }
      if (!is.null(private$.joint_log_prob_fn)) {
        return(post_ensure_f64(private$.joint_log_prob_fn(val)))
      }
      stop(
        "lumos: joint `log_prob()` for d_phi > 1 requires `joint_log_prob_fn` ",
        "(outer parameters are correlated); use `post$marginal(name)$log_prob()`",
        call. = FALSE
      )
    },

    cdf = function(value) {
      if (private$.event_shape == 1L) {
        return(private$.marginals[[1L]]$cdf(value))
      }
      stop("lumos: multivariate `cdf()` is not defined; use `post$marginal(name)$cdf()`", call. = FALSE)
    },

    icdf = function(value) {
      if (private$.event_shape == 1L) {
        return(private$.marginals[[1L]]$icdf(value))
      }
      stop("lumos: multivariate `icdf()` is not defined; use `post$marginal(name)$icdf()`", call. = FALSE)
    }
  ),
  active = list(
    batch_shape = function() private$.batch_shape,
    event_shape = function() private$.event_shape,
    mean = function() {
      parts <- lapply(names(private$.marginals), function(nm) {
        m <- private$.marginals[[nm]]$mean
        if (m$dim() == 0L) m$unsqueeze(1L) else m$reshape(-1L)
      })
      post_ensure_f64(torch::torch_cat(parts, dim = 1L))
    },
    variance = function() {
      parts <- lapply(names(private$.marginals), function(nm) {
        v <- private$.marginals[[nm]]$variance
        if (v$dim() == 0L) v$unsqueeze(1L) else v$reshape(-1L)
      })
      post_ensure_f64(torch::torch_cat(parts, dim = 1L))
    },
    stddev = function() {
      post_ensure_f64(torch::torch_sqrt(self$variance))
    }
  ),
  private = list(
    .phi_nodes = NULL,
    .phi_weights = NULL,
    .sir_weights = NULL,
    .phi_scales = NULL,
    .psi_locs = NULL,
    .psi_scales = NULL,
    .psi_tril = NULL,
    .cond_fn = NULL,
    .joint_log_prob_fn = NULL,
    .marginals = NULL,
    .d_phi = 0L,
    .d_psi = 0L,
    .batch_shape = integer(0),
    .event_shape = integer(0)
  )
)

lumos_posterior <- function(
  phi_nodes,
  phi_weights,
  phi_names = NULL,
  psi_names = character(0),
  psi_locs = NULL,
  psi_scales = NULL,
  psi_tril = NULL,
  cond_fn = NULL,
  phi_scales = NULL,
  sir_weights = NULL,
  joint_log_prob_fn = NULL,
  outer_log_pdfs = NULL
) {
  jaba_posterior_cls$new(
    phi_nodes = phi_nodes,
    phi_weights = phi_weights,
    phi_names = phi_names,
    psi_names = psi_names,
    psi_locs = psi_locs,
    psi_scales = psi_scales,
    psi_tril = psi_tril,
    cond_fn = cond_fn,
    phi_scales = phi_scales,
    sir_weights = sir_weights,
    joint_log_prob_fn = joint_log_prob_fn,
    outer_log_pdfs = outer_log_pdfs
  )
}

jaba_posterior <- lumos_posterior

# ---- S3 包裝函數（lumos_* 主命名 + jaba_* 相容別名）----

lumos_dpost <- function(post, x, par = NULL, log = FALSE) {
  target <- if (is.null(par)) post else post$marginal(par)
  lp <- target$log_prob(post_as_f64(x))
  torch::as_array(if (isTRUE(log)) lp else torch::torch_exp(lp))
}

lumos_ppost <- function(post, q, par = NULL) {
  target <- if (is.null(par)) post else post$marginal(par)
  torch::as_array(target$cdf(post_as_f64(q)))
}

lumos_qpost <- function(post, p, par = NULL) {
  target <- if (is.null(par)) post else post$marginal(par)
  torch::as_array(target$icdf(post_as_f64(p)))
}

lumos_rpost <- function(post, n = 1000L, par = NULL) {
  target <- if (is.null(par)) post else post$marginal(par)
  torch::as_array(target$sample(as.integer(n)))
}

jaba_dpost <- lumos_dpost
jaba_ppost <- lumos_ppost
jaba_qpost <- lumos_qpost
jaba_rpost <- lumos_rpost
