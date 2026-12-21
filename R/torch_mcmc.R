# Batched Gradient-Based MCMC in strict float64 R torch:
#   1. lumos_batched_mala()  — Preconditioned Batched MALA (L = 1)
#   2. lumos_chees_hmc()     — Preconditioned Batched ChEES-HMC (Hoffman et al., 2021)
# All C chains evolve synchronously as a [C, D] float64 tensor (zero dynamic branching,
# CPU multi-thread and CUDA f64 ready).

# ---- Internal helpers ----

mcmc_eval_val_grad <- function(log_prob_fn, z, val_grad_fn = NULL) {
  if (!is.null(val_grad_fn)) {
    z_m <- as.matrix(z$detach()$to(device = "cpu"))
    rg <- val_grad_fn(z_m)
    dev <- z$device
    lp_t <- torch::torch_tensor(as.numeric(rg$lp), dtype = torch::torch_float64(), device = dev)$clone()
    gr_t <- torch::torch_tensor(as.matrix(rg$grad), dtype = torch::torch_float64(), device = dev)$clone()
    return(list(lp = lp_t, grad = gr_t))
  }
  z_req <- z$detach()$requires_grad_(TRUE)
  lp <- log_prob_fn(z_req)
  if (lp$ndim != 1L || lp$shape[1L] != z$shape[1L]) {
    stop(sprintf("lumos MCMC: `log_prob_fn(z)` must return a 1D tensor of length C = %d (got shape [%s])",
      z$shape[1L], paste(lp$shape, collapse = ",")), call. = FALSE)
  }
  lp_safe <- torch::torch_where(torch::torch_isfinite(lp), lp, z_req$sum(dim = 2L) * 0.0)
  g <- torch::autograd_grad(lp_safe$sum(), z_req)[[1L]]
  list(lp = lp$detach(), grad = g$detach())
}

mcmc_init_whitened <- function(init, n_chains, init_sd, pc, to_w, dev) {
  if (inherits(init, "torch_tensor")) {
    z0 <- init$to(dtype = torch::torch_float64(), device = dev)
    if (z0$ndim == 1L) {
      d <- z0$shape[1L]
      w0 <- to_w(z0$unsqueeze(1L))$expand(c(n_chains, d))$clone()
      return(w0 + torch::torch_randn(c(n_chains, d), dtype = torch::torch_float64(), device = dev) * init_sd)
    }
    return(to_w(z0))
  }
  if (is.matrix(init)) {
    return(to_w(torch::torch_tensor(init, dtype = torch::torch_float64(), device = dev)$clone()))
  }
  v <- as.numeric(init)
  d <- length(v)
  z0 <- torch::torch_tensor(v, dtype = torch::torch_float64(), device = dev)$clone()$unsqueeze(1L)
  w0 <- to_w(z0)$expand(c(n_chains, d))$clone()
  w0 + torch::torch_randn(c(n_chains, d), dtype = torch::torch_float64(), device = dev) * init_sd
}

mcmc_sanitize_init <- function(w, cur, init, init_sd, to_w, eval_w, dev) {
  C <- w$shape[1L]
  D <- w$shape[2L]
  ok <- torch::torch_isfinite(cur$lp) & torch::torch_isfinite(cur$grad)$all(dim = 2L)
  if (!isTRUE(as.logical(ok$all()$item()))) {
    is_vec_init <- !(is.matrix(init) || (inherits(init, "torch_tensor") && init$ndim == 2L))
    if (is_vec_init) {
      z0 <- if (inherits(init, "torch_tensor")) {
        init$to(dtype = torch::torch_float64(), device = dev)$unsqueeze(1L)
      } else {
        torch::torch_tensor(as.numeric(init), dtype = torch::torch_float64(), device = dev)$clone()$unsqueeze(1L)
      }
      w_base <- to_w(z0)$expand(c(C, D))$clone()
      for (r in seq_len(6L)) {
        if (isTRUE(as.logical(ok$all()$item()))) break
        sd_r <- if (r < 6L) init_sd * (0.5^r) else 0.0
        w_try <- if (sd_r > 0) {
          w_base + torch::torch_randn(c(C, D), dtype = torch::torch_float64(), device = dev) * sd_r
        } else {
          w_base$clone()
        }
        w <- torch::torch_where(ok$unsqueeze(2L), w, w_try)
        cur <- eval_w(w)
        ok <- torch::torch_isfinite(cur$lp) & torch::torch_isfinite(cur$grad)$all(dim = 2L)
      }
    }
    # For any chain still non-finite (e.g. user-supplied out-of-bounds matrix row), zero its gradient
    # so random-walk proposals can step back into finite support cleanly instead of poisoning mean_fwd.
    if (!isTRUE(as.logical(ok$all()$item()))) {
      cur$lp <- torch::torch_where(ok, cur$lp, torch::torch_full_like(cur$lp, -Inf))
      cur$grad <- torch::torch_where(ok$unsqueeze(2L), cur$grad, torch::torch_zeros_like(cur$grad))
    }
  }
  list(w = w, cur = cur)
}
mcmc_make_precond <- function(d, precond, dev) {
  if (is.null(precond)) {
    return(list(
      mode = "diag",
      scale = torch::torch_ones(d, dtype = torch::torch_float64(), device = dev)
    ))
  }
  if (is.matrix(precond) || (inherits(precond, "torch_tensor") && precond$ndim == 2L)) {
    cov_t <- if (inherits(precond, "torch_tensor")) {
      precond$to(dtype = torch::torch_float64(), device = dev)$clone()
    } else {
      torch::torch_tensor(precond, dtype = torch::torch_float64(), device = dev)$clone()
    }
    ch <- torch::linalg_cholesky_ex(cov_t)
    L <- ch[[1L]]
    if (as.integer(ch[[2L]]$item()) != 0L) {
      # Fallback to diagonal SD if matrix not PD
      sd_v <- torch::torch_sqrt(torch::torch_clamp(torch::torch_diag(cov_t), min = 1e-8))
      return(list(mode = "diag", scale = sd_v))
    }
    return(list(mode = "full", L = L))
  }
  sd_t <- if (inherits(precond, "torch_tensor")) {
    precond$to(dtype = torch::torch_float64(), device = dev)$clone()
  } else {
    torch::torch_tensor(as.numeric(precond), dtype = torch::torch_float64(), device = dev)$clone()
  }
  list(mode = "diag", scale = torch::torch_clamp(sd_t, min = 1e-4))
}

# Split-Rhat (Vehtari et al. 2021) and Geyer initial-positive-sequence ESS
# draws: numeric array [n_samples, n_chains, D]
mcmc_diagnostics <- function(draws, par_names = NULL) {
  S <- dim(draws)[1L]
  C <- dim(draws)[2L]
  D <- dim(draws)[3L]
  if (is.null(par_names)) par_names <- paste0("p", seq_len(D))

  half <- floor(S / 2L)
  out <- data.frame(
    param = par_names,
    mean = numeric(D),
    sd = numeric(D),
    q025 = numeric(D),
    q50 = numeric(D),
    q975 = numeric(D),
    rhat = numeric(D),
    ess = numeric(D),
    stringsAsFactors = FALSE
  )

  for (j in seq_len(D)) {
    mat <- draws[, , j, drop = TRUE] # S x C
    if (!is.matrix(mat)) mat <- matrix(mat, S, C)
    all_v <- as.numeric(mat)
    out$mean[j] <- mean(all_v)
    out$sd[j] <- stats::sd(all_v)
    qs <- stats::quantile(all_v, probs = c(0.025, 0.5, 0.975), names = FALSE)
    out$q025[j] <- qs[1L]; out$q50[j] <- qs[2L]; out$q975[j] <- qs[3L]

    # Split chains: 2*C chains of length half
    if (half >= 4L && C >= 2L) {
      sp <- cbind(mat[seq_len(half), , drop = FALSE], mat[half + seq_len(half), , drop = FALSE])
      M <- ncol(sp)
      N <- nrow(sp)
      chain_means <- colMeans(sp)
      chain_vars <- apply(sp, 2L, stats::var)
      W <- mean(chain_vars)
      B <- N * stats::var(chain_means)
      var_hat <- ((N - 1) / N) * W + (1 / N) * B
      # every chain constant: at different values the chains have not mixed (Inf), at one value there is nothing to say
      out$rhat[j] <- if (W > 0) sqrt(var_hat / W) else if (B > 0) Inf else NA_real_

      # Bulk ESS via split-chain autocorrelation (Geyer 1992 initial monotone positive sequence)
      if (var_hat > 0) {
        max_lag <- N - 1L
        # Average autocovariance across M split chains
        sp_c <- sweep(sp, 2L, chain_means, "-")
        # 各延遲的自我共變數用 FFT 一次算完：補零到 2N 以上，沒有繞回，和逐延遲加總相同（O(N log N)，不是 O(N^2)）
        Np <- stats::nextn(2L * N)
        acov <- rowMeans(apply(sp_c, 2L, function(x) {
          Re(stats::fft(Mod(stats::fft(c(x, numeric(Np - N))))^2, inverse = TRUE))[seq_len(N)] / Np
        })) / N
        rho <- 1 - (W - acov[-1L]) / var_hat
        # Even-odd pairs: P_0 = 1 + rho[1], P_m = rho[2m] + rho[2m+1] (guaranteed >= 0 for reversible chains)
        p_prev <- if (max_lag >= 1L && is.finite(rho[1L])) 1 + rho[1L] else 1
        pair_sum <- p_prev
        k <- 2L
        while (k + 1L <= max_lag) {
          pair <- rho[k] + rho[k + 1L]
          if (!is.finite(pair) || pair <= 0) break
          if (pair > p_prev) pair <- p_prev
          pair_sum <- pair_sum + pair
          p_prev <- pair
          k <- k + 2L
        }
        tau <- max(1.0, -1.0 + 2.0 * pair_sum)
        out$ess[j] <- min(M * N, (M * N) / tau)
      } else {
        out$ess[j] <- M * N
      }
    } else {
      out$rhat[j] <- NA_real_
      out$ess[j] <- NA_real_
    }
  }
  out
}

#' Preconditioned Batched MALA in strict float64 R torch
#'
#' Runs `n_chains` Metropolis-Adjusted Langevin Algorithm (MALA) chains
#' synchronously as a `[n_chains, D]` float64 tensor with dual-averaging
#' step-size adaptation and optional diagonal or full-covariance preconditioning.
#'
#' @param log_prob_fn Function taking a `[C, D]` float64 torch tensor and returning
#'   a `[C]` float64 tensor of log-probabilities.
#' @param init Length-`D` numeric vector (jittered into `n_chains`), or `[C, D]` matrix/tensor.
#' @param n_chains Number of parallel chains (default `32L`).
#' @param n_warmup Warm-up iterations for step-size and mass adaptation.
#' @param n_samples Post-warmup sampling iterations per chain.
#' @param step_size Initial MALA step size.
#' @param target_accept Target acceptance rate (default `0.574`).
#' @param precond Optional length-`D` SD vector or `D x D` covariance matrix.
#' @param adapt_mass Logical; if `TRUE` and `precond` is `NULL`, adapts diagonal
#'   scale from cross-chain SD during warm-up.
#' @param init_sd Jitter SD when `init` is a single vector.
#' @param par_names Optional parameter names for summary table.
#' @param seed Random seed.
#' @param device Target torch device (`"cpu"` or `"cuda"`, defaults to `lumos_device()`).
#' @param trace Logical; print periodic progress.
#' @return A list of class `"lumos_mcmc"` with `draws` (`[n_samples, n_chains, D]`),
#'   `summary`, `accept_rate`, `step_size`, `elapsed`, and `method = "batched_mala"`.
#' @export
lumos_batched_mala <- function(log_prob_fn = NULL, init, n_chains = 32L, n_warmup = 200L,
                               n_samples = 200L, step_size = 0.1, target_accept = 0.574,
                               precond = NULL, adapt_mass = TRUE, init_sd = 0.2,
                               par_names = NULL, seed = 1L, device = NULL,
                               val_grad_fn = NULL, trace = FALSE) {
  if (is.null(log_prob_fn) && is.null(val_grad_fn)) {
    stop("lumos_batched_mala: supply either `log_prob_fn` or `val_grad_fn`", call. = FALSE)
  }
  # seed only this run: the caller's global torch generator is restored on exit
  old_rng <- torch::torch_get_rng_state()
  on.exit(torch::torch_set_rng_state(old_rng), add = TRUE)
  torch::torch_manual_seed(as.integer(seed))
  dev <- if (is.null(device)) lumos_device("cpu") else lumos_device(device)
  n_chains <- as.integer(n_chains)
  n_warmup <- as.integer(n_warmup)
  n_samples <- as.integer(n_samples)

  D <- if (is.matrix(init) || (inherits(init, "torch_tensor") && init$ndim == 2L)) ncol(init) else length(init)
  pc <- mcmc_make_precond(D, precond, dev)

  # Map whitened w <-> original z
  to_z <- function(w) {
    if (pc$mode == "full") torch::torch_matmul(w, pc$L$t()) else w * pc$scale$unsqueeze(1L)
  }
  to_w <- function(z_t) {
    if (pc$mode == "full") {
      torch::linalg_solve_triangular(pc$L, z_t$t(), upper = FALSE)$t()
    } else {
      z_t / pc$scale$unsqueeze(1L)
    }
  }
  eval_w <- function(w) {
    vg <- mcmc_eval_val_grad(log_prob_fn, to_z(w), val_grad_fn = val_grad_fn)
    gw <- if (pc$mode == "full") torch::torch_matmul(vg$grad, pc$L) else vg$grad * pc$scale$unsqueeze(1L)
    list(lp = vg$lp, grad = gw)
  }

  w <- mcmc_init_whitened(init, n_chains, init_sd, pc, to_w, dev)
  C <- w$shape[1L]
  cur <- eval_w(w)
  init_fix <- mcmc_sanitize_init(w, cur, init, init_sd, to_w, eval_w, dev)
  w <- init_fix$w
  cur <- init_fix$cur

  # Dual averaging state (Hoffman & Gelman 2014): when preconditioned/whitened, step_size is already O(1)
  log_eps <- log(step_size)
  mu_da <- log((if (!is.null(precond)) 2.0 else 10.0) * step_size)
  log_eps_bar <- log_eps
  H_da <- 0
  m_da <- 0L
  gamma_da <- 0.05; t0_da <- 10; kappa_da <- 0.75

  draws <- array(NA_real_, dim = c(n_samples, C, D))
  acc_hist <- numeric(n_warmup + n_samples)
  t0 <- proc.time()[["elapsed"]]
  n_tot <- n_warmup + n_samples
  mass_mid <- max(20L, floor(n_warmup * 0.5))

  for (it in seq_len(n_tot)) {
    eps <- exp(log_eps)
    half_eps2 <- 0.5 * eps * eps

    # MALA proposal: w' = w + 0.5 * eps^2 * grad(w) + eps * xi
    xi <- torch::torch_randn(c(C, D), dtype = torch::torch_float64(), device = dev)
    mean_fwd <- w + half_eps2 * cur$grad
    w_prop <- mean_fwd + eps * xi
    prop <- eval_w(w_prop)

    # Reverse proposal log density ratio
    mean_rev <- w_prop + half_eps2 * prop$grad
    lq_rev <- -0.5 * torch::torch_sum(((w - mean_rev) / eps)^2, dim = 2L)
    lq_fwd <- -0.5 * torch::torch_sum(xi^2, dim = 2L)
    log_alpha <- (prop$lp - cur$lp) + (lq_rev - lq_fwd)

    # Reject any non-finite proposal cleanly; allow finite proposals to escape cur$lp = -Inf (log_alpha = +Inf -> accept prob 1)
    prop_ok <- torch::torch_isfinite(prop$lp) &
      torch::torch_isfinite(prop$grad)$all(dim = 2L) &
      torch::torch_isfinite(lq_rev) &
      torch::torch_isfinite(lq_fwd) &
      !torch::torch_isnan(log_alpha)
    safe_la <- torch::torch_where(prop_ok, torch::torch_clamp(log_alpha, max = 0.0), torch::torch_full_like(log_alpha, -Inf))
    alpha_prob <- torch::torch_clamp(torch::torch_exp(safe_la), max = 1.0)
    u_rand <- torch::torch_rand(C, dtype = torch::torch_float64(), device = dev)
    accept <- torch::torch_log(u_rand) < safe_la

    acc_col <- accept$unsqueeze(2L)
    w <- torch::torch_where(acc_col, w_prop, w)
    cur$lp <- torch::torch_where(accept, prop$lp, cur$lp)
    cur$grad <- torch::torch_where(acc_col, prop$grad, cur$grad)
    mean_acc <- as.numeric(alpha_prob$mean()$item())
    acc_hist[it] <- mean_acc

    if (it <= n_warmup) {
      # Dual averaging step-size update
      m_da <- m_da + 1L
      eta_da <- 1 / (m_da + t0_da)
      H_da <- (1 - eta_da) * H_da + eta_da * (target_accept - mean_acc)
      log_eps <- mu_da - (sqrt(m_da) / gamma_da) * H_da
      log_eps <- min(max(log_eps, log(1e-5)), log(5.0))
      w_bar <- m_da^(-kappa_da)
      log_eps_bar <- w_bar * log_eps + (1 - w_bar) * log_eps_bar

      # Mid-warmup diagonal mass preconditioning from cross-chain SD (requires C >= 2)
      if (isTRUE(adapt_mass) && is.null(precond) && C >= 2L && it == mass_mid) {
        z_cur <- to_z(w)
        sd_est <- torch::torch_clamp(z_cur$std(dim = 1L), min = 1e-3, max = 1e3)
        pc$scale <- sd_est$detach()
        w <- to_w(z_cur)
        cur <- eval_w(w)
        # Reset dual averaging cleanly for new scale
        mu_da <- log(10 * exp(log_eps))
        log_eps_bar <- log_eps
        H_da <- 0
        m_da <- 0L
      }
      if (it == n_warmup) log_eps <- log_eps_bar
    } else {
      z_out <- as.matrix(to_z(w)$to(device = "cpu"))
      draws[it - n_warmup, , ] <- z_out
    }
    if (isTRUE(trace) && (it %% 50L == 0L || it == n_tot)) {
      message(sprintf("lumos_batched_mala: iter %d/%d  eps=%.4f  acc=%.2f", it, n_tot, exp(log_eps), mean_acc))
    }
  }
  elapsed <- proc.time()[["elapsed"]] - t0
  summ <- mcmc_diagnostics(draws, par_names = par_names)

  structure(list(
    draws = draws,
    summary = summ,
    accept_rate = mean(acc_hist[(n_warmup + 1L):n_tot]),
    step_size = exp(log_eps),
    elapsed = elapsed,
    n_chains = C,
    n_samples = n_samples,
    method = "batched_mala"
  ), class = "lumos_mcmc")
}

#' Preconditioned Batched ChEES-HMC in strict float64 R torch
#'
#' Implements Hoffman et al.'s (2021) ChEES-HMC (Change in the Estimator of the
#' Expected Square adaptive trajectory-length HMC) across `n_chains` synchronous
#' `[C, D]` float64 chains, with dual-averaging step-size adaptation, trajectory
#' jittering, and cross-chain mass preconditioning.
#'
#' @param log_prob_fn Function taking a `[C, D]` float64 torch tensor and returning
#'   a `[C]` float64 tensor of log-probabilities.
#' @param init Length-`D` numeric vector (jittered into `n_chains`), or `[C, D]` matrix/tensor.
#' @param n_chains Number of parallel chains (default `32L`).
#' @param n_warmup Warm-up iterations for step-size, mass, and ChEES trajectory adaptation.
#' @param n_samples Post-warmup sampling iterations per chain.
#' @param step_size Initial leapfrog step size.
#' @param num_leapfrog Initial number of leapfrog steps.
#' @param max_leapfrog Maximum allowed leapfrog steps (default `32L`).
#' @param target_accept Target acceptance rate (default `0.65`).
#' @param jitter Logical; randomize leapfrog count in `[ceiling(L/2), L]` to avoid periodicity.
#' @param precond Optional length-`D` SD vector or `D x D` covariance matrix.
#' @param adapt_mass Logical; adapt diagonal mass matrix from cross-chain SD during warm-up.
#' @param init_sd Jitter SD when `init` is a single vector.
#' @param par_names Optional parameter names for summary table.
#' @param seed Random seed.
#' @param device Target torch device (`"cpu"` or `"cuda"`, defaults to `lumos_device()`).
#' @param trace Logical; print periodic progress.
#' @return A list of class `"lumos_mcmc"` with `draws` (`[n_samples, n_chains, D]`),
#'   `summary`, `accept_rate`, `step_size`, `num_leapfrog`, `elapsed`, and `method = "chees_hmc"`.
#' @export
lumos_chees_hmc <- function(log_prob_fn = NULL, init, n_chains = 32L, n_warmup = 300L,
                            n_samples = 200L, step_size = 0.05, num_leapfrog = 8L,
                            max_leapfrog = 32L, target_accept = 0.65, jitter = TRUE,
                            precond = NULL, adapt_mass = TRUE, init_sd = 0.2,
                            par_names = NULL, seed = 1L, device = NULL,
                            val_grad_fn = NULL, trace = FALSE) {
  if (is.null(log_prob_fn) && is.null(val_grad_fn)) {
    stop("lumos_chees_hmc: supply either `log_prob_fn` or `val_grad_fn`", call. = FALSE)
  }
  # seed only this run: the caller's global torch generator is restored on exit
  old_rng <- torch::torch_get_rng_state()
  on.exit(torch::torch_set_rng_state(old_rng), add = TRUE)
  torch::torch_manual_seed(as.integer(seed))
  dev <- if (is.null(device)) lumos_device("cpu") else lumos_device(device)
  n_chains <- as.integer(n_chains)
  n_warmup <- as.integer(n_warmup)
  n_samples <- as.integer(n_samples)
  max_leapfrog <- as.integer(max_leapfrog)

  D <- if (is.matrix(init) || (inherits(init, "torch_tensor") && init$ndim == 2L)) ncol(init) else length(init)
  pc <- mcmc_make_precond(D, precond, dev)

  to_z <- function(w) {
    if (pc$mode == "full") torch::torch_matmul(w, pc$L$t()) else w * pc$scale$unsqueeze(1L)
  }
  to_w <- function(z_t) {
    if (pc$mode == "full") {
      torch::linalg_solve_triangular(pc$L, z_t$t(), upper = FALSE)$t()
    } else {
      z_t / pc$scale$unsqueeze(1L)
    }
  }
  eval_w <- function(w) {
    vg <- mcmc_eval_val_grad(log_prob_fn, to_z(w), val_grad_fn = val_grad_fn)
    gw <- if (pc$mode == "full") torch::torch_matmul(vg$grad, pc$L) else vg$grad * pc$scale$unsqueeze(1L)
    list(lp = vg$lp, grad = gw)
  }

  w <- mcmc_init_whitened(init, n_chains, init_sd, pc, to_w, dev)
  C <- w$shape[1L]
  cur <- eval_w(w)
  init_fix <- mcmc_sanitize_init(w, cur, init, init_sd, to_w, eval_w, dev)
  w <- init_fix$w
  cur <- init_fix$cur

  # Dual averaging for step size
  log_eps <- log(step_size)
  # as in lumos_batched_mala(): when preconditioned/whitened the step size is already O(1), so aim near 2x, not 10x
  mu_da <- log((if (!is.null(precond)) 2.0 else 10.0) * step_size)
  log_eps_bar <- log_eps
  H_da <- 0
  m_da <- 0L
  gamma_da <- 0.05; t0_da <- 10; kappa_da <- 0.75

  # ChEES trajectory length adaptation state (log_T = log(num_leapfrog * eps))
  log_T <- log(max(1L, as.integer(num_leapfrog)) * step_size)
  log_T_bar <- log_T
  chees_lr <- 0.05
  chees_m <- 0; chees_v <- 0

  draws <- array(NA_real_, dim = c(n_samples, C, D))
  acc_hist <- numeric(n_warmup + n_samples)
  t0 <- proc.time()[["elapsed"]]
  n_tot <- n_warmup + n_samples
  mass_pts <- unique(as.integer(floor(n_warmup * c(0.35, 0.70))))

  for (it in seq_len(n_tot)) {
    eps <- exp(log_eps)
    L_nom <- max(1L, min(max_leapfrog, as.integer(round(exp(log_T) / eps))))
    L_it <- if (isTRUE(jitter) && L_nom > 1L) {
      lo_l <- max(1L, as.integer(ceiling(L_nom * 0.5)))
      as.integer(torch::torch_randint(lo_l, L_nom + 1L, size = 1L)$item())
    } else {
      L_nom
    }

    # Draw standard normal momentum [C, D]
    r0 <- torch::torch_randn(c(C, D), dtype = torch::torch_float64(), device = dev)
    w_p <- w$clone()
    r_p <- r0 + 0.5 * eps * cur$grad
    prop_g <- cur$grad
    for (lf in seq_len(L_it)) {
      w_p <- w_p + eps * r_p
      ev <- eval_w(w_p)
      prop_g <- ev$grad
      if (lf < L_it) {
        r_p <- r_p + eps * prop_g
      } else {
        r_p <- r_p + 0.5 * eps * prop_g
      }
    }
    prop_lp <- ev$lp

    # Hamiltonian acceptance ratio
    kin0 <- 0.5 * torch::torch_sum(r0^2, dim = 2L)
    kin1 <- 0.5 * torch::torch_sum(r_p^2, dim = 2L)
    log_alpha <- (prop_lp - cur$lp) - (kin1 - kin0)
    prop_ok <- torch::torch_isfinite(prop_lp) &
      torch::torch_isfinite(prop_g)$all(dim = 2L) &
      torch::torch_isfinite(kin1) &
      !torch::torch_isnan(log_alpha)
    safe_la <- torch::torch_where(prop_ok, torch::torch_clamp(log_alpha, max = 0.0), torch::torch_full_like(log_alpha, -Inf))
    alpha_prob <- torch::torch_clamp(torch::torch_exp(safe_la), max = 1.0)
    u_rand <- torch::torch_rand(C, dtype = torch::torch_float64(), device = dev)
    accept <- torch::torch_log(u_rand) < safe_la

    # ChEES gradient before updating w (Hoffman et al. 2021 Eq. 6)
    if (it <= n_warmup && it > 10L) {
      cg <- mcmc_chees_grad(w, w_p, r_p, alpha_prob, L_it * eps)
      chees_g_c <- cg$terms
      w_sum <- cg$w_sum
      if (is.finite(w_sum) && w_sum > 1e-6) {
        g_chees <- as.numeric((chees_g_c$sum() / w_sum)$item())
        if (is.finite(g_chees)) {
          # Adam ascent on log_T
          t_c <- it - 10L
          chees_m <- 0.9 * chees_m + 0.1 * g_chees
          chees_v <- 0.999 * chees_v + 0.001 * g_chees^2
          m_hat <- chees_m / (1 - 0.9^t_c)
          v_hat <- chees_v / (1 - 0.999^t_c)
          log_T <- log_T + chees_lr * m_hat / (sqrt(v_hat) + 1e-8)
          log_T <- min(max(log_T, log(eps)), log(max_leapfrog * eps))
          log_T_bar <- 0.95 * log_T_bar + 0.05 * log_T
        }
      }
    }

    acc_col <- accept$unsqueeze(2L)
    w <- torch::torch_where(acc_col, w_p, w)
    cur$lp <- torch::torch_where(accept, prop_lp, cur$lp)
    cur$grad <- torch::torch_where(acc_col, prop_g, cur$grad)
    mean_acc <- as.numeric(alpha_prob$mean()$item())
    acc_hist[it] <- mean_acc

    if (it <= n_warmup) {
      m_da <- m_da + 1L
      eta_da <- 1 / (m_da + t0_da)
      H_da <- (1 - eta_da) * H_da + eta_da * (target_accept - mean_acc)
      log_eps <- mu_da - (sqrt(m_da) / gamma_da) * H_da
      log_eps <- min(max(log_eps, log(1e-5)), log(2.0))
      w_bar <- m_da^(-kappa_da)
      log_eps_bar <- w_bar * log_eps + (1 - w_bar) * log_eps_bar

      if (isTRUE(adapt_mass) && is.null(precond) && C >= 2L && it %in% mass_pts) {
        z_cur <- to_z(w)
        sd_est <- torch::torch_clamp(z_cur$std(dim = 1L), min = 1e-3, max = 1e3)
        pc$scale <- sd_est$detach()
        w <- to_w(z_cur)
        cur <- eval_w(w)
        mu_da <- log(10 * exp(log_eps))
        log_eps_bar <- log_eps
        H_da <- 0
        m_da <- 0L
      }
      if (it == n_warmup) {
        log_eps <- log_eps_bar
        log_T <- log_T_bar
      }
    } else {
      z_out <- as.matrix(to_z(w)$to(device = "cpu"))
      draws[it - n_warmup, , ] <- z_out
    }
    if (isTRUE(trace) && (it %% 50L == 0L || it == n_tot)) {
      message(sprintf("lumos_chees_hmc: iter %d/%d  eps=%.4f  L=%d  acc=%.2f",
        it, n_tot, exp(log_eps), L_nom, mean_acc))
    }
  }
  elapsed <- proc.time()[["elapsed"]] - t0
  L_final <- max(1L, min(max_leapfrog, as.integer(round(exp(log_T) / exp(log_eps)))))
  summ <- mcmc_diagnostics(draws, par_names = par_names)

  structure(list(
    draws = draws,
    summary = summ,
    accept_rate = mean(acc_hist[(n_warmup + 1L):n_tot]),
    step_size = exp(log_eps),
    num_leapfrog = L_final,
    elapsed = elapsed,
    n_chains = C,
    n_samples = n_samples,
    method = "chees_hmc"
  ), class = "lumos_mcmc")
}

#' @export
print.lumos_mcmc <- function(x, ...) {
  cat(sprintf("lumos %s (%d chains x %d samples = %d draws, elapsed %.2fs, acc %.2f, eps %.4f%s)\n",
    x$method, x$n_chains, x$n_samples, x$n_chains * x$n_samples, x$elapsed, x$accept_rate, x$step_size,
    if (!is.null(x$num_leapfrog)) sprintf(", L = %d", x$num_leapfrog) else ""))
  df <- x$summary
  num_cols <- setdiff(names(df), "param")
  df[num_cols] <- lapply(df[num_cols], round, 4)
  print(df, row.names = FALSE)
  invisible(x)
}

# ChEES trajectory-length gradient terms (Hoffman et al. 2021 Eq. 6), as TFP's chees_criterion: a chain whose proposal is
# not finite, or whose accept probability is 0, gets weight 0, and the proposals are centred on their accept-probability
# weighted mean, so one diverging chain neither moves the centre of the others nor enters the sum.
# Returns the per-chain terms (sum them and divide by w_sum) and w_sum.
mcmc_chees_grad <- function(w, w_p, r_p, alpha_prob, step_len) {
  ok <- torch::torch_isfinite(w_p)$all(dim = 2L) & torch::torch_isfinite(r_p)$all(dim = 2L) &
    torch::torch_isfinite(alpha_prob) & (alpha_prob > 0)
  zero <- torch::torch_zeros_like(alpha_prob)
  a_w <- torch::torch_where(ok, alpha_prob, zero)
  ok_c <- ok$unsqueeze(2L)
  wp_s <- torch::torch_where(ok_c, w_p, w)
  rp_s <- torch::torch_where(ok_c, r_p, torch::torch_zeros_like(r_p))
  a_sum <- a_w$sum()
  w_c <- w - w$mean(dim = 1L, keepdim = TRUE)
  wp_c <- wp_s - (a_w$unsqueeze(2L) * wp_s)$sum(dim = 1L, keepdim = TRUE) / a_sum$clamp(min = 1e-300)
  sq_diff <- torch::torch_sum(wp_c^2 - w_c^2, dim = 2L)
  dot_vr <- torch::torch_sum(wp_c * rp_s, dim = 2L)
  list(terms = torch::torch_where(ok, a_w * sq_diff * dot_vr * step_len, zero), w_sum = as.numeric(a_sum$item()))
}
