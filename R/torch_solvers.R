# Standalone DSL-free pure-tensor Laplace and GVA solvers returning lumos_laplace_normal posteriors

#' Standalone pure-tensor Laplace approximation solver (no DSL required)
#'
#' Finds the mode `u_hat = argmax log_joint_fn(u)` via damped Newton using exact
#' `torch::autograd_grad` gradients and Hessians, computes the Laplace log marginal
#' likelihood, and wraps the Gaussian approximation in a [lumos_laplace_normal()] posterior.
#'
#' @param log_joint_fn Function mapping a 1D float64 `torch_tensor` `u` (length `d`)
#'   to a scalar float64 `torch_tensor` representing `log p(y, u)`.
#' @param u_init Numeric vector or 1D `torch_tensor` of initial values (length `d`).
#' @param max_iter Maximum damped Newton iterations. Default `40L`.
#' @param tol Convergence tolerance on `max(abs(grad))`. Default `1e-10`.
#' @param damping Initial Levenberg damping fallback if Hessian is non-PD. Default `1e-6`.
#' @return A list with `mode`, `hessian`, `cov`, `chol_cov`, `log_joint`, `log_marginal`,
#'   `posterior` (`lumos_laplace_normal`), `converged`, `iterations`, and `max_grad`.
#' @export
lumos_laplace_solve <- function(log_joint_fn, u_init, max_iter = 40L, tol = 1e-10, damping = 1e-6) {
  if (!is.function(log_joint_fn)) {
    stop("lumos: lumos_laplace_solve() `log_joint_fn` must be a function", call. = FALSE)
  }
  u_cur <- td_as_f64(u_init)$detach()$reshape(c(-1L))
  dev <- td_device_of(u_cur)
  d <- as.integer(u_cur$numel())
  eye_d <- torch::torch_eye(d, dtype = torch::torch_float64(), device = dev)

  eval_fgh <- function(u_val) {
    u_t <- u_val$detach()$clone()$requires_grad_(TRUE)
    lj <- log_joint_fn(u_t)
    neg_lj <- -lj
    g <- torch::autograd_grad(neg_lj, u_t, create_graph = TRUE)[[1L]]
    H_rows <- vector("list", d)
    for (k in seq_len(d)) {
      hk <- torch::autograd_grad(g[k], u_t, retain_graph = (k < d), allow_unused = TRUE)[[1L]]
      H_rows[[k]] <- if (!is.null(hk) && !torch::is_undefined_tensor(hk)) {
        hk$detach()
      } else {
        torch::torch_zeros(d, dtype = torch::torch_float64(), device = dev)
      }
    }
    H <- torch::torch_stack(H_rows, dim = 1L)
    H <- (H + H$t()) * td_scalar(0.5, device = dev)
    list(
      f = as.numeric(neg_lj$detach()$to(device = "cpu")$item()),
      g = g$detach(),
      H = H
    )
  }

  conv <- FALSE
  gmax <- Inf
  it_used <- 0L
  last <- NULL

  for (it in seq_len(as.integer(max_iter))) {
    it_used <- it
    last <- eval_fgh(u_cur)
    gmax <- as.numeric(last$g$abs()$max()$to(device = "cpu")$item())
    if (is.finite(gmax) && gmax < tol) {
      conv <- TRUE
      break
    }

    lam <- 0
    step <- NULL
    repeat {
      H_d <- if (lam == 0) last$H else last$H + eye_d * td_scalar(lam, device = dev)
      ch <- torch::linalg_cholesky_ex(H_d)
      if (as.integer(ch$info$to(device = "cpu")$item()) == 0L) {
        step <- torch::torch_cholesky_solve(last$g$unsqueeze(2L), ch$L)$squeeze(2L)
        dir_d <- as.numeric(torch::torch_sum(step * last$g)$to(device = "cpu")$item())
        if (is.finite(dir_d) && dir_d > 0) break
      }
      lam <- if (lam == 0) damping else lam * 10
      if (lam > 1e8) {
        step <- NULL
        break
      }
    }
    if (is.null(step)) break

    alpha <- 1
    accepted <- FALSE
    repeat {
      u_try <- (u_cur - step * td_scalar(alpha, device = dev))$detach()
      f_try <- tryCatch(
        torch::with_no_grad(as.numeric((-log_joint_fn(u_try))$to(device = "cpu")$item())),
        error = function(e) Inf
      )
      if (is.finite(f_try) && f_try <= last$f) {
        u_cur <- u_try
        accepted <- TRUE
        break
      }
      alpha <- alpha * 0.5
      if (alpha < 1e-8) break
    }
    if (!accepted) break
  }

  if (!conv) {
    last <- eval_fgh(u_cur)
    gmax <- as.numeric(last$g$abs()$max()$to(device = "cpu")$item())
    if (is.finite(gmax) && gmax < tol) conv <- TRUE
  }

  ch_H <- torch::linalg_cholesky_ex(last$H)
  if (as.integer(ch_H$info$to(device = "cpu")$item()) != 0L) {
    stop("lumos: lumos_laplace_solve() negative Hessian at mode is not positive definite", call. = FALSE)
  }
  log_det_H <- 2 * as.numeric(torch::torch_sum(torch::torch_log(torch::torch_diagonal(ch_H$L)))$to(device = "cpu")$item())
  cov_t <- torch::torch_cholesky_solve(eye_d, ch_H$L)
  cov_t <- (cov_t + cov_t$t()) * td_scalar(0.5, device = dev)
  chol_cov_t <- torch::linalg_cholesky(cov_t)
  sd_t <- torch::torch_sqrt(torch::torch_clamp(torch::torch_diagonal(cov_t), min = 1e-30))

  log_joint_hat <- -last$f
  log_marg <- log_joint_hat - 0.5 * log_det_H + 0.5 * d * log(2 * pi)
  post <- lumos_laplace_normal(loc = u_cur, scale = sd_t)

  list(
    mode = as.numeric(u_cur$to(device = "cpu")),
    hessian = as.matrix(last$H$to(device = "cpu")),
    cov = as.matrix(cov_t$to(device = "cpu")),
    chol_cov = as.matrix(chol_cov_t$to(device = "cpu")),
    log_joint = log_joint_hat,
    log_marginal = log_marg,
    posterior = post,
    converged = conv,
    iterations = it_used,
    max_grad = gmax
  )
}

#' Standalone pure-tensor Gaussian Variational Approximation (GVA) solver (no DSL required)
#'
#' Maximizes the ELBO `E_q[log p(y, u)] + H(q)` for `q(u) = N(m, L L^T)` using
#' antithetic reparameterized gradients (`Adam`) and returns a [lumos_laplace_normal()] posterior.
#'
#' @param log_joint_fn Function mapping a 1D float64 `torch_tensor` `u` (length `d`)
#'   to a scalar float64 `torch_tensor` representing `log p(y, u)`.
#' @param d_u Integer latent dimension (`>= 1`).
#' @param cov Variational covariance structure: `"full"` (default) or `"diag"`.
#' @param n_mc Number of antithetic Monte Carlo samples per step. Default `16L`.
#' @param max_iter Maximum Adam iterations. Default `300L`.
#' @param lr Adam learning rate. Default `0.05`.
#' @param seed Random seed for fixed antithetic base draws (CRN / DADVI). Default `1L`.
#' @param device Optional torch device.
#' @return A list with `mean`, `sd`, `cov`, `elbo`, `elbo_trace`, and `posterior` (`lumos_laplace_normal`).
#' @export
lumos_gva_solve <- function(log_joint_fn, d_u, cov = c("full", "diag"),
                            n_mc = 16L, max_iter = 300L, lr = 0.05, seed = 1L, device = NULL) {
  if (!is.function(log_joint_fn)) {
    stop("lumos: lumos_gva_solve() `log_joint_fn` must be a function", call. = FALSE)
  }
  d_u <- as.integer(d_u)
  if (is.na(d_u) || d_u < 1L) {
    stop("lumos: lumos_gva_solve() `d_u` must be a positive integer", call. = FALSE)
  }
  cov <- match.arg(cov)
  use_full <- (cov == "full" && d_u > 1L)

  n_half <- max(1L, as.integer(ceiling(n_mc / 2L)))
  old_seed <- if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
    get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  } else {
    NULL
  }
  on.exit({
    if (is.null(old_seed)) {
      if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) rm(".Random.seed", envir = .GlobalEnv)
    } else {
      assign(".Random.seed", old_seed, envir = .GlobalEnv)
    }
  }, add = TRUE)
  set.seed(seed)

  z_half <- matrix(stats::rnorm(n_half * d_u), nrow = n_half, ncol = d_u)
  Z_mat <- rbind(z_half, -z_half)
  # Whiten antithetic draws so (1/S) Z^T Z == I_{d_u} exactly (zero 2nd-moment MC error)
  if (nrow(Z_mat) > d_u) {
    S_z <- crossprod(Z_mat) / nrow(Z_mat)
    R_z <- tryCatch(chol(S_z), error = function(e) NULL)
    if (!is.null(R_z)) {
      Z_mat <- Z_mat %*% solve(R_z)
    }
  }
  S <- nrow(Z_mat)
  eps_list <- lapply(seq_len(S), \(s) td_as_f64(as.numeric(Z_mat[s, ]), device = device))

  m_t <- torch::torch_zeros(d_u, dtype = torch::torch_float64(), device = device, requires_grad = TRUE)
  log_d_t <- torch::torch_full(d_u, log(0.5), dtype = torch::torch_float64(), device = device, requires_grad = TRUE)
  params <- list(m_t, log_d_t)
  if (use_full) {
    n_low <- as.integer(d_u * (d_u - 1L) / 2L)
    low_t <- torch::torch_zeros(n_low, dtype = torch::torch_float64(), device = device, requires_grad = TRUE)
    pos <- which(lower.tri(diag(d_u)), arr.ind = TRUE)
    low_idx_t <- td_as_long(as.integer((pos[, 1L] - 1L) * d_u + pos[, 2L]), device = device)
    params <- c(params, list(low_t))
  }

  opt <- torch::optim_adam(params, lr = lr)
  ent_const <- td_scalar(0.5 * d_u * (1 + log(2 * pi)), device = device)
  inv_S <- td_scalar(1 / S, device = device)
  elbo_trace <- numeric(as.integer(max_iter))

  build_L <- function() {
    d_cl <- torch::torch_clamp(log_d_t, min = -15, max = 15)
    L_diag <- torch::torch_diag(torch::torch_exp(d_cl))
    if (!use_full) return(list(L = L_diag, log_d = d_cl))
    L_off <- torch::torch_zeros(d_u * d_u, dtype = torch::torch_float64(), device = device)$
      scatter(1L, low_idx_t, low_t)$view(c(d_u, d_u))
    list(L = L_diag + L_off, log_d = d_cl)
  }

  for (it in seq_len(as.integer(max_iter))) {
    opt$zero_grad()
    bl <- build_L()
    e_lj <- td_scalar(0, device = device)
    for (s in seq_len(S)) {
      u_s <- if (use_full) {
        m_t + torch::torch_matmul(bl$L, eps_list[[s]])
      } else {
        m_t + torch::torch_exp(bl$log_d) * eps_list[[s]]
      }
      e_lj <- e_lj + log_joint_fn(u_s) * inv_S
    }
    elbo_t <- e_lj + torch::torch_sum(bl$log_d) + ent_const
    loss <- -elbo_t
    loss$backward()
    opt$step()
    elbo_trace[it] <- as.numeric(elbo_t$detach()$to(device = "cpu")$item())
  }

  torch::with_no_grad({
    bl <- build_L()
    cov_t <- torch::torch_matmul(bl$L, bl$L$t())
    sd_t <- torch::torch_sqrt(torch::torch_clamp(torch::torch_diagonal(cov_t), min = 1e-30))
  })
  post <- lumos_laplace_normal(loc = m_t$detach(), scale = sd_t$detach())

  list(
    mean = as.numeric(m_t$detach()$to(device = "cpu")),
    sd = as.numeric(sd_t$detach()$to(device = "cpu")),
    cov = as.matrix(cov_t$detach()$to(device = "cpu")),
    elbo = utils::tail(elbo_trace, 1L),
    elbo_trace = elbo_trace,
    posterior = post
  )
}
