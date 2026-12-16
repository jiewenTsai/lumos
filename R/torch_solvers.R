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
# documented in the hand-written group page; @noRd keeps roxygen from adding a duplicate Rd
#' @noRd
lumos_laplace_solve <- function(log_joint_fn, u_init, max_iter = 40L, tol = 1e-10, damping = 1e-6, device = NULL) {
  if (!is.function(log_joint_fn)) {
    stop("lumos: lumos_laplace_solve() `log_joint_fn` must be a function", call. = FALSE)
  }
  dev_req <- if (is.null(device)) NULL else lumos_device(device)
  u_cur <- td_as_f64(u_init, device = dev_req)$detach()$reshape(c(-1L))
  dev <- td_device_of(u_cur)
  d <- as.integer(u_cur$numel())
  eye_d <- torch::torch_eye(d, dtype = torch::torch_float64(), device = dev)

  use_vmap <- lumos_ad_available()

  eval_fgh <- function(u_val) {
    u_t <- u_val$detach()$clone()$requires_grad_(TRUE)
    lj <- log_joint_fn(u_t)
    neg_lj <- -lj
    if (use_vmap) {
      g <- .autograd_grad(neg_lj, u_t, create_graph = TRUE)[[1L]]
      H <- lumos_with_vmap(d, function(lv) {
        h <- .autograd_grad(g, u_t, .add_bdim(eye_d, 0L, lv), retain_graph = FALSE, create_graph = FALSE)[[1L]]
        .rm_bdim(h, lv, d, 0L)
      })$detach()
    } else {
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
    }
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
# documented in the hand-written group page; @noRd keeps roxygen from adding a duplicate Rd
#' @noRd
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

  if (!is.null(device)) device <- lumos_device(device)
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

#' Standalone pure-tensor bipartite Schur-Arrow Laplace solver (CCREM, no DSL required)
#'
#' Solves a crossed two-block Laplace approximation `argmax_{u_p, u_q} log_joint_fn(u_p, u_q)`
#' where the large block `u_p` (length `n_p`) has a diagonal Hessian `D_p` and couples
#' with the smaller block `u_q` (length `n_q`) through `B` (`n_p x n_q`). Uses only
#' `O(n_q)` autograd passes per Newton step, never materializes an `(n_p + n_q) x (n_p + n_q)`
#' dense Hessian, and computes exact dual-side marginal SDs via the Schur complement
#' `S = H_qq - B^T D_p^{-1} B`.
#'
#' @param log_joint_fn Function `(u_p, u_q) -> scalar float64 torch_tensor` for `log p(y, u_p, u_q)`.
#' @param u_p_init Numeric vector or 1D `torch_tensor` (length `n_p`, large diagonal block).
#' @param u_q_init Numeric vector or 1D `torch_tensor` (length `n_q`, smaller dense/Schur block).
#' @param max_iter Maximum damped Newton iterations. Default `40L`.
#' @param tol Convergence tolerance on `max(abs(c(g_p, g_q)))`. Default `1e-10`.
#' @param damping Initial Levenberg damping fallback if `D_p` or `S` is non-PD. Default `1e-6`.
#' @return A list with `mode_p`, `mode_q`, `sd_p`, `sd_q`, `cov_q`, `schur`, `log_joint`,
#'   `log_marginal`, `posterior_p`, `posterior_q` (`lumos_laplace_normal`), `converged`,
#'   `iterations`, and `max_grad`.
#' @export
# documented in the hand-written group page; @noRd keeps roxygen from adding a duplicate Rd
#' @noRd
lumos_schur_solve <- function(log_joint_fn, u_p_init, u_q_init,
                              max_iter = 40L, tol = 1e-10, damping = 1e-6, device = NULL) {
  if (!is.function(log_joint_fn)) {
    stop("lumos: lumos_schur_solve() `log_joint_fn` must be a function(u_p, u_q)", call. = FALSE)
  }
  dev_req <- if (is.null(device)) NULL else lumos_device(device)
  up_cur <- td_as_f64(u_p_init, device = dev_req)$detach()$reshape(c(-1L))
  dev <- td_device_of(up_cur)
  uq_cur <- td_as_f64(u_q_init, device = dev)$detach()$reshape(c(-1L))
  n_p <- as.integer(up_cur$numel())
  n_q <- as.integer(uq_cur$numel())
  eye_q <- torch::torch_eye(n_q, dtype = torch::torch_float64(), device = dev)

  use_vmap <- lumos_ad_available()

  eval_blocks <- function(up_val, uq_val) {
    up_t <- up_val$detach()$clone()$requires_grad_(TRUE)
    uq_t <- uq_val$detach()$clone()$requires_grad_(TRUE)
    neg_lj <- -log_joint_fn(up_t, uq_t)
    if (use_vmap) {
      gs <- .autograd_grad(neg_lj, list(up_t, uq_t), create_graph = TRUE)
      gp <- gs[[1L]]
      gq <- gs[[2L]]
      # D_p = diag(H_pp) in a single backward pass
      D_p <- .autograd_grad(gp$sum(), up_t, retain_graph = TRUE, create_graph = FALSE)[[1L]]$detach()
      # B (n_p x n_q) and H_qq (n_q x n_q) in one batched backward pass
      blk <- lumos_with_vmap(n_q, function(lv) {
        hs <- .autograd_grad(gq, list(up_t, uq_t), .add_bdim(eye_q, 0L, lv), retain_graph = FALSE, create_graph = FALSE)
        list(
          B = .rm_bdim(hs[[1L]], lv, n_q, 1L),
          Hqq = .rm_bdim(hs[[2L]], lv, n_q, 0L)
        )
      })
      B <- blk$B$detach()
      Hqq <- blk$Hqq$detach()
    } else {
      gs <- torch::autograd_grad(neg_lj, list(up_t, uq_t), create_graph = TRUE, allow_unused = TRUE)
      gp <- if (is.null(gs[[1L]]) || torch::is_undefined_tensor(gs[[1L]])) torch::torch_zeros_like(up_t) else gs[[1L]]
      gq <- if (is.null(gs[[2L]]) || torch::is_undefined_tensor(gs[[2L]])) torch::torch_zeros_like(uq_t) else gs[[2L]]

      # D_p = diag(H_pp) in a single backward pass
      dp_raw <- torch::autograd_grad(gp$sum(), up_t, retain_graph = TRUE, allow_unused = TRUE)[[1L]]
      D_p <- if (!is.null(dp_raw) && !torch::is_undefined_tensor(dp_raw)) dp_raw$detach() else torch::torch_zeros_like(up_t)

      # B (n_p x n_q) and H_qq (n_q x n_q) in n_q backward passes
      B_cols <- vector("list", n_q)
      Hqq_rows <- vector("list", n_q)
      z_p <- torch::torch_zeros(n_p, dtype = torch::torch_float64(), device = dev)
      z_q <- torch::torch_zeros(n_q, dtype = torch::torch_float64(), device = dev)
      for (j in seq_len(n_q)) {
        hj <- torch::autograd_grad(gq[j], list(up_t, uq_t), retain_graph = (j < n_q), allow_unused = TRUE)
        B_cols[[j]] <- if (!is.null(hj[[1L]]) && !torch::is_undefined_tensor(hj[[1L]])) hj[[1L]]$detach() else z_p
        Hqq_rows[[j]] <- if (!is.null(hj[[2L]]) && !torch::is_undefined_tensor(hj[[2L]])) hj[[2L]]$detach() else z_q
      }
      B <- torch::torch_stack(B_cols, dim = 2L)
      Hqq <- torch::torch_stack(Hqq_rows, dim = 1L)
    }
    Hqq <- (Hqq + Hqq$t()) * td_scalar(0.5, device = dev)

    list(
      f = as.numeric(neg_lj$detach()$to(device = "cpu")$item()),
      gp = gp$detach(),
      gq = gq$detach(),
      D_p = D_p,
      B = B,
      Hqq = Hqq
    )
  }

  schur_factor <- function(bl, lam) {
    Dp_d <- if (lam == 0) bl$D_p else bl$D_p + td_scalar(lam, device = dev)
    if (as.numeric(Dp_d$min()$to(device = "cpu")$item()) <= 1e-12) return(NULL)
    inv_Dp <- td_scalar(1, device = dev) / Dp_d
    # B^T D_p^{-1} B (n_q x n_q)
    invDp_B <- inv_Dp$unsqueeze(2L) * bl$B
    Hqq_d <- if (lam == 0) bl$Hqq else bl$Hqq + eye_q * td_scalar(lam, device = dev)
    S_mat <- Hqq_d - torch::torch_matmul(bl$B$t(), invDp_B)
    S_mat <- (S_mat + S_mat$t()) * td_scalar(0.5, device = dev)
    ch_S <- torch::linalg_cholesky_ex(S_mat)
    if (as.integer(ch_S$info$to(device = "cpu")$item()) != 0L) return(NULL)
    list(Dp_d = Dp_d, inv_Dp = inv_Dp, invDp_B = invDp_B, S = S_mat, L_S = ch_S$L)
  }

  conv <- FALSE
  gmax <- Inf
  it_used <- 0L
  last <- NULL

  for (it in seq_len(as.integer(max_iter))) {
    it_used <- it
    last <- eval_blocks(up_cur, uq_cur)
    gmax <- max(
      as.numeric(last$gp$abs()$max()$to(device = "cpu")$item()),
      as.numeric(last$gq$abs()$max()$to(device = "cpu")$item())
    )
    if (is.finite(gmax) && gmax < tol) {
      conv <- TRUE
      break
    }

    lam <- 0
    step_p <- NULL
    step_q <- NULL
    repeat {
      sf <- schur_factor(last, lam)
      if (!is.null(sf)) {
        rhs_q <- last$gq - torch::torch_matmul(sf$invDp_B$t(), last$gp$unsqueeze(2L))$squeeze(2L)
        sq <- torch::torch_cholesky_solve(rhs_q$unsqueeze(2L), sf$L_S)$squeeze(2L)
        sp <- sf$inv_Dp * (last$gp - torch::torch_matmul(last$B, sq$unsqueeze(2L))$squeeze(2L))
        dir_d <- as.numeric((torch::torch_sum(sp * last$gp) + torch::torch_sum(sq * last$gq))$to(device = "cpu")$item())
        if (is.finite(dir_d) && dir_d > 0) {
          step_p <- sp
          step_q <- sq
          break
        }
      }
      lam <- if (lam == 0) damping else lam * 10
      if (lam > 1e8) break
    }
    if (is.null(step_p)) break

    alpha <- 1
    accepted <- FALSE
    repeat {
      up_try <- (up_cur - step_p * td_scalar(alpha, device = dev))$detach()
      uq_try <- (uq_cur - step_q * td_scalar(alpha, device = dev))$detach()
      f_try <- tryCatch(
        torch::with_no_grad(as.numeric((-log_joint_fn(up_try, uq_try))$to(device = "cpu")$item())),
        error = function(e) Inf
      )
      if (is.finite(f_try) && f_try <= last$f) {
        up_cur <- up_try
        uq_cur <- uq_try
        accepted <- TRUE
        break
      }
      alpha <- alpha * 0.5
      if (alpha < 1e-8) break
    }
    if (!accepted) break
  }

  if (!conv) {
    last <- eval_blocks(up_cur, uq_cur)
    gmax <- max(
      as.numeric(last$gp$abs()$max()$to(device = "cpu")$item()),
      as.numeric(last$gq$abs()$max()$to(device = "cpu")$item())
    )
    if (is.finite(gmax) && gmax < tol) conv <- TRUE
  }

  sf0 <- schur_factor(last, 0)
  if (is.null(sf0)) {
    stop("lumos: lumos_schur_solve() negative Hessian / Schur complement at mode is not positive definite",
      call. = FALSE)
  }

  log_det_Dp <- as.numeric(torch::torch_sum(torch::torch_log(sf0$Dp_d))$to(device = "cpu")$item())
  log_det_S <- 2 * as.numeric(torch::torch_sum(torch::torch_log(torch::torch_diagonal(sf0$L_S)))$to(device = "cpu")$item())
  log_joint_hat <- -last$f
  log_marg <- log_joint_hat - 0.5 * (log_det_Dp + log_det_S) + 0.5 * (n_p + n_q) * log(2 * pi)

  # Exact dual-side marginal covariances / SDs:
  #   Cov(u_q) = S^{-1}
  #   diag(Cov(u_p)) = D_p^{-1} + colSums((L_S^{-1} B^T D_p^{-1})^2)
  cov_q_t <- torch::torch_cholesky_solve(eye_q, sf0$L_S)
  cov_q_t <- (cov_q_t + cov_q_t$t()) * td_scalar(0.5, device = dev)
  sd_q_t <- torch::torch_sqrt(torch::torch_clamp(torch::torch_diagonal(cov_q_t), min = 1e-30))

  W_t <- torch::linalg_solve_triangular(sf0$L_S, sf0$invDp_B$t(), upper = FALSE)
  var_p_t <- sf0$inv_Dp + torch::torch_sum(W_t * W_t, dim = 1L)
  sd_p_t <- torch::torch_sqrt(torch::torch_clamp(var_p_t, min = 1e-30))

  list(
    mode_p = as.numeric(up_cur$to(device = "cpu")),
    mode_q = as.numeric(uq_cur$to(device = "cpu")),
    sd_p = as.numeric(sd_p_t$to(device = "cpu")),
    sd_q = as.numeric(sd_q_t$to(device = "cpu")),
    cov_q = as.matrix(cov_q_t$to(device = "cpu")),
    schur = as.matrix(sf0$S$to(device = "cpu")),
    log_joint = log_joint_hat,
    log_marginal = log_marg,
    posterior_p = lumos_laplace_normal(loc = up_cur, scale = sd_p_t),
    posterior_q = lumos_laplace_normal(loc = uq_cur, scale = sd_q_t),
    converged = conv,
    iterations = it_used,
    max_grad = gmax
  )
}
