# Collapsed Variational Inference (CVI) engine for lumos:
#   - Every unit's continuous latent theta_i is eliminated by adaptive quadrature (SEAD) inside C++ lumos_um.
#   - Shared latent block psi gets a graph-following sparse-precision Gaussian q(psi) = N(mu, (L L^T)^{-1})
#     parameterized in AMD fill-reducing order (P Q P^T = L L^T).
#   - Outer loop uses damped Opper-Archambeau fixed-point precision updates Q = E_q[nabla^2_psi f_um(phi, psi)]
#     (immune to the S/2 < q fixed-RQMC nullspace singularity) paired with inner C++ multi-threaded `fg_both`
#     L-BFGS-B optimization over (phi, mu).
#   - Standard errors use the exact Profiled / Linear-Response Hessian H_prof = -nabla^2_phi max_{mu,Q} L(phi, mu, Q).

# Thin wrappers around C++ CSC sparse triangular solve (L^T delta = Z) and VJP backward (L u = G, g_L).
cvi_tri_fwd <- function(col_ptr, row_idx0, L_val, Z) {
  .Call(C_lumos_cvi_tri_fwd, as.integer(col_ptr), as.integer(row_idx0), as.numeric(L_val), as.matrix(Z))
}

cvi_tri_bwd <- function(col_ptr, row_idx0, L_val, delta, G_psi) {
  .Call(C_lumos_cvi_tri_bwd, as.integer(col_ptr), as.integer(row_idx0), as.numeric(L_val), as.matrix(delta), as.matrix(G_psi))
}

# Deterministic antithetic tiled randomly-shifted Sobol normal matrix Z [q, S] (S even).
# Preserves caller's .Random.seed.
cvi_antithetic_Z <- function(q, S, seed = 1L) {
  q <- as.integer(q)
  S <- as.integer(S)
  if (S < 2L || S %% 2L != 0L) stop("lumos: CVI `S` must be an even integer >= 2", call. = FALSE)
  S2 <- S %/% 2L
  has_seed <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  old_seed <- if (has_seed) get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  on.exit({
    if (has_seed) assign(".Random.seed", old_seed, envir = .GlobalEnv)
    else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) rm(".Random.seed", envir = .GlobalEnv)
  }, add = TRUE)
  set.seed(as.integer(seed))
  u <- matrix(0, S2, q)
  col_at <- 0L
  while (col_at < q) {
    d_blk <- min(64L, q - col_at)
    sb <- lumos_sobol(S2, d_blk)
    if (S2 > 1L) sb <- sb[sample.int(S2), , drop = FALSE]
    shift <- stats::runif(d_blk)
    u[, col_at + seq_len(d_blk)] <- pmin(pmax(sweep(sb, 2L, shift, "+") %% 1, 1e-8), 1 - 1e-8)
    col_at <- col_at + d_blk
  }
  zh <- t(stats::qnorm(u))
  # Standardize every coordinate to exact unit variance (mean is already exact 0 by antithetic pairing)
  # so finite-S RQMC tail truncation never causes systematic variance-component shrinkage in OA-CVI.
  s_row <- sqrt(pmax(rowMeans(zh^2), 1e-12))
  zh <- zh / s_row
  cbind(zh, -zh)
}

# Build or validate sparse symbolic Cholesky pattern (CSC lower-triangular in AMD permuted order).
cvi_resolve_chol_pattern <- function(chol_pattern, nz_pattern, q, max_dense_q = 250L) {
  q <- as.integer(q)
  if (!is.null(chol_pattern) && is.list(chol_pattern) && identical(as.integer(chol_pattern$q), q)) {
    return(chol_pattern)
  }
  make_dense <- function(q) {
    li <- unlist(lapply(seq_len(q), \(j) j:q), use.names = FALSE)
    lj <- rep(seq_len(q), times = seq.int(q, 1L, by = -1L))
    col_ptr <- c(0L, cumsum(seq.int(q, 1L, by = -1L)))
    diag_pos <- col_ptr[seq_len(q)] + 1L
    list(
      q = q, perm = seq_len(q), inv_perm = seq_len(q),
      li = as.integer(li), lj = as.integer(lj),
      col_ptr = as.integer(col_ptr), diag_pos = as.integer(diag_pos),
      nnz = as.integer(length(li)), n_edges = as.integer(q * (q - 1L) / 2L),
      fill_in = 0L, dense = TRUE
    )
  }
  make_diag <- function(q) {
    list(
      q = q, perm = seq_len(q), inv_perm = seq_len(q),
      li = seq_len(q), lj = seq_len(q),
      col_ptr = seq.int(0L, q), diag_pos = seq_len(q),
      nnz = q, n_edges = 0L, fill_in = 0L, dense = FALSE
    )
  }
  if (q == 1L) return(make_dense(1L))
  if (!is.null(nz_pattern) && is.list(nz_pattern) && identical(as.integer(nz_pattern$q %||% -1L), q) &&
      !is.null(nz_pattern$i) && !is.null(nz_pattern$j)) {
    ii <- as.integer(nz_pattern$i)
    jj <- as.integer(nz_pattern$j)
    ok <- !is.na(ii) & !is.na(jj) & ii >= 1L & ii <= q & jj >= 1L & jj <= q & ii != jj
    ii <- ii[ok]
    jj <- jj[ok]
    if (length(ii) == 0L) return(make_diag(q))
    lo <- pmin(ii, jj)
    hi <- pmax(ii, jj)
    pk <- (as.numeric(lo) - 1) * q + hi
    keep <- !duplicated(pk)
    lo <- lo[keep]
    hi <- hi[keep]
    n_edges <- length(lo)
    if (requireNamespace("Matrix", quietly = TRUE)) {
      deg <- tabulate(c(lo, hi), nbins = q)
      A <- Matrix::sparseMatrix(
        i = c(seq_len(q), lo), j = c(seq_len(q), hi),
        x = c(as.numeric(deg) + 2, rep(-1, n_edges)),
        dims = c(q, q), symmetric = TRUE
      )
      ch <- Matrix::Cholesky(A, perm = TRUE, LDL = FALSE)
      perm <- as.integer(ch@perm) + 1L
      inv_perm <- integer(q)
      inv_perm[perm] <- seq_len(q)
      Lt <- methods::as(Matrix::expand1(ch, "L"), "TsparseMatrix")
      li <- as.integer(Lt@i) + 1L
      lj <- as.integer(Lt@j) + 1L
      ord <- order(lj, li)
      li <- li[ord]
      lj <- lj[ord]
      col_ptr <- c(0L, cumsum(tabulate(lj, nbins = q)))
      diag_pos <- which(li == lj)
      nnz <- length(li)
      return(list(
        q = q, perm = perm, inv_perm = inv_perm,
        li = li, lj = lj, col_ptr = as.integer(col_ptr), diag_pos = as.integer(diag_pos),
        nnz = as.integer(nnz), n_edges = as.integer(n_edges),
        fill_in = max(0L, as.integer(nnz - q - n_edges)),
        dense = (nnz >= as.integer(q * (q + 1L) / 2L))
      ))
    }
  }
  if (q <= max_dense_q) make_dense(q) else make_diag(q)
}

# Build 1-based sparse extraction pairs (diagonal + moral-graph upper triangle) for C++ sparse H averaging.
cvi_sparse_pairs <- function(nz_pattern, cp) {
  q <- cp$q
  if (isTRUE(cp$dense) || !requireNamespace("Matrix", quietly = TRUE)) return(NULL)
  if (!is.null(nz_pattern) && is.list(nz_pattern) && identical(as.integer(nz_pattern$q %||% -1L), q) &&
      !is.null(nz_pattern$i) && !is.null(nz_pattern$j)) {
    ii <- as.integer(nz_pattern$i)
    jj <- as.integer(nz_pattern$j)
    ok <- !is.na(ii) & !is.na(jj) & ii >= 1L & ii <= q & jj >= 1L & jj <= q & ii != jj
    lo <- pmin(ii[ok], jj[ok])
    hi <- pmax(ii[ok], jj[ok])
    if (length(lo) > 1L) {
      pk <- (as.numeric(lo) - 1) * q + hi
      keep <- !duplicated(pk)
      lo <- lo[keep]
      hi <- hi[keep]
    }
    return(list(i = c(seq_len(q), lo), j = c(seq_len(q), hi)))
  }
  # No nz_pattern given (e.g. diagonal fallback): extract diagonal only
  if (cp$nnz == q) return(list(i = seq_len(q), j = seq_len(q)))
  NULL
}

# Factor precision H (either sparse vector matching nz_pairs, or dense q x q matrix) into L_val at (cp$li, cp$lj).
cvi_factor_precision <- function(H_in, cp, nz_pairs = NULL) {
  q <- cp$q
  if (!is.null(nz_pairs) && is.null(dim(H_in))) {
    # Fast path for pure diagonal precision
    if (length(nz_pairs$i) == q && cp$nnz == q) {
      return(sqrt(pmax(as.numeric(H_in)[cp$perm], 1e-6)))
    }
    A <- Matrix::sparseMatrix(
      i = nz_pairs$i, j = nz_pairs$j, x = as.numeric(H_in),
      dims = c(q, q), symmetric = TRUE
    )
    Ap <- A[cp$perm, cp$perm, drop = FALSE]
    ch <- NULL
    for (jit in c(0, 1e-6, 1e-4, 1e-2, 1e-1, 1.0)) {
      Ap_try <- if (jit == 0) Ap else Ap + Matrix::Diagonal(q, jit)
      ch <- tryCatch(Matrix::Cholesky(Ap_try, perm = FALSE, LDL = FALSE), error = \(e) NULL)
      if (!is.null(ch)) break
    }
    if (is.null(ch)) {
      d <- pmax(as.numeric(H_in[seq_len(q)])[cp$perm], 1e-4)
      L_val <- numeric(cp$nnz)
      L_val[cp$diag_pos] <- sqrt(d)
      return(L_val)
    }
    Lm <- Matrix::expand1(ch, "L")
    L_val <- as.numeric(Lm[cbind(cp$li, cp$lj)])
    L_val[cp$diag_pos] <- pmax(L_val[cp$diag_pos], 1e-6)
    return(L_val)
  }
  # Dense matrix path
  H_sym <- 0.5 * (H_in + t(H_in))
  Hp <- H_sym[cp$perm, cp$perm, drop = FALSE]
  L_d <- NULL
  for (jit in c(0, 1e-6, 1e-4, 1e-2, 1e-1, 1.0)) {
    Hp_try <- if (jit == 0) Hp else Hp + diag(jit, q)
    L_d <- tryCatch(t(chol(Hp_try)), error = \(e) NULL)
    if (!is.null(L_d)) break
  }
  if (is.null(L_d)) {
    L_d <- diag(sqrt(pmax(diag(Hp), 1e-4)), q)
  }
  L_val <- as.numeric(L_d[cbind(cp$li, cp$lj)])
  L_val[cp$diag_pos] <- pmax(L_val[cp$diag_pos], 1e-6)
  L_val
}

# Core Opper-Archambeau CVI solver on a C++ lumos_um_engine with psi layer.
um_cvi_solve <- function(eng, par, th, psi, chol_pattern = NULL, nz_pattern = NULL,
                         S = 16L, max_rounds = 15L, inner_maxit = 25L, damp = 0.85,
                         tol_p = 5e-4, tol_L = 5e-3, warm_start = c("auto", "laplace", "cold"),
                         se = TRUE, se_eps = 1e-4, se_side = c("forward", "central"),
                         lower = -Inf, upper = Inf, free = NULL, threads = 1L, seed = 1L,
                         on_eval = NULL) {
  warm_start <- match.arg(warm_start)
  se_side <- match.arg(se_side)
  if (is.null(eng$um_fn)) stop("lumos: CVI currently requires the C++ unit-marginal backend (d >= 1)", call. = FALSE)
  p0_full <- as.numeric(lumos_pack(par[th]))
  psi0_full <- as.numeric(lumos_pack(par[psi]))
  P <- length(p0_full)
  q <- length(psi0_full)
  if (q < 1L) stop("lumos: CVI requires at least one psi variable", call. = FALSE)
  if (is.null(free)) free <- rep(TRUE, P)
  i_free <- which(free)
  P_free <- length(i_free)
  lo <- if (is.null(lower) || length(lower) == 0L) rep(-Inf, P) else rep_len(as.numeric(lower), P)
  hi <- if (is.null(upper) || length(upper) == 0L) rep(Inf, P) else rep_len(as.numeric(upper), P)
  lo_free <- lo[i_free]
  hi_free <- hi[i_free]

  cp <- cvi_resolve_chol_pattern(chol_pattern, nz_pattern, q)
  nz_pairs <- cvi_sparse_pairs(nz_pattern, cp)
  si0 <- if (!is.null(nz_pairs)) as.integer(nz_pairs$i - 1L)
  sj0 <- if (!is.null(nz_pairs)) as.integer(nz_pairs$j - 1L)
  perm0 <- as.integer(cp$perm - 1L)
  inv_perm0 <- as.integer(cp$inv_perm - 1L)
  row_idx0 <- as.integer(cp$li - 1L)
  col_ptr <- as.integer(cp$col_ptr)
  diag_pos <- as.integer(cp$diag_pos)
  rflag <- as.integer(attr(eng$um_fn, "um_rows_flag", exact = TRUE) %||% 16L)

  S <- as.integer(S)
  threads <- as.integer(max(1L, threads %||% 1L))
  Z <- cvi_antithetic_Z(q, S, seed = seed)
  const_ent <- 0.5 * q * log(2 * pi * exp(1))

  # Clone S lightweight C++ worker handles sharing the single recorded tape and data
  workers <- lapply(seq_len(S), \(.) lumos_unit_marginal_clone(eng$um_fn, threads = 1L))
  handles <- lapply(workers, \(fn) attr(fn, "um_live", exact = TRUE)())

  call_batch <- function(p_vec, mu_p, L_v, want_H = 0L) {
    .Call(C_lumos_cvi_batch, handles, as.numeric(p_vec), as.numeric(mu_p),
      col_ptr, row_idx0, as.numeric(L_v), perm0, inv_perm0, Z,
      as.integer(want_H), rflag, si0, sj0, threads)
  }

  # Stage 1: Warm start (Laplace for q <= 1000 in "auto" mode; cold-start for very large q > 1000)
  use_lap <- identical(warm_start, "laplace") || (identical(warm_start, "auto") && q <= 1000L)
  p_cur <- p0_full
  mu_cur <- psi0_full[cp$perm]
  H_cur <- NULL
  lap_time <- 0
  if (use_lap) {
    t_l0 <- proc.time()[3]
    f_lap <- tryCatch(
      um_optim_cpp(eng, par, maxit = 200L, lower = lo, upper = hi, free = free, optimizer = "lbfgsb"),
      error = \(e) NULL
    )
    lap_time <- proc.time()[3] - t_l0
    if (!is.null(f_lap) && is.finite(f_lap$value)) {
      p_cur <- as.numeric(lumos_pack(f_lap$par[th]))
      mu_cur <- as.numeric(lumos_pack(f_lap$par[psi]))[cp$perm]
      r_h <- tryCatch(eng$eval(f_lap$par, grad = FALSE), error = \(e) NULL)
      if (!is.null(r_h) && !is.null(r_h$H)) {
        H_d <- as.matrix(r_h$H$cpu())
        H_d <- 0.5 * (H_d + t(H_d))
        H_cur <- if (!is.null(nz_pairs)) as.numeric(H_d[cbind(nz_pairs$i, nz_pairs$j)]) else H_d
      }
    }
  }
  if (is.null(H_cur)) {
    # Fast cold-start initial precision: single C++ fgh at (p_cur, mu_cur)
    r_h0 <- eng$um_fn("fgh", lumos_tensor(p_cur), lumos_tensor(mu_cur[cp$inv_perm]))
    H_d <- as.matrix(r_h0[[3L]]$cpu())
    H_d <- 0.5 * (H_d + t(H_d))
    H_cur <- if (!is.null(nz_pairs)) as.numeric(H_d[cbind(nz_pairs$i, nz_pairs$j)]) else H_d
  }
  L_cur <- cvi_factor_precision(H_cur, cp, nz_pairs)

  # Stage 2: Damped Opper-Archambeau fixed-point outer loop (with safe Aitken acceleration on contracting p)
  n_fg <- 0L
  n_fgh <- 0L
  elbo_hist <- numeric(0)
  converged <- FALSE
  dp_prev <- NULL
  lo_in <- c(lo_free, rep(-Inf, q))
  hi_in <- c(hi_free, rep(Inf, q))

  expand_p <- function(pf) {
    pv <- p_cur
    if (P_free > 0L) pv[i_free] <- pf
    pv
  }

  for (round in seq_len(max_rounds)) {
    logdet_L <- sum(log(pmax(L_cur[diag_pos], 1e-12)))
    cache <- new.env(parent = emptyenv())
    ev_in <- function(x) {
      if (!is.null(cache$x) && identical(x, cache$x)) return(cache$res)
      pf <- if (P_free > 0L) x[seq_len(P_free)] else numeric(0)
      mp <- x[P_free + seq_len(q)]
      pv <- expand_p(pf)
      r <- call_batch(pv, mp, L_cur, want_H = 0L)
      n_fg <<- n_fg + 1L
      if (length(r) < 3L || !is.finite(r[[1L]])) {
        res <- list(f = 1e30, g = rep(0, P_free + q))
      } else {
        f_val <- r[[1L]] + logdet_L - const_ent
        gp_f <- if (P_free > 0L) r[[2L]][i_free] else numeric(0)
        res <- list(f = f_val, g = c(gp_f, r[[3L]]))
        if (is.function(on_eval)) on_eval(f_val, n_fg)
      }
      cache$x <- x
      cache$res <- res
      res
    }
    x_init <- c(if (P_free > 0L) p_cur[i_free] else numeric(0), mu_cur)
    it_cap <- if (round == 1L && !use_lap) max(as.integer(inner_maxit), 50L) else as.integer(inner_maxit)
    opt_in <- stats::optim(
      x_init,
      fn = \(x) ev_in(x)$f,
      gr = \(x) ev_in(x)$g,
      method = "L-BFGS-B",
      lower = lo_in, upper = hi_in,
      control = list(maxit = it_cap, factr = 1e8, lmm = 10L)
    )
    p_new <- expand_p(if (P_free > 0L) opt_in$par[seq_len(P_free)] else numeric(0))
    mu_new <- opt_in$par[P_free + seq_len(q)]
    dp_vec <- if (P_free > 0L) p_new[i_free] - p_cur[i_free] else numeric(0)
    dp <- if (P_free > 0L) max(abs(dp_vec)) else 0
    dmu <- max(abs(mu_new - mu_cur))
    # Safe Aitken extrapolation on p when consecutive rounds contract along the same direction (e.g., cold-start variance components)
    if (P_free > 0L && !is.null(dp_prev) && dp >= tol_p) {
      n1 <- sqrt(sum(dp_prev^2))
      n2 <- sqrt(sum(dp_vec^2))
      if (n1 > 1e-12 && n2 > 1e-12 && n2 < 0.99 * n1) {
        cos_a <- sum(dp_vec * dp_prev) / (n1 * n2)
        if (cos_a > 0.9) {
          denom <- sqrt(sum((dp_vec - dp_prev)^2))
          step_ext <- min(3.0, n2 / max(denom, 1e-12))
          p_try <- pmin(pmax(p_new[i_free] + step_ext * dp_vec, lo_free), hi_free)
          p_new[i_free] <- p_try
          dp_prev <- NULL
        } else {
          dp_prev <- dp_vec
        }
      } else {
        dp_prev <- dp_vec
      }
    } else if (P_free > 0L) {
      dp_prev <- dp_vec
    }
    p_cur <- p_new
    mu_cur <- mu_new
    elbo_hist <- c(elbo_hist, -opt_in$value)

    # Outer Opper-Archambeau precision update: Q = E_q[H(phi, psi)]
    rh <- call_batch(p_cur, mu_cur, L_cur, want_H = 1L)
    n_fgh <- n_fgh + 1L
    if (length(rh) >= 2L) {
      alpha <- if (round == 1L && !use_lap) 1.0 else as.numeric(damp)
      H_cur <- alpha * rh[[2L]] + (1.0 - alpha) * H_cur
      L_new <- cvi_factor_precision(H_cur, cp, nz_pairs)
      dL <- max(abs(log(pmax(L_new[diag_pos], 1e-12)) - log(pmax(L_cur[diag_pos], 1e-12))))
      L_cur <- L_new
    } else {
      dL <- 0
    }
    d_elbo <- if (length(elbo_hist) >= 2L) abs(elbo_hist[length(elbo_hist)] - elbo_hist[length(elbo_hist) - 1L]) else Inf
    if (round >= 2L && dp < tol_p && dL < tol_L && (dmu < 2e-2 || d_elbo < 1e-3)) {
      converged <- TRUE
      break
    }
  }

  # Final tight polish at converged L_cur so outer & mu gradients are accurate for Profiled SE
  logdet_L <- sum(log(pmax(L_cur[diag_pos], 1e-12)))
  cache_f <- new.env(parent = emptyenv())
  ev_polish <- function(x) {
    if (!is.null(cache_f$x) && identical(x, cache_f$x)) return(cache_f$res)
    pf <- if (P_free > 0L) x[seq_len(P_free)] else numeric(0)
    mp <- x[P_free + seq_len(q)]
    r <- call_batch(expand_p(pf), mp, L_cur, want_H = 0L)
    n_fg <<- n_fg + 1L
    if (length(r) < 3L || !is.finite(r[[1L]])) {
      res <- list(f = 1e30, g = rep(0, P_free + q))
    } else {
      res <- list(f = r[[1L]] + logdet_L - const_ent,
                  g = c(if (P_free > 0L) r[[2L]][i_free] else numeric(0), r[[3L]]))
    }
    cache_f$x <- x
    cache_f$res <- res
    res
  }
  opt_pol <- stats::optim(
    c(if (P_free > 0L) p_cur[i_free] else numeric(0), mu_cur),
    fn = \(x) ev_polish(x)$f, gr = \(x) ev_polish(x)$g,
    method = "L-BFGS-B", lower = lo_in, upper = hi_in,
    control = list(maxit = 40L, factr = 1e5, lmm = 10L)
  )
  p_cur <- expand_p(if (P_free > 0L) opt_pol$par[seq_len(P_free)] else numeric(0))
  mu_cur <- opt_pol$par[P_free + seq_len(q)]
  f_final <- opt_pol$value

  # Helper: solve (mu, L) at perturbed outer parameter p_try (warm-started) and return profiled outer gradient
  profile_grad <- function(p_try) {
    solve_mu <- function(mu_start, L_use, maxit_mu = 20L) {
      c_mu <- new.env(parent = emptyenv())
      ev_mu <- function(mp) {
        if (!is.null(c_mu$x) && identical(mp, c_mu$x)) return(c_mu$res)
        r <- call_batch(p_try, mp, L_use, want_H = 0L)
        if (length(r) < 3L || !is.finite(r[[1L]])) {
          res <- list(f = 1e30, g = rep(0, q), gp = rep(NA_real_, P))
        } else {
          res <- list(f = r[[1L]], g = r[[3L]], gp = r[[2L]])
        }
        c_mu$x <- mp
        c_mu$res <- res
        res
      }
      om <- stats::optim(mu_start, fn = \(m) ev_mu(m)$f, gr = \(m) ev_mu(m)$g,
                         method = "L-BFGS-B", control = list(maxit = maxit_mu, factr = 1e6, lmm = 8L))
      list(mu = om$par, gp = ev_mu(om$par)$gp)
    }
    # Step 1: equilibrate mu at (p_try, L_cur)
    s_cur <- solve_mu(mu_cur, L_cur, maxit_mu = 8L)
    L_use <- L_cur
    # Step 2: up to 2 OA precision updates to capture full Linear-Response coupling dQ/dphi (early-exit if already tight)
    for (k_lr in seq_len(2L)) {
      rh_k <- call_batch(p_try, s_cur$mu, L_use, want_H = 1L)
      if (length(rh_k) < 2L) break
      L_next <- cvi_factor_precision(rh_k[[2L]], cp, nz_pairs)
      dL_k <- max(abs(log(pmax(L_next[diag_pos], 1e-12)) - log(pmax(L_use[diag_pos], 1e-12))))
      L_use <- L_next
      s_cur <- solve_mu(s_cur$mu, L_use, maxit_mu = 8L)
      if (dL_k < 1e-4) break
    }
    s_cur$gp[i_free]
  }

  H_prof <- NULL
  vcov_out <- NULL
  if (isTRUE(se) && P_free > 0L) {
    # Base profiled gradient (equilibrated identically to perturbed points to cancel any residual OA gap!)
    g0 <- profile_grad(p_cur)
    H_prof <- matrix(0, P_free, P_free)
    for (j in seq_len(P_free)) {
      idx <- i_free[j]
      h <- se_eps * max(1, abs(p_cur[idx]))
      if (identical(se_side, "central") && (p_cur[idx] - h >= lo[idx]) && (p_cur[idx] + h <= hi[idx])) {
        pp <- p_cur; pp[idx] <- pp[idx] + h
        pm <- p_cur; pm[idx] <- pm[idx] - h
        H_prof[, j] <- (profile_grad(pp) - profile_grad(pm)) / (2 * h)
      } else {
        dir <- if (p_cur[idx] + h <= hi[idx]) 1 else -1
        pp <- p_cur; pp[idx] <- pp[idx] + dir * h
        H_prof[, j] <- (profile_grad(pp) - g0) / (dir * h)
      }
    }
    H_prof <- 0.5 * (H_prof + t(H_prof))
    ev <- if (all(is.finite(H_prof))) eigen(H_prof, symmetric = TRUE, only.values = TRUE)$values else NA_real_
    if (!anyNA(ev) && min(ev) > 1e-10 * max(abs(ev))) {
      vcov_free <- solve(H_prof)
      vcov_out <- um_embed_vcov(vcov_free, i_free, P)
    } else {
      warning("lumos: CVI profiled information matrix is not positive definite; no standard errors", call. = FALSE)
    }
  }

  # Unpack final parameters back to torch tensor list
  par_out <- par
  par_out[th] <- lumos_unpack(p_cur, eng$like_p)
  par_out[psi] <- lumos_unpack(mu_cur[cp$inv_perm], eng$like_s)

  list(
    par = par_out,
    value = as.numeric(f_final),
    convergence = if (converged) 0L else 1L,
    counts = c(fg_both = n_fg, fgh = n_fgh, rounds = length(elbo_hist)),
    H = H_prof,
    vcov = vcov_out,
    cvi = list(
      S = S,
      seed = as.integer(seed),
      rounds = length(elbo_hist),
      converged = converged,
      elbo = -as.numeric(f_final),
      elbo_hist = elbo_hist,
      warm_start = if (use_lap) "laplace" else "cold",
      laplace_time = lap_time,
      mu_perm = mu_cur,
      L_val = L_cur,
      H_psi = H_cur,
      pattern = cp,
      nz_pairs = nz_pairs,
      se_kind = if (!is.null(vcov_out)) "CVI profiled linear response"
    )
  )
}

# Convenience top-level entry point: fits a model with Collapsed Variational Inference (CVI).
lumos_cvi <- function(spec, data = NULL, S = 16L, max_rounds = 20L, inner_maxit = 30L, damp = 0.85,
                      warm_start = c("auto", "laplace", "cold"), se = TRUE, se_eps = 1e-4,
                      se_side = c("forward", "central"), chunk = 1000L, threads = NULL,
                      fixed = NULL, callbacks = list(), seed = NULL) {
  if (!inherits(spec, "um_spec")) {
    spec <- lumos_setup(spec, psi_method = "cvi")
  } else {
    spec$psi_method <- "cvi"
  }
  spec$cvi <- utils::modifyList(
    spec$cvi %||% list(),
    list(S = as.integer(S), max_rounds = as.integer(max_rounds), inner_maxit = as.integer(inner_maxit),
         damp = as.numeric(damp), warm_start = match.arg(warm_start),
         se_eps = as.numeric(se_eps), se_side = match.arg(se_side))
  )
  if (!is.null(seed)) spec$seed <- as.integer(seed)
  lumos_fit(spec, data = data, chunk = chunk, callbacks = callbacks, se = se, threads = threads, fixed = fixed)
}

# Callback symmetric to lumos_callback_quad_check():
# - On a CVI fit: doubles S -> S_mult * S with fresh antithetic Sobol draws, re-solves mu, estimates 1-step
#   Newton displacement in SE units (monitors RQMC Monte Carlo error on the shared layer).
# - On a Laplace fit (d >= 1 with psi): evaluates CVI gradient at (phi_Lap, psi_Lap, L_Lap) with S draws,
#   re-solves mu, estimates 1-step Newton displacement from Laplace toward CVI in SE units (`psi_check2`).
lumos_callback_psi_check <- function(S_mult = 2L, S = 16L, warn_se = 0.5, warn_f = 0.05, warn = TRUE) {
  lumos_callback("psi_check", on_fit_end = function(ctx) {
    sp <- ctx$spec
    if (sp$d == 0L || length(sp$psi) == 0L || is.null(ctx$engine$um_fn)) return(invisible())
    eng <- ctx$engine
    th <- eng$th
    psi <- sp$psi
    V <- ctx$vcov_th
    p_hat <- as.numeric(lumos_pack(ctx$fit$par[th]))
    psi_hat <- as.numeric(lumos_pack(ctx$fit$par[psi]))
    P <- length(p_hat)
    q <- length(psi_hat)
    threads <- as.integer(max(1L, attr(eng$um_fn, "um_threads", exact = TRUE) %||% 1L))
    rflag <- as.integer(attr(eng$um_fn, "um_rows_flag", exact = TRUE) %||% 16L)

    is_cvi <- identical(sp$psi_method, "cvi") && !is.null(ctx$records$cvi)
    if (is_cvi) {
      cr <- ctx$records$cvi
      cp <- cr$pattern
      S_base <- as.integer(cr$S)
      S_new <- as.integer(max(S_base + 2L, round(S_base * S_mult)))
      if (S_new %% 2L != 0L) S_new <- S_new + 1L
      mu_p <- cr$mu_perm
      L_v <- cr$L_val
      seed_new <- as.integer((cr$seed %||% sp$seed %||% 1L) + 997L)
    } else {
      cp <- cvi_resolve_chol_pattern(sp$chol_pattern, sp$nz_pattern, q)
      nz_pairs <- cvi_sparse_pairs(sp$nz_pattern, cp)
      S_base <- 0L
      S_new <- as.integer(S)
      if (S_new %% 2L != 0L) S_new <- S_new + 1L
      mu_p <- psi_hat[cp$perm]
      r_h <- eng$eval(ctx$fit$par, grad = FALSE)
      H_d <- as.matrix(r_h$H$cpu())
      H_d <- 0.5 * (H_d + t(H_d))
      H_in <- if (!is.null(nz_pairs)) as.numeric(H_d[cbind(nz_pairs$i, nz_pairs$j)]) else H_d
      L_v <- cvi_factor_precision(H_in, cp, nz_pairs)
      seed_new <- as.integer((sp$seed %||% 1L) + 997L)
    }

    perm0 <- as.integer(cp$perm - 1L)
    inv_perm0 <- as.integer(cp$inv_perm - 1L)
    row_idx0 <- as.integer(cp$li - 1L)
    col_ptr <- as.integer(cp$col_ptr)
    diag_pos <- as.integer(cp$diag_pos)
    logdet_L <- sum(log(pmax(L_v[diag_pos], 1e-12)))
    const_ent <- 0.5 * q * log(2 * pi * exp(1))

    Z_new <- cvi_antithetic_Z(q, S_new, seed = seed_new)
    workers <- lapply(seq_len(S_new), \(.) lumos_unit_marginal_clone(eng$um_fn, threads = 1L))
    handles <- lapply(workers, \(fn) attr(fn, "um_live", exact = TRUE)())
    ev_mu <- function(mp) {
      .Call(C_lumos_cvi_batch, handles, p_hat, mp, col_ptr, row_idx0, L_v,
            perm0, inv_perm0, Z_new, 0L, rflag, NULL, NULL, threads)
    }
    # Re-center mu under the new draw set (10 L-BFGS-B steps from mu_p)
    c_m <- new.env(parent = emptyenv())
    ev_wrap <- function(mp) {
      if (!is.null(c_m$x) && identical(mp, c_m$x)) return(c_m$res)
      r <- ev_mu(mp)
      res <- if (length(r) < 3L || !is.finite(r[[1L]])) list(f = 1e30, g = rep(0, q), gp = rep(NA_real_, P))
             else list(f = r[[1L]] + logdet_L - const_ent, g = r[[3L]], gp = r[[2L]])
      c_m$x <- mp; c_m$res <- res; res
    }
    om <- stats::optim(mu_p, fn = \(m) ev_wrap(m)$f, gr = \(m) ev_wrap(m)$g,
                       method = "L-BFGS-B", control = list(maxit = 15L, factr = 1e6))
    r2 <- ev_wrap(om$par)
    f_new <- r2$f
    dval <- f_new - ctx$fit$value

    # Reference gradient at current fit (so optimizer residual cancels)
    g1 <- if (is_cvi) {
      Z_old <- cvi_antithetic_Z(q, S_base, seed = cr$seed %||% sp$seed %||% 1L)
      w_old <- workers[seq_len(S_base)]
      h_old <- handles[seq_len(S_base)]
      r1 <- .Call(C_lumos_cvi_batch, h_old, p_hat, mu_p, col_ptr, row_idx0, L_v,
                  perm0, inv_perm0, Z_old, 0L, rflag, NULL, NULL, threads)
      if (length(r1) >= 3L) r1[[2L]] else rep(0, P)
    } else {
      tryCatch(eng$eval(ctx$fit$par, grad = TRUE)$g, error = \(e) rep(0, P))
    }
    dg <- r2$gp - g1
    if (!is.null(ctx$records$fixed_mask)) dg[ctx$records$fixed_mask] <- 0

    rec <- list(
      mode = if (is_cvi) "cvi_double_S" else "laplace_to_cvi",
      S = c(S_base, S_new),
      value = c(ctx$fit$value, f_new),
      value_change = dval,
      shift = NULL,
      shift_se = NA_real_,
      shift_maha = NA_real_
    )
    if (!is.null(V) && all(is.finite(dg))) {
      shift <- -as.numeric(V %*% dg)
      dv <- diag(V)
      rec$shift <- shift
      rec$shift_se <- if (any(dv > 0)) max(abs(shift[dv > 0]) / sqrt(dv[dv > 0])) else 0
      rec$shift_maha <- sqrt(max(sum(dg * as.numeric(V %*% dg)), 0))
    }
    msg <- if (!is.null(V) && is.finite(rec$shift_se) && rec$shift_se > warn_se) {
      if (is_cvi) sprintf("with S = %d draws the outer estimates would move by %.2f SE (objective %+.4f): consider larger S", S_new, rec$shift_se, dval)
      else sprintf("CVI (%d draws) shifts Laplace estimates by %.2f SE (objective %+.4f): consider psi_method = \"cvi\"", S_new, rec$shift_se, dval)
    } else if (is.null(V) && is.finite(dval) && abs(dval) > warn_f) {
      sprintf("with S = %d draws the objective changes by %+.4f (no standard errors to scale it)", S_new, dval)
    }
    rec$warned <- !is.null(msg)
    ctx$records$psi_check <- rec
    if (!is.null(msg) && warn) warning("lumos: psi check: ", msg, call. = FALSE)
  })
}
