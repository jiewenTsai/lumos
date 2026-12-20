# Pure R torch float64 tensor bijectors with exact log-abs-det Jacobians
# All operations are out-of-place and propagate tensor device via td_device_of().

#' Positive bijector: unconstrained R -> (0, Inf)
#' @param th Float64 torch tensor.
#' @return List with `x` (constrained tensor) and `jac` (scalar log-abs-det Jacobian).
#' @export
# documented in the hand-written group page; @noRd keeps roxygen from adding a duplicate Rd
#' @noRd
lumos_bijector_pos <- function(th) {
  th <- td_as_f64(th)
  list(
    x = torch::torch_exp(th),
    jac = torch::torch_sum(th)
  )
}

#' Unit-interval bijector: unconstrained R -> (0, 1)
#' @param th Float64 torch tensor.
#' @return List with `x` and `jac`.
#' @export
# documented in the hand-written group page; @noRd keeps roxygen from adding a duplicate Rd
#' @noRd
lumos_bijector_unit <- function(th) {
  th <- td_as_f64(th)
  list(
    x = torch::torch_sigmoid(th),
    jac = torch::torch_sum(torch::nnf_softplus(th$neg())$neg() - torch::nnf_softplus(th))
  )
}

#' Bounded-interval bijector: unconstrained R -> (lower, upper)
#' @param th Float64 torch tensor.
#' @param lower,upper Finite numeric bounds (`upper > lower`).
#' @return List with `x` and `jac`.
#' @export
# documented in the hand-written group page; @noRd keeps roxygen from adding a duplicate Rd
#' @noRd
lumos_bijector_bounds <- function(th, lower, upper) {
  th <- td_as_f64(th)
  if (!is.numeric(lower) || !is.numeric(upper) || any(!is.finite(lower)) || any(!is.finite(upper)) || any(upper <= lower)) {
    stop("lumos: lumos_bijector_bounds() requires finite `lower < upper`", call. = FALSE)
  }
  dev <- td_device_of(th)
  lo_t <- td_as_f64(lower, device = dev)
  span_t <- td_as_f64(upper - lower, device = dev)
  # per element log(span) + log sigmoid(th) + log sigmoid(-th), summed once: no element count read in R, so a
  # lumos_tape() recording replays at any shape of th
  el <- torch::nnf_softplus(th$neg())$neg() - torch::nnf_softplus(th) + torch::torch_log(span_t)
  list(
    x = lo_t + span_t * torch::torch_sigmoid(th),
    jac = torch::torch_sum(el)
  )
}

#' Ordered-vector bijector: unconstrained R^K -> strictly increasing c_1 < c_2 < ... < c_K
#' @param th 1D float64 torch tensor of length K >= 1.
#' @return List with `x` (length K) and `jac`.
#' @export
# documented in the hand-written group page; @noRd keeps roxygen from adding a duplicate Rd
#' @noRd
lumos_bijector_ordered <- function(th) {
  th <- td_as_f64(th)
  k <- as.integer(th$numel())
  if (k <= 1L) {
    return(list(x = th, jac = td_scalar(0, device = td_device_of(th))))
  }
  v <- th$reshape(c(-1L))
  d_raw <- v[2L:k]
  inc <- torch::torch_exp(d_raw)
  x <- torch::torch_cumsum(torch::torch_cat(list(v[1L]$unsqueeze(1L), inc), dim = 1L), dim = 1L)
  list(
    x = x,
    jac = torch::torch_sum(d_raw)
  )
}

#' Additive log-ratio simplex bijector: unconstrained R^(K-1) -> simplex S^K
#' @param th 1D float64 torch tensor of length K - 1.
#' @return List with `x` (length K summing to 1) and `jac`.
#' @export
# documented in the hand-written group page; @noRd keeps roxygen from adding a duplicate Rd
#' @noRd
lumos_bijector_simplex <- function(th) {
  th <- td_as_f64(th)
  dev <- td_device_of(th)
  z <- torch::torch_cat(list(th, td_as_f64(0, device = dev)$reshape(c(1L))), dim = 1L)
  log_s <- z - torch::torch_logsumexp(z, dim = 1L)
  list(
    x = torch::torch_exp(log_s),
    jac = torch::torch_sum(log_s)
  )
}

#' Log-Cholesky positive-definite matrix bijector: unconstrained R^(p*(p+1)/2) -> vec(M)
#' @param th 1D float64 torch tensor of length p*(p+1)/2.
#' @param p Matrix dimension (>= 1).
#' @param lt_idx Optional 1-based column-major lower-triangular indices in 1:(p*p).
#' @param dg_idx Optional 1-based diagonal positions within `th`.
#' @return List with `x` (length p*p column-major flattened symmetric PD matrix) and `jac`.
#' @export
# documented in the hand-written group page; @noRd keeps roxygen from adding a duplicate Rd
#' @noRd
lumos_bijector_pd <- function(th, p, lt_idx = NULL, dg_idx = NULL) {
  th <- td_as_f64(th)
  dev <- td_device_of(th)
  p <- as.integer(p)
  if (is.null(lt_idx)) {
    lt_idx <- which(lower.tri(diag(p), diag = TRUE))
  }
  if (is.null(dg_idx)) {
    dg_pos <- which(diag(p) == 1)
    dg_idx <- match(dg_pos, lt_idx)
  }
  n_th <- length(lt_idx)
  dg_idx_t <- td_as_long(dg_idx, device = dev)
  log_diag <- th$index_select(1L, dg_idx_t)
  jac <- td_scalar(p * log(2), device = dev) +
    torch::torch_sum(td_as_f64(p - seq_len(p) + 2, device = dev) * log_diag)

  is_dg <- logical(n_th)
  is_dg[dg_idx] <- TRUE
  non_dg <- which(!is_dg)
  if (length(non_dg) > 0L) {
    vals <- torch::torch_cat(list(
      th$index_select(1L, td_as_long(non_dg, device = dev)),
      torch::torch_exp(log_diag)
    ), dim = 1L)$index_select(1L, td_as_long(order(c(non_dg, dg_idx)), device = dev))
  } else {
    vals <- torch::torch_exp(log_diag)
  }

  flat <- torch::torch_zeros(p * p, dtype = torch::torch_float64(), device = dev)$
    scatter(1L, td_as_long(lt_idx, device = dev), vals)
  low <- flat$view(c(p, p))$t()
  m_mat <- torch::torch_matmul(low, low$t())
  list(
    x = m_mat$t()$contiguous()$view(c(p * p)),
    jac = jac
  )
}

# Backward-compatible aliases (older t_* names, still used by callers)
t_simplex_constrain <- lumos_bijector_simplex
t_logit_constrain <- lumos_bijector_unit
t_pd_cholesky_constrain <- lumos_bijector_pd
