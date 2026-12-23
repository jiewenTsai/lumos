# Pure-tensor quadrature & cubature rules under standard Gaussian measure N(0, I_d)

#' 1D probabilist's Gauss-Hermite quadrature rule via Golub-Welsch
#'
#' Nodes `z` and normalized weights `w` satisfy `sum(w * f(z)) ~= E[f(Z)]` for `Z ~ N(0, 1)`.
#'
#' @param points Positive integer number of quadrature nodes.
#' @param as_tensor Logical; if `TRUE`, return float64 `torch_tensor`s.
#' @param device Optional torch device when `as_tensor = TRUE`.
#' @return List with `nodes`, `weights`, and `log_weights`.
#' @export
# documented in the hand-written group page; @noRd keeps roxygen from adding a duplicate Rd
#' @noRd
lumos_ghq_1d <- function(points = 11L, as_tensor = FALSE, device = NULL) {
  n <- as.integer(points)
  if (is.na(n) || n < 1L) {
    stop("lumos: lumos_ghq_1d() `points` must be a positive integer", call. = FALSE)
  }
  if (n == 1L) {
    nodes <- 0
    weights <- 1
  } else {
    sub <- sqrt(seq_len(n - 1L))
    J <- matrix(0, n, n)
    J[cbind(seq_len(n - 1L), seq_len(n - 1L) + 1L)] <- sub
    J[cbind(seq_len(n - 1L) + 1L, seq_len(n - 1L))] <- sub
    eg <- eigen(J, symmetric = TRUE)
    ord <- order(eg$values)
    nodes <- as.numeric(eg$values[ord])
    weights <- as.numeric(eg$vectors[1L, ord]^2)
    weights <- weights / sum(weights)
  }
  log_w <- log(weights)
  if (isTRUE(as_tensor)) {
    return(list(
      nodes = td_as_f64(nodes, device = device),
      weights = td_as_f64(weights, device = device),
      log_weights = td_as_f64(log_w, device = device)
    ))
  }
  list(nodes = nodes, weights = weights, log_weights = log_w)
}

#' Multi-dimensional Gaussian quadrature / cubature rule
#'
#' @param d Integer dimension (`>= 1`).
#' @param points Number of 1D nodes per axis for `"tensor"` rule. Default `7L`.
#' @param rule `"tensor"` (tensor-product Gauss-Hermite; `"auto"` is kept as an alias). The Stroud-7 rule was
#'   archived to `jaba.torch-legacy` in lumos 0.6.4.
#' @param as_tensor Logical; if `TRUE`, return float64 `torch_tensor`s.
#' @param device Optional torch device when `as_tensor = TRUE`.
#' @return List with `nodes` (`n_nodes x d`), `weights`, `log_weights`, and `rule`.
#' @export
# documented in the hand-written group page; @noRd keeps roxygen from adding a duplicate Rd
#' @noRd
lumos_ghq_nd <- function(d, points = 7L, rule = c("auto", "tensor"),
                         as_tensor = FALSE, device = NULL) {
  d <- as.integer(d)
  if (is.na(d) || d < 1L) {
    stop("lumos: lumos_ghq_nd() requires dimension `d >= 1`", call. = FALSE)
  }
  match.arg(rule)
  g1 <- lumos_ghq_1d(points, as_tensor = FALSE)
  if (d == 1L) {
    nodes <- matrix(g1$nodes, ncol = 1L)
    wts <- g1$weights
  } else {
    idx_list <- rep(list(seq_along(g1$nodes)), d)
    grid <- as.matrix(do.call(expand.grid, idx_list))
    nodes <- matrix(g1$nodes[grid], nrow = nrow(grid), ncol = d)
    wts <- apply(matrix(g1$weights[grid], nrow = nrow(grid), ncol = d), 1L, prod)
  }
  log_w <- log(wts)
  if (isTRUE(as_tensor)) {
    return(list(
      nodes = td_as_f64(nodes, device = device),
      weights = td_as_f64(wts, device = device),
      log_weights = td_as_f64(log_w, device = device),
      rule = "tensor"
    ))
  }
  list(nodes = nodes, weights = wts, log_weights = log_w, rule = "tensor")
}

#' Sobol points, optionally with Owen scrambling
#'
#' Base-2 Sobol sequence (Joe & Kuo 2008 direction numbers, up to 64 dimensions) in Gray-code order. With
#' `scramble = TRUE` each dimension gets a nested uniform (Owen) scramble that is a fixed function of `seed`;
#' the R random number generator is neither read nor changed.
#'
#' @param n Number of points; a power of 2 keeps the balance of the sequence.
#' @param d Dimension (1 to 64).
#' @param scramble Logical; `FALSE` returns the plain sequence, whose first point is 0.
#' @param seed Integer seed of the scramble.
#' @return `n` x `d` matrix in (0, 1) when scrambled, in \[0, 1) otherwise.
#' @export
# documented in the hand-written group page; @noRd keeps roxygen from adding a duplicate Rd
#' @noRd
lumos_halton <- function(n, d) {
  .Call(C_lumos_halton_, as.integer(n), as.integer(d))
}

lumos_sobol <- function(n, d, scramble = TRUE, seed = 0L) {
  .Call(C_lumos_sobol_, as.integer(n), as.integer(d), isTRUE(scramble), as.integer(seed))
}
