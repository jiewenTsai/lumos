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

#' Stroud-7 degree-7 positive-weight cubature rule for d-dimensional standard normal (d in 3..6)
#'
#' Strictly positive weights integrating all polynomials up to total degree 7
#' exactly under `N(0, I_d)` without `k^d` tensor-product blowup.
#'
#' @param d Integer dimension (`3` to `6`).
#' @param as_tensor Logical; if `TRUE`, return float64 `torch_tensor`s.
#' @param device Optional torch device when `as_tensor = TRUE`.
#' @return List with `nodes` (`n_nodes x d`), `weights`, `log_weights`, and `rule = "stroud7"`.
#' @export
# documented in the hand-written group page; @noRd keeps roxygen from adding a duplicate Rd
#' @noRd
lumos_stroud7 <- function(d, as_tensor = FALSE, device = NULL) {
  d <- as.integer(d)
  if (is.na(d) || !(d %in% 3L:6L)) {
    stop("lumos: lumos_stroud7() requires dimension `d` in 3..6 (for d <= 2 use `lumos_ghq_nd(rule = \"tensor\")`)",
      call. = FALSE)
  }
  parts <- function(tt) {
    c(
      1 - (d - 1) * (tt - 1)^2 / (2 * tt^2) - 1 / tt^2,
      3 - (d - 1) * (tt - 1) / tt - 1 / tt,
      16 - 2 * d
    )
  }
  f <- function(tt) {
    p <- parts(tt)
    p[2L]^2 - p[1L] * p[3L]
  }
  grid <- seq(1.0001, 50, length.out = 5000L)
  fv <- vapply(grid, f, numeric(1))
  i <- which(diff(sign(fv)) != 0)[1L]
  tt_root <- stats::uniroot(f, grid[c(i, i + 1L)], tol = 1e-15)$root
  p <- parts(tt_root)
  rr <- p[3L] / p[2L]
  ss <- 2 * tt_root / (tt_root - 1)
  w1 <- p[1L] / rr / 2
  w2 <- 1 / (2 * ss^3)
  w3 <- 1 / tt_root^3 / 2^d
  w0 <- 1 - 2 * d * w1 - 2 * d * (d - 1) * w2 - 2^d * w3

  ax <- do.call(rbind, lapply(seq_len(d), \(ii) {
    e <- matrix(0, 2L, d)
    e[, ii] <- c(-1, 1) * sqrt(rr)
    e
  }))
  pr <- do.call(rbind, lapply(utils::combn(d, 2L, simplify = FALSE), \(ij) {
    e <- matrix(0, 4L, d)
    e[, ij] <- as.matrix(expand.grid(c(-1, 1), c(-1, 1))) * sqrt(ss)
    e
  }))
  cube <- as.matrix(expand.grid(rep(list(c(-1, 1)), d))) * sqrt(tt_root)
  nodes <- unname(rbind(numeric(d), ax, pr, unname(cube)))
  wts <- c(w0, rep(w1, nrow(ax)), rep(w2, nrow(pr)), rep(w3, nrow(cube)))
  log_w <- log(wts)

  if (isTRUE(as_tensor)) {
    return(list(
      nodes = td_as_f64(nodes, device = device),
      weights = td_as_f64(wts, device = device),
      log_weights = td_as_f64(log_w, device = device),
      rule = "stroud7"
    ))
  }
  list(nodes = nodes, weights = wts, log_weights = log_w, rule = "stroud7")
}

#' Multi-dimensional Gaussian quadrature / cubature rule
#'
#' @param d Integer dimension (`>= 1`).
#' @param points Number of 1D nodes per axis for `"tensor"` rule. Default `7L`.
#' @param rule `"auto"` (`"tensor"` for `d <= 2`, `"stroud7"` for `d >= 3`), `"tensor"`, or `"stroud7"`.
#' @param as_tensor Logical; if `TRUE`, return float64 `torch_tensor`s.
#' @param device Optional torch device when `as_tensor = TRUE`.
#' @return List with `nodes` (`n_nodes x d`), `weights`, `log_weights`, and `rule`.
#' @export
# documented in the hand-written group page; @noRd keeps roxygen from adding a duplicate Rd
#' @noRd
lumos_ghq_nd <- function(d, points = 7L, rule = c("auto", "tensor", "stroud7"),
                         as_tensor = FALSE, device = NULL) {
  d <- as.integer(d)
  if (is.na(d) || d < 1L) {
    stop("lumos: lumos_ghq_nd() requires dimension `d >= 1`", call. = FALSE)
  }
  rule <- match.arg(rule)
  rule_used <- if (rule == "auto") {
    if (d <= 2L) "tensor" else "stroud7"
  } else {
    rule
  }
  if (rule_used == "stroud7") {
    if (d < 2L) {
      stop("lumos: lumos_ghq_nd(rule = \"stroud7\") requires `d >= 2`", call. = FALSE)
    }
    return(lumos_stroud7(d, as_tensor = as_tensor, device = device))
  }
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
lumos_sobol <- function(n, d, scramble = TRUE, seed = 0L) {
  .Call(C_lumos_sobol_, as.integer(n), as.integer(d), isTRUE(scramble), as.integer(seed))
}
