#' Fused log marginal likelihood for linear predictors with unit-level quadrature
#'
#' `lumos_linpred()` prepares, and `lumos_linpred_fgh()` evaluates, the log
#' marginal likelihood of a model whose linear predictor is linear in the
#' Laplace effects `psi`, with a unit-level latent `theta` integrated on given
#' quadrature nodes:
#'
#' \deqn{\eta_r(\theta) = o_r + \sum_k A_{rk}\theta_k + \sum_t c_{rt}\,\psi_{j_{rt}}\,(\theta_{k_t}\ \mathrm{or}\ 1),}
#' \deqn{f(\psi) = \sum_u \log \sum_q \exp\{lw_{uq} + \sum_{r \in u} \log p(y_r \mid \eta_r(\theta_{uq}))\}.}
#'
#' Each term holds at most one `psi` factor and at most one `theta` factor;
#' `o`, `A` and `c` are data or outer parameters, so they are fixed at each
#' outer point. The kernel returns `f`, its gradient and its Hessian in `psi`
#' (Louis identity) in one pass over the rows, keeping the per row-node values
#' in cache. It is plain C++ (no libtorch) and takes doubles.
#'
#' @param y Response (numeric).
#' @param unit Integer unit of each row (1..U): the block that one quadrature integrates over.
#' @param family One of `"bernoulli_logit"`, `"binomial_logit"`, `"poisson_log"`, `"normal"`.
#' @param term_psi Integer matrix n x T: the `psi` index (1-based) of term t in row r, `NA` when the row has no such
#'   term. `NULL` for no `psi` terms.
#' @param term_theta Integer vector of length T: the `theta` dimension (1-based) that multiplies term t, `NA` for none.
#' @param n_psi Length of `psi`.
#' @param K Dimension of `theta`.
#' @param Q Number of quadrature nodes per unit.
#' @param trials Number of trials (binomial only).
#' @param group Optional integer group of each row, for `lumos_linpred_theta()` with the Bernoulli family: the rows of a
#'   group are the linear predictors of one categorical response (softmax, with a reference category whose predictor is
#'   0), and `y = 1` marks the observed category (none: the reference). Groups of one row are Bernoulli rows.
#' @return `lumos_linpred()`: a prepared object for `lumos_linpred_fgh()`.
#' @export
lumos_linpred <- function(y, unit, family = c("bernoulli_logit", "binomial_logit", "poisson_log", "normal"),
                          term_psi = NULL, term_theta = integer(), n_psi, K, Q, trials = NULL,
                          group = NULL) {
  family <- match.arg(family)
  n <- length(y)
  unit <- as.integer(unit)
  stopifnot(length(unit) == n, !anyNA(unit), min(unit) >= 1L)
  U <- max(unit)
  term_theta <- as.integer(term_theta)
  T_ <- length(term_theta)
  if (T_ > 0L) {
    term_psi <- matrix(as.integer(term_psi), nrow = n)
    stopifnot(ncol(term_psi) == T_)
    if (any(term_psi < 1L | term_psi > n_psi, na.rm = TRUE)) stop("lumos_linpred: term_psi out of 1..n_psi", call. = FALSE)
    if (any(term_theta < 1L | term_theta > K, na.rm = TRUE)) stop("lumos_linpred: term_theta out of 1..K", call. = FALSE)
    tp <- term_psi - 1L
    tp[is.na(tp)] <- -1L
  } else {
    tp <- integer()
  }
  tth <- term_theta - 1L
  tth[is.na(tth)] <- -1L
  if (family == "binomial_logit") stopifnot(length(trials) == n)
  ord <- if (is.null(group)) order(unit) else order(unit, group)
  if (!is.null(group)) {
    group <- as.integer(group)
    if (family != "bernoulli_logit" || T_ > 0L) {
      stop("lumos_linpred: `group` needs the bernoulli_logit family and no psi terms", call. = FALSE)
    }
    stopifnot(length(group) == n, !anyNA(group))
    g_ord <- group[ord]
    o_g <- order(group, unit)
    if (any(diff(group[o_g]) == 0L & diff(unit[o_g]) != 0L)) stop("lumos_linpred: a group spans several units", call. = FALSE)
    if (anyDuplicated(group[y == 1])) stop("lumos_linpred: a group has more than one y = 1", call. = FALSE)
  }
  structure(list(
    family = match(family, c("bernoulli_logit", "binomial_logit", "poisson_log", "normal")),
    y = as.numeric(y), trials = if (family == "binomial_logit") as.numeric(trials) else NULL,
    ord = as.integer(ord - 1L), off = as.integer(c(0L, cumsum(tabulate(unit, U)))),
    grp = if (is.null(group)) NULL else g_ord, term_psi = as.integer(tp), term_theta = as.integer(tth),
    n_psi = as.integer(n_psi), K = as.integer(K), Q = as.integer(Q)
  ), class = "lumos_linpred")
}

#' @rdname lumos_linpred
#' @param obj A `lumos_linpred()` object.
#' @param psi Numeric `psi` (length `n_psi`).
#' @param nodes Quadrature nodes, array Q x K x U (node q of unit u in dimension k).
#' @param lw Log node weights, matrix Q x U (including the prior of `theta` and any adaptive correction).
#' @param offset Numeric offset of each row (`o`).
#' @param A Numeric n x K matrix of `theta` coefficients, or `NULL`.
#' @param coef Numeric n x T matrix of term coefficients (`c`).
#' @param sigma Residual SD (normal only), length 1 or n.
#' @param need 0: `f`; 1: `f` and `g`; 2: `f`, `g` and `H`; 3: also `tr`.
#' @param Ainv Symmetric n_psi x n_psi matrix, needed for `need = 3`: `tr[j]` is the sum over units of
#'   \eqn{\mathrm{tr}(A^{-1} \partial H_u / \partial \psi_j)}, so with `Ainv` the inverse of the joint negative Hessian
#'   the gradient of \eqn{\frac12 \log\det} of that Hessian is `-tr / 2` plus the prior's share.
#' @return `lumos_linpred_fgh()`: a list with `f`, and `g`, `H` and `tr` as asked.
#' @export
lumos_linpred_fgh <- function(obj, psi, nodes, lw, offset, A = NULL, coef = NULL, sigma = NULL, need = 2L,
                              Ainv = NULL) {
  stopifnot(inherits(obj, "lumos_linpred"))
  if (!is.null(obj$grp)) stop("lumos_linpred_fgh: grouped rows are only for lumos_linpred_theta()", call. = FALSE)
  if (need >= 3L && is.null(Ainv)) stop("lumos_linpred_fgh: need = 3 needs Ainv", call. = FALSE)
  dyn <- list(nodes = as.double(nodes), lw = as.double(lw), offset = as.double(offset),
    A = if (is.null(A)) NULL else as.double(A), coef = if (is.null(coef)) NULL else as.double(coef),
    sigma = if (is.null(sigma)) NULL else as.double(sigma), Ainv = if (is.null(Ainv)) NULL else as.double(Ainv))
  .Call(C_lumos_linpred_fgh, unclass(obj), dyn, as.double(psi), as.integer(need))
}

#' @rdname lumos_linpred
#' @details `lumos_linpred_theta()` is the same pass for models without `psi` terms. It returns the derivatives of
#'   `f` in each row's `offset` and `A`, so a caller that has those two as differentiable functions of its parameters
#'   gets the parameter gradient from one backward pass over the rows, without any rows x nodes array. Units without
#'   rows are allowed at the end (`U` is taken from `lw`).
#' @return `lumos_linpred_theta()`: a list with `ll` (per unit); for `need >= 1` also `w` (Q x U posterior node
#'   weights), `go` (df/d offset) and `gA` (df/d A); for `need = 2` also `gn` (Q x K x U), the derivative in the node
#'   positions through the rows (not through `lw`).
#' @export
lumos_linpred_theta <- function(obj, nodes, lw, offset, A, sigma = NULL, need = 1L) {
  stopifnot(inherits(obj, "lumos_linpred"))
  if (length(obj$term_theta) > 0L) stop("lumos_linpred_theta: the model has psi terms; use lumos_linpred_fgh()", call. = FALSE)
  dyn <- list(nodes = as.double(nodes), lw = as.double(lw), offset = as.double(offset), A = as.double(A),
    sigma = if (is.null(sigma)) NULL else as.double(sigma))
  .Call(C_lumos_linpred_theta, unclass(obj), dyn, as.integer(need))
}
