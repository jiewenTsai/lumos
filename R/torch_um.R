#' Integrate unit-level latent variables out of a log density
#'
#' For models whose units (persons, groups) are independent given the parameters. The caller writes one R function of
#' tensors: the log joint density of each unit at given values of its latent variables. `lumos_unit_marginal()` records
#' it once with [lumos_tape()] and from then on works in C++: it solves each unit's mode by Newton's method, places the
#' integration nodes there (adaptive quadrature, quasi-Monte Carlo, or the Laplace approximation with one node), sums
#' them with `logsumexp`, and differentiates the result with libtorch autograd, including through the solve. No
#' derivative is supplied by hand.
#'
#' The log marginal density is a sum over units, so the units can be split into chunks. Each chunk is differentiated on
#' its own and its graph is then freed, which bounds memory by the largest chunk, and chunks run on several threads.
#' Results are added in chunk order and do not depend on the number of threads.
#'
#' The objective is
#' \deqn{f(p, \psi) = e(p, \psi) - \sum_i \Big\{ \mathrm{logsumexp}_q \big[ \log p(y_i, u_i + L_i^{-T} z_{iq}) +
#' \log w_{iq} \big] - \log |L_i| \Big\}}
#' (with latent classes, a `logsumexp` over classes of the braces), where \eqn{u_i} is the mode, \eqn{L_i L_i^T} is minus the Hessian there, and \eqn{e} is `extra`.
#'
#' @param chunks List with one element per chunk of `n` units, each a list with
#'   \describe{
#'     \item{`one`}{function of `(p, psi, u)`, with `u` of shape `[1, n, d]`, returning the `[n, 1]` tensor of log joint
#'       densities. For a mixture, a list of such functions, one per latent class, each including the log class
#'       probability: every class gets its own mode and nodes, and the classes are summed.}
#'     \item{`all`}{optional: the same (function or list) for `u` of shape `[Q, n, d]`, returning `[n, Q]`. Without it the nodes are
#'       evaluated one by one with `one`.}
#'     \item{`nodes`}{`[n, d, Q]` tensor of nodes `z` on the standardised scale. For the Laplace approximation, one node
#'       at zero.}
#'     \item{`logw`}{`[n, Q]` or `[1, Q]` tensor of log weights: for nodes drawn from a density `q`, `-log(Q) - log q(z)`;
#'       for the Laplace approximation, `d * log(2 * pi) / 2`.}
#'   }
#' @param p Parameter vector (tensor) at which to record.
#' @param psi Optional second parameter vector, with respect to which Hessians are available.
#' @param extra Optional function of `(p, psi)` returning a scalar added to `f`, such as minus a log prior.
#' @param threads Number of threads over chunks.
#' @param rows `TRUE` (default): where a chunk allows it, the Hessian with respect to `psi` (modes `"fgh"` and `"outer"`)
#'   is put together from first and second derivatives of each row's contribution and the node weights, with the nodes
#'   held where they are, instead of one backward pass per element of `psi`. The gradient is not affected. A chunk
#'   allows it when `psi` enters the log joint density through elementwise operators on tensors that are linear in
#'   `psi`, each element of which belongs to one unit and node, and when the chunk has one component and `all`. The first
#'   evaluation of each chunk compares the result with the element-by-element Hessian at fixed nodes (the same
#'   quantity, to 1e-8) and with the general Hessian (what holding the nodes costs, to 1e-3 of its largest element),
#'   and keeps the general way if either differs; with one node, or few, the second always does. `FALSE`: always the general way, which also follows the nodes as `psi` changes.
#' @return A function of `(mode, p, psi = NULL, M = NULL)` returning a list of tensors. `mode` is
#'   \describe{
#'     \item{`"f"`}{the value;}
#'     \item{`"fg"`}{value and gradient with respect to `psi`;}
#'     \item{`"fgh"`}{value, gradient and Hessian with respect to `psi`;}
#'     \item{`"gp"`}{the gradient with respect to `p`;}
#'     \item{`"hess"`}{the Hessian with respect to `p`;}
#'     \item{`"outer"`}{the gradients with respect to `p` and `psi` of `f + sum(M * H) / 2`, where `H` is the Hessian with
#'       respect to `psi` and `M` a fixed matrix (with `M` the inverse of `H`, the derivative of `f + log|H| / 2`);}
#'     \item{`"cross"`}{the gradient with respect to `p` of `sum(M * g)`, where `g` is the gradient with respect to `psi`
#'       and `M` a fixed vector.}
#'   }
#'   It stops with an error when a unit has no mode or the Hessian at the mode is not negative definite. The recording
#'   itself fails when the function reads the value of a tensor in R; see [lumos_tape()].
#' @examples
#' \dontrun{
#' # random intercepts, y[i] ~ normal(p[1] + u[g[i]], 1), u ~ normal(0, exp(p[2])); the Laplace approximation is exact
#' lj <- function(p, psi, u) {
#'   u <- u[1, , 1]
#'   ll <- -0.5 * (y - p[1] - u[g])^2
#'   out <- -0.5 * (u / p[2]$exp())^2 - p[2]
#'   out$index_add(1, g, ll)$unsqueeze(2)
#' }
#' z <- torch_zeros(n, 1, 1, dtype = torch_float64())
#' f <- lumos_unit_marginal(list(list(one = lj, nodes = z, logw = z[, , 1] + log(2 * pi) / 2)), p)
#' f("f", p)[[1]]
#' f("gp", p)[[1]]
#' }
#' @export
lumos_unit_marginal <- function(chunks, p, psi = NULL, extra = NULL, threads = 1L, rows = TRUE) {
  stopifnot(is.list(chunks), length(chunks) > 0L, inherits(p, "torch_tensor"))
  none <- torch::torch_zeros(0L, dtype = p$dtype, device = p$device)
  start <- \(x) (x %||% none)$detach()$clone()$requires_grad_(TRUE)
  pointer <- function(f, inputs, check) environment(lumos_tape(f, inputs, check = check))$tp
  record <- function(i, what) {
    ch <- chunks[[i]]
    fs <- if (is.function(ch[[what]])) list(ch[[what]]) else ch[[what]]
    if (is.null(fs)) return(vector("list", if (is.function(ch$one)) 1L else length(ch$one)))
    q <- if (what == "one") 1L else ch$nodes$size(3)
    u <- if (ch$nodes$size(3) == 0L) {
      torch::torch_zeros(c(1L, ch$nodes$shape[1:2]), dtype = p$dtype, device = p$device)
    } else {
      ch$nodes[, , 1:q, drop = FALSE]$permute(c(3L, 1L, 2L))$contiguous()
    }
    # the chunks share one function: the first one is checked against the eager run
    lapply(fs, pointer, list(start(p), start(psi), start(u)), check = i == 1L)
  }
  idx <- seq_along(chunks)
  make <- function() torch::with_enable_grad(.Call(C_lumos_um_new,
    if (!is.null(extra)) pointer(extra, list(start(p), start(psi)), check = TRUE),
    lapply(idx, record, "one"), lapply(idx, record, "all"),
    lapply(chunks, `[[`, "nodes"), lapply(chunks, `[[`, "logw")))
  live <- um_live(make(), make, p)
  modes <- um_modes
  rflag <- um_rows_flag(rows)
  out_fn <- function(mode, p, psi = NULL, M = NULL) {
    stopifnot(mode %in% names(modes))
    if (mode %in% c("outer", "cross") && is.null(M)) stop("lumos_unit_marginal: mode \"", mode, "\" needs `M`", call. = FALSE)
    .Call(C_lumos_um_eval, live(), modes[[mode]] + rflag, p, psi %||% none, M, as.integer(threads))
  }
  attr(out_fn, "um_live") <- live
  attr(out_fn, "um_rows") <- rflag > 0L
  attr(out_fn, "um_rows_flag") <- rflag
  attr(out_fn, "um_none") <- none
  attr(out_fn, "um_threads") <- as.integer(threads)
  out_fn
}

# One tape for every chunk, with the data as inputs (exp-advb, 2026-12-18; not exported).
# lj: function of (p, psi, u, ...) with u of shape [Q, n, d] and ... the tensors of `data` restricted to the same n
#   units, returning [n, Q]. It must not use the sizes of its inputs as numbers (the tape would keep them): the
#   recording is replayed at another n and Q and compared with the eager run, and an error says so when they differ.
# data: list of tensors whose first dimension is the unit. nodes: [d, Q]. logw: [Q]. The same nodes for every unit.
# wm: NULL, or [M] weights of M node sets: the Q nodes are M sets of Q / M (set after set) and the objective is
#   sum_m wm[m] logsumexp over the nodes of set m (ELBO with one node per set). The row-by-row Hessian is then not used.
# Returns the same function of (mode, p, psi, M) as lumos_unit_marginal().
lumos_unit_marginal_data <- function(lj, data, nodes, logw, p, psi = NULL, chunk = 2000L, extra = NULL, threads = 1L,
                                     rows = TRUE, tol = 1e-9, wm = NULL, shift = NULL, shift_scale = 1.0, n_class = 1L) {
  # shift: NULL, or [N, d]. Then `nodes` [d, Q] is a point set in (0, 1) that every unit moves by its own shift (modulo 1)
  #   before it is turned into normal nodes, and `logw` [Q] is added to minus the log normal density of those nodes.
  #   The nodes of a chunk are made when the chunk is worked on, so none is kept per unit.
  # lj: one function, or a list of functions, one per latent class (each including the log class probability): every
  #   class gets its own mode and nodes, and the classes are summed with logsumexp. All classes read the same data.
  # n_class: when > 1 with a single function `lj`, records ONE vectorized tape taking u [Q, n, C, d] -> [n, C, Q]
  #   instead of duplicating C separate tapes.
  n_class <- as.integer(n_class)
  if (is.na(n_class) || n_class < 1L) stop("lumos_unit_marginal_data: `n_class` must be >= 1", call. = FALSE)
  ljs <- if (is.function(lj)) list(lj) else lj
  if (n_class > 1L && length(ljs) > 1L) {
    stop("lumos_unit_marginal_data: `n_class > 1` takes a single vectorized function `lj`, not a list of class functions", call. = FALSE)
  }
  stopifnot(is.list(ljs), length(ljs) > 0L, all(vapply(ljs, is.function, logical(1))), is.list(data), length(data) > 0L,
    inherits(p, "torch_tensor"))
  none <- torch::torch_zeros(0L, dtype = p$dtype, device = p$device)
  start <- \(x) (x %||% none)$detach()$clone()$requires_grad_(TRUE)
  n_unit <- data[[1L]]$shape[1L]
  d <- nodes$shape[nodes$ndim - 1L]
  inputs <- function(n, q, seed, from = 1L) {
    torch::torch_manual_seed(seed)
    u_sh <- if (n_class == 1L) c(q, n, d) else c(q, n, n_class, d)
    c(list(start(p), start(psi), torch::torch_randn(u_sh, dtype = p$dtype, device = p$device)$requires_grad_(TRUE)),
      lapply(unname(data), \(t) t$narrow(1L, from, n)))
  }
  record <- function(lj) {
    n1 <- min(n_unit, 6L)
    n2 <- if (n_unit <= 4L && n_unit >= 2L) n_unit - 1L else min(n_unit, 4L)
    n3 <- if (n_unit <= 5L && n_unit >= 2L) max(1L, n_unit - 1L) else min(n_unit, 5L)
    tape <- lumos_tape(lj, inputs(n1, 3L, 1L), check = TRUE)
    for (sh in list(c(n2, 5L), c(n3, 1L))) {
      x <- inputs(sh[1L], sh[2L], 2L, from = n_unit - sh[1L] + 1L)
      one <- function(h) {
        y <- do.call(h, x)
        g <- torch::autograd_grad(y$sum(), x[1:3], allow_unused = TRUE)
        c(as.numeric(y$detach()), unlist(lapply(g, \(t) if (torch::is_undefined_tensor(t)) numeric() else as.numeric(t$detach()))))
      }
      a <- one(tape)
      b <- one(lj)
      if (length(a) != length(b) || !isTRUE(max(abs(a - b) / (1 + abs(b))) < tol)) {
        stop("lumos_unit_marginal_data: the recording keeps the number of units or nodes it was made with (replay at ",
          sh[1L], " units and ", sh[2L], " nodes differs from the function)", call. = FALSE)
      }
    }
    # One forward pass over all the data: a function that branches on the data records only the branch of the first units.
    torch::with_no_grad(for (a in seq(1L, n_unit, by = 5000L)) {
      x <- inputs(min(5000L, n_unit - a + 1L), 2L, 3L, from = a)
      b <- do.call(lj, x)
      if (!isTRUE(as.numeric(((do.call(tape, x) - b)$abs() / (1 + b$abs()))$max()$item()) < tol)) {
        stop("lumos_unit_marginal_data: replay differs from the function on the full data (units from ", a,
          "): does the function branch on the data?", call. = FALSE)
      }
    })
    tape
  }
  ptr <- \(f) environment(f)$tp
  make <- function() {
    old_rng <- torch::torch_get_rng_state()
    on.exit(torch::torch_set_rng_state(old_rng), add = TRUE)
    tapes <- torch::with_enable_grad(lapply(ljs, record))
    torch::with_enable_grad(.Call(C_lumos_um_new_data,
    if (!is.null(extra)) ptr(lumos_tape(extra, list(start(p), start(psi)), check = TRUE)),
    if (length(tapes) == 1L) ptr(tapes[[1L]]) else lapply(tapes, ptr), unname(data), as.numeric(n_unit), as.numeric(chunk),
    # nodes [d, Q] and logw [Q]: the same for every unit. nodes [N, d, Q] and logw [N, Q]: each unit its own nodes.
    if (nodes$ndim == 3L) nodes$contiguous() else nodes$unsqueeze(1L)$contiguous(), if (logw$ndim == 2L) logw else logw$unsqueeze(1L), wm, shift, as.numeric(shift_scale), as.numeric(n_class)))
  }
  um_out_fn(um_live(make(), make, none), threads, rows, none)
}

# A function that returns the handle h of a unit marginal. The handle is a C++ pointer, so it is NULL in a fit that was
# written to a file: with lumos_load() the tensors are back, and `make` records the tape and builds the marginal again.
# ref: a tensor, to tell that case from readRDS(), which brings back no tensor at all.
um_live <- function(h, make, ref) {
  force(h)
  force(make)
  force(ref)
  function() {
    if (!ptr_live(h)) {
      need_tensors(list(ref))
      h <<- make()
    }
    h
  }
}

um_modes <- c(f = 0L, fg = 1L, fgh = 2L, outer = 3L, cross = 4L, gp = 5L, hess = 6L, hess_fixed = 7L, fgp = 8L,
  laplace_psi = 9L, laplace_psi_f = 10L, unit_post = 11L, unit_sir = 12L, fg_both = 13L, unit_draw = 14L)

um_rows_flag <- function(rows) {
  if (identical(rows, "fixed")) return(48L)
  if (isTRUE(rows)) return(16L)
  if (is.numeric(rows) && length(rows) == 1L) return(as.integer(rows))
  0L
}

# The function of (mode, p, psi, M) around a unit-marginal handle (lumos_unit_marginal_data(), lumos_unit_marginal_clone()).
# live: function that returns the handle (um_live()).
um_out_fn <- function(live, threads, rows, none) {
  modes <- um_modes
  rflag <- um_rows_flag(rows)
  # mode "learned": psi is not used; M is list(m, s) with each unit's centre [N, d] and scale [N, d, d] (lower triangle,
  # log scale on the diagonal) as parameters instead of solved ones. Returns f, df/dp, df/dm, df/ds ("learned_f": f only).
  out_fn <- function(mode, p, psi = NULL, M = NULL) {
    if (mode %in% c("learned", "learned_f")) {
      return(.Call(C_lumos_um_learned, live(), p, M[[1L]], M[[2L]], as.integer(mode == "learned"), as.integer(threads)))
    }
    stopifnot(mode %in% names(modes))
    if (mode %in% c("outer", "cross") && is.null(M)) stop("lumos_unit_marginal_data: mode \"", mode, "\" needs `M`", call. = FALSE)
    .Call(C_lumos_um_eval, live(), modes[[mode]] + rflag, p, psi %||% none, M, as.integer(threads))
  }
  attr(out_fn, "um_live") <- live
  attr(out_fn, "um_rows") <- rflag > 0L
  attr(out_fn, "um_rows_flag") <- rflag
  attr(out_fn, "um_none") <- none
  attr(out_fn, "um_threads") <- as.integer(threads)
  out_fn
}

# Diagnostic reasons why row-by-row Hessian fell back on any chunk (ip = 0 for outer p, ip = 1 for psi).
lumos_unit_marginal_rows_why <- function(fn, ip = 0L) {
  live <- attr(fn, "um_live", exact = TRUE)
  if (is.null(live)) return(character())
  .Call(C_lumos_um_rows_why, live(), as.integer(ip))
}

# A second unit marginal over the same recording and data, with its own mode cache (not exported).
# fn: a function from lumos_unit_marginal_data() or from this function. The tapes, data views, nodes and the shared
#   row-index pool are shared; each clone keeps its own last modes, so several MCMC chains can evaluate at once (for
#   example through lumos_unit_marginal_batch()) after one recording instead of one per chain.
# threads: C++ threads of the clone (default: those of fn).
lumos_unit_marginal_clone <- function(fn, threads = NULL) {
  src <- attr(fn, "um_live", exact = TRUE)
  if (is.null(src)) stop("lumos_unit_marginal_clone: `fn` must come from lumos_unit_marginal_data()", call. = FALSE)
  none <- attr(fn, "um_none", exact = TRUE)
  rflag <- attr(fn, "um_rows_flag", exact = TRUE) %||% um_rows_flag(attr(fn, "um_rows", exact = TRUE))
  make <- function() .Call(C_lumos_um_clone, src())
  um_out_fn(um_live(make(), make, none), threads %||% attr(fn, "um_threads", exact = TRUE) %||% 1L,
    rflag, none)
}

# Evaluate a list of independent lumos_unit_marginal_data() closures in parallel across C++ threads.
# Per-handle failures return NULL in that slot instead of aborting the other handles.
lumos_unit_marginal_batch <- function(fns, mode, p_list, psi_list = NULL, M_list = NULL, threads = 1L) {
  modes <- um_modes
  stopifnot(is.list(fns), mode %in% names(modes), is.list(p_list), length(fns) == length(p_list))
  n <- length(fns)
  if (n == 0L) return(list())
  if (mode %in% c("outer", "cross") && is.null(M_list)) {
    stop("lumos_unit_marginal_batch: mode \"", mode, "\" needs `M_list`", call. = FALSE)
  }
  handles <- lapply(fns, \(fn) {
    live <- attr(fn, "um_live", exact = TRUE)
    if (is.null(live)) stop("lumos_unit_marginal_batch: every element of `fns` must come from lumos_unit_marginal_data()", call. = FALSE)
    live()
  })
  rflags <- vapply(fns, \(fn) attr(fn, "um_rows_flag", exact = TRUE) %||% um_rows_flag(attr(fn, "um_rows", exact = TRUE)), integer(1))
  rflag_all <- if (all(rflags == rflags[1L])) rflags[1L] else if (all(rflags > 0L)) 16L else 0L
  mode_int <- as.integer(modes[[mode]] + rflag_all)
  if (is.null(psi_list)) {
    psi_list <- lapply(fns, \(fn) attr(fn, "um_none", exact = TRUE) %||% torch::torch_zeros(0L, dtype = p_list[[1L]]$dtype, device = p_list[[1L]]$device))
  }
  .Call(C_lumos_um_eval_batch, handles, mode_int, p_list, psi_list, M_list, as.integer(threads))
}

#' Sparse `psi` Hessian via C++ distance-2 CPR column-colored HVPs
#'
#' Computes the exact sparse Hessian of a `d >= 1` unit-marginal objective with
#' respect to `psi` in `O(n_colors)` HVP passes instead of `O(q)` backward
#' passes, with automatic 3-probe HVP verification and safe dense fallback.
#'
#' @param fn A unit-marginal closure from [lumos_unit_marginal_data()].
#' @param p Outer parameter tensor.
#' @param psi Shared latent `psi` tensor (length `q`).
#' @param nz_pattern A list with 1-based integer index vectors `i`, `j` (and
#'   optional `q`) specifying the symmetric non-zero pattern of `H`.
#' @param fixed Hold quadrature nodes fixed (`TRUE`) or differentiate through
#'   the inner Newton modes (`FALSE`, exact moving-node Hessian).
#' @param verify Verify sparsity with 3 deterministic probe HVPs (default `TRUE`).
#' @param threads Number of C++ worker threads (default `attr(fn, "um_threads")`).
#' @return A list with `f`, `g`, `i`, `j`, `x` (sparse Hessian entries),
#'   `n_colors`, `verified`, and `used_cpr`.
#' @export
lumos_unit_marginal_sparse_hess <- function(fn, p, psi, nz_pattern, fixed = TRUE, verify = TRUE, threads = NULL) {
  live <- attr(fn, "um_live", exact = TRUE)
  if (is.null(live)) stop("lumos_unit_marginal_sparse_hess: `fn` must come from lumos_unit_marginal_data()", call. = FALSE)
  q <- as.integer(psi$numel())
  ii <- as.integer(nz_pattern$i)
  jj <- as.integer(nz_pattern$j)
  ok <- !is.na(ii) & !is.na(jj) & ii >= 1L & ii <= q & jj >= 1L & jj <= q
  lo <- pmin(ii[ok], jj[ok])
  hi <- pmax(ii[ok], jj[ok])
  # Always include diagonal entries 1..q
  all_i <- c(seq_len(q), lo[lo != hi])
  all_j <- c(seq_len(q), hi[lo != hi])
  pk <- (as.numeric(all_i) - 1) * q + all_j
  keep <- !duplicated(pk)
  all_i <- all_i[keep]
  all_j <- all_j[keep]
  thr <- as.integer(threads %||% attr(fn, "um_threads", exact = TRUE) %||% 1L)
  res <- .Call(C_lumos_um_sparse_hess, live(), p, psi, as.integer(all_i - 1L), as.integer(all_j - 1L),
    as.integer(isTRUE(fixed)), as.integer(isTRUE(verify)), thr)
  list(f = res[[1L]], g = res[[2L]], i = all_i, j = all_j, x = res[[3L]],
    n_colors = res[[4L]], verified = res[[5L]], used_cpr = res[[6L]])
}
