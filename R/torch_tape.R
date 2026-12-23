#' Record a function once and replay it from C++
#'
#' `lumos_tape(f, inputs)` evaluates `f(inputs[[1]], inputs[[2]], ...)` once in
#' eager mode and records the aten operators it calls. The returned function
#' replays them from C++ through the dispatcher: one call from R per
#' evaluation instead of one per operator. Autograd sees the same operators as
#' in the eager run, so gradients and higher derivatives of the replay work as
#' usual.
#'
#' Like any trace, the tape keeps the control flow and every scalar read in R
#' (for example with `$item()`) of the recording run, and tensors that are not
#' inputs are kept as constants. Check the replay against `f` (values and
#' gradients) before relying on it; `check` does that at the recording inputs.
#'
#' @param f An R function of tensors returning one tensor or an unnamed list of tensors.
#' @param inputs A list of tensors: the arguments of `f`.
#' @param check Compare the replay with `f` at `inputs` (value, and the gradient
#'   with respect to inputs that require grad) to a relative `tol`.
#' @param tol Relative tolerance of the check.
#' @return A function of the same arguments as `f` that replays the tape (returning a tensor or a list, as `f`
#'   does), with attributes `n_ops` (operators replayed), `n_recorded`, `n_folded`, `n_dead` and `ops`. An error
#'   says why when the recording cannot be replayed or the check fails.
#' @export
lumos_tape <- function(f, inputs, check = TRUE, tol = 1e-10) {
  stopifnot(is.list(inputs), all(vapply(inputs, inherits, logical(1), "torch_tensor")))
  single <- FALSE
  nms <- NULL
  record <- function() {
    tp <- .Call(C_lumos_tape_begin, inputs)
    # the recorder must come off on every way out of f: an error, an interrupt, or a jump to an outer handler
    # (tryCatch(error =) alone left it installed, and every later lumos_tape() in the session failed)
    ended <- FALSE
    on.exit(if (!ended) .Call(C_lumos_tape_end, tp, NULL), add = TRUE)
    y <- do.call(f, inputs)
    single <<- inherits(y, "torch_tensor")
    if (!single && !(is.list(y) && length(y) > 0L && all(vapply(y, inherits, logical(1), "torch_tensor")))) {
      stop("lumos_tape: f must return a tensor or a non-empty list of tensors", call. = FALSE)
    }
    ended <- TRUE
    why <- .Call(C_lumos_tape_end, tp, if (single) list(y) else unname(y))
    if (nzchar(why)) stop("lumos_tape: cannot replay: ", why, call. = FALSE)
    if (!single) nms <<- names(y)
    tp
  }
  tp <- record()
  info <- .Call(C_lumos_tape_info, tp)
  # after lumos_save() / lumos_load() the pointer is NULL: record again (f and inputs came back with the closure)
  live <- function() {
    if (!ptr_live(tp)) {
      need_tensors(inputs)
      tp <<- torch::with_enable_grad(record())
    }
    tp
  }
  g <- if (single) {
    function(...) .Call(C_lumos_tape_run, live(), list(...))[[1]]
  } else {
    function(...) {
      r <- .Call(C_lumos_tape_run, live(), list(...))
      names(r) <- nms
      r
    }
  }
  if (check) {
    why <- tape_check(f, g, inputs, tol)
    if (nzchar(why)) stop("lumos_tape: check failed: ", why, call. = FALSE)
  }
  structure(g, n_ops = info[[1]][1], n_consts = info[[1]][2], n_recorded = info[[1]][5], n_folded = info[[1]][6],
    n_dead = info[[1]][7], ops = info[[2]], class = c("lumos_tape", "function"))
}

tape_check <- function(f, g, inputs, tol) {
  req <- which(vapply(inputs, \(x) x$requires_grad, logical(1)))
  one <- function(h) {
    y <- do.call(h, inputs)
    if (inherits(y, "torch_tensor")) y <- list(y)
    tot <- Reduce(`+`, lapply(y, \(v) v$sum()))
    gr <- if (length(req) > 0L && tot$requires_grad) {
      lapply(.autograd_grad(list(tot), inputs[req]), \(t) as.numeric(t$detach()$cpu()))
    } else list()
    list(y = unlist(lapply(y, \(v) as.numeric(v$detach()$cpu()))), gr = gr)
  }
  a <- one(f)
  b <- one(g)
  close <- function(u, v) length(u) == length(v) && all(is.finite(v) == is.finite(u)) &&
    all(abs(u - v)[is.finite(u)] <= tol * pmax(1, abs(u[is.finite(u)])))
  if (!close(a$y, b$y)) return(sprintf("replay value differs from f (max diff %.3g)", max(abs(a$y - b$y))))
  for (j in seq_along(a$gr)) {
    if (!close(a$gr[[j]], b$gr[[j]])) return(sprintf("replay gradient %d differs from f (max diff %.3g)", j,
      max(abs(a$gr[[j]] - b$gr[[j]]))))
  }
  ""
}

#' @export
print.lumos_tape <- function(x, ...) {
  cat(sprintf("<lumos_tape: %d operators replayed (%d recorded, %d folded, %d dropped), %d constants>\n",
    attr(x, "n_ops"), attr(x, "n_recorded"), attr(x, "n_folded"), attr(x, "n_dead"), attr(x, "n_consts")))
  invisible(x)
}

# Report how many operators in a recorded tape are hoisted into the outer-invariant prefix for `hoist_mask`
# (bitmask of 0-based input indices; default 3L = inputs 0 and 1, i.e. p and psi in unit-marginal tapes).
lumos_tape_scope_info <- function(tape, hoist_mask = 3L) {
  if (!inherits(tape, "lumos_tape")) stop("lumos_tape_scope_info: `tape` must come from lumos_tape()", call. = FALSE)
  tp <- environment(tape)$live()
  v <- as.integer(.Call(C_lumos_tape_scope_info, tp, as.integer(hoist_mask)))
  stats::setNames(v, c("n_pre", "n_suf", "n_bridge"))
}

# Parse lumos_tape `ops` string lines into structured op nodes and slot edges for graph export
tape_parse_ops <- function(ops) {
  ops <- as.character(ops %||% character())
  nodes <- list()
  edges <- list()
  slot_producer <- new.env(parent = emptyenv())
  for (i in seq_along(ops)) {
    ln <- trimws(ops[i])
    if (!nzchar(ln)) next
    # Typical format from core_tape_ops: "aten::add(t0, t1) -> t2" or "op: name [in] -> [out]"
    parts <- strsplit(ln, "->", fixed = TRUE)[[1L]]
    lhs <- trimws(parts[1L])
    rhs <- if (length(parts) >= 2L) trimws(parts[2L]) else ""
    op_nm <- sub("\\(.*", "", sub("^[0-9]+[: ]+", "", lhs))
    in_slots <- regmatches(lhs, gregexpr("\\b[a-zA-Z][0-9]+\\b", lhs))[[1L]]
    out_slots <- regmatches(rhs, gregexpr("\\b[a-zA-Z][0-9]+\\b", rhs))[[1L]]
    nid <- sprintf("op_%d", i)
    nodes[[length(nodes) + 1L]] <- data.frame(id = nid, label = sprintf("%d: %s", i, op_nm),
      kind = "op", stringsAsFactors = FALSE)
    for (sl in unique(in_slots)) {
      src <- if (exists(sl, envir = slot_producer, inherits = FALSE)) get(sl, envir = slot_producer, inherits = FALSE) else paste0("in_", sl)
      if (!exists(sl, envir = slot_producer, inherits = FALSE)) {
        nodes[[length(nodes) + 1L]] <- data.frame(id = src, label = sl, kind = "input", stringsAsFactors = FALSE)
        assign(sl, src, envir = slot_producer)
      }
      edges[[length(edges) + 1L]] <- data.frame(from = src, to = nid, label = sl, stringsAsFactors = FALSE)
    }
    for (sl in unique(out_slots)) assign(sl, nid, envir = slot_producer)
  }
  ndf <- if (length(nodes) > 0L) do.call(rbind, nodes) else data.frame(id = character(), label = character(), kind = character(), stringsAsFactors = FALSE)
  ndf <- ndf[!duplicated(ndf$id), , drop = FALSE]
  edf <- if (length(edges) > 0L) do.call(rbind, edges) else data.frame(from = character(), to = character(), label = character(), stringsAsFactors = FALSE)
  list(nodes = ndf, edges = edf)
}

#' Export a recorded `lumos_tape` computation graph as Mermaid or Graphviz DOT
#'
#' @param tape A `lumos_tape` object returned by [lumos_tape()].
#' @param direction Flowchart orientation: `"TD"` (default) or `"LR"`.
#' @return A character scalar with Mermaid (`lumos_tape_mermaid`) or DOT (`lumos_tape_dot`) syntax.
#' @export
lumos_tape_mermaid <- function(tape, direction = c("TD", "LR")) {
  direction <- match.arg(direction)
  if (!inherits(tape, "lumos_tape")) stop("lumos_tape_mermaid: `tape` must come from lumos_tape()", call. = FALSE)
  g <- tape_parse_ops(attr(tape, "ops", exact = TRUE))
  lines <- sprintf("flowchart %s", direction)
  for (i in seq_len(nrow(g$nodes))) {
    lbl <- gsub("\"", "'", g$nodes$label[i], fixed = TRUE)
    if (g$nodes$kind[i] == "input") {
      lines <- c(lines, sprintf("  %s([\"%s\"]):::inp", g$nodes$id[i], lbl))
    } else {
      lines <- c(lines, sprintf("  %s[\"%s\"]:::op", g$nodes$id[i], lbl))
    }
  }
  for (i in seq_len(nrow(g$edges))) {
    lines <- c(lines, sprintf("  %s -->|%s| %s", g$edges$from[i], g$edges$label[i], g$edges$to[i]))
  }
  lines <- c(lines,
    "  classDef inp fill:#E8F1FA,stroke:#2B6CB0,color:#1A365D",
    "  classDef op fill:#F7FAFC,stroke:#4A5568,color:#1A202C")
  paste(lines, collapse = "\n")
}

#' @rdname lumos_tape_mermaid
#' @export
lumos_tape_dot <- function(tape, direction = c("TB", "LR")) {
  direction <- match.arg(direction)
  if (!inherits(tape, "lumos_tape")) stop("lumos_tape_dot: `tape` must come from lumos_tape()", call. = FALSE)
  g <- tape_parse_ops(attr(tape, "ops", exact = TRUE))
  lines <- c("digraph lumos_tape {", sprintf("  rankdir=%s;", direction),
    "  node [fontname=\"Helvetica\", fontsize=10, style=\"filled\"];")
  for (i in seq_len(nrow(g$nodes))) {
    lbl <- gsub("\"", "\\\"", g$nodes$label[i], fixed = TRUE)
    if (g$nodes$kind[i] == "input") {
      lines <- c(lines, sprintf("  %s [label=\"%s\", shape=ellipse, fillcolor=\"#E8F1FA\"];", g$nodes$id[i], lbl))
    } else {
      lines <- c(lines, sprintf("  %s [label=\"%s\", shape=box, fillcolor=\"#F7FAFC\"];", g$nodes$id[i], lbl))
    }
  }
  for (i in seq_len(nrow(g$edges))) {
    lines <- c(lines, sprintf("  %s -> %s [label=\"%s\"];", g$edges$from[i], g$edges$to[i], g$edges$label[i]))
  }
  paste(c(lines, "}"), collapse = "\n")
}
