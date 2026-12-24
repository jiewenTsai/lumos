#' Record a function once and replay it from C++
#'
#' `lumos_tape(f, inputs)` evaluates `f(inputs[[1]], inputs[[2]], ...)` once in
#' eager mode and records the aten operators it calls. The returned function
#' replays them from C++ through the dispatcher: one call from R per
#' evaluation instead of one per operator. Autograd sees the same operators as
#' in the eager run, so gradients and higher derivatives of the replay work as
#' usual.
#'
#' Like any trace, the tape keeps the control flow of the recording run, and
#' tensors that are not inputs are kept as constants. A failure is an error,
#' not a wrong number, as far as the tape can tell:
#' \itemize{
#'   \item Reading the value of a tensor that depends on the inputs back into R
#'     stops the recording, since R code may branch on it: `$item()`,
#'     `as.numeric()`, `as.double()`, `as.integer()`, `as.logical()`,
#'     `as.array()`, `as.matrix()` and `as_array()`. Values of constants may be
#'     read. A read made inside the R code of torch itself is not seen.
#'   \item An input-dependent operator that writes into a constant sharing
#'     memory with another constant that was read stops the recording
#'     (`clone()` the constant first).
#'   \item Random operators (`torch_randn()`, `torch_rand_like()`, ...) are
#'     replayed, so every replay draws again from the torch generator, as `f`
#'     does.
#'   \item The unary minus `-x`, `torch_zeros_like(x)`, `torch_ones_like(x)`
#'     and the other `_like` functions follow the shape of `x` in the replay.
#' }
#'
#' What the tape cannot see is a \emph{size} read in R. `length(x)`, `dim(x)`,
#' `x$shape`, `x$size()`, `nrow(x)` and a tensor created from them
#' (`torch_zeros(length(x))`, `x$view(c(dim(x)[1], -1))`) put the number of the
#' recording run into the tape: `x$sum() / length(x)` divides by the recorded
#' length for ever. At the recorded shapes that is correct. At other shapes it
#' is not, and nothing may fail. So with `check = TRUE` the replay is compared
#' with `f` the first time it is called with input shapes (or dtypes) it has
#' not been compared at, and an error says so when they differ; that call runs
#' `f` once. Write `x$mean()`, `x$sum(dim)`, `torch_zeros_like(x)`,
#' `x$new_zeros()`, `x$flatten(start_dim = 2)` and the like for a tape that is
#' to be replayed at several shapes, and give such shapes in `check_inputs`.
#'
#' Also not supported: control flow that depends on the inputs in any way the
#' list above does not catch (an `if` on a size, a loop whose length is a size,
#' `tryCatch()` around a torch error), R side effects, and a function whose
#' result depends on state outside its arguments that changes between calls.
#' With `check = FALSE` none of the comparisons is made, at the recording or
#' later.
#'
#' @param f An R function of tensors returning one tensor or an unnamed list of tensors.
#' @param inputs A list of tensors: the arguments of `f`.
#' @param check Compare the replay with `f` (value, and the gradient with respect to inputs that require grad) to a
#'   relative `tol`: at `inputs`, at a second point of the same shapes (the floating-point inputs moved by about
#'   0.1 percent; skipped when `f` itself fails there), at every element of `check_inputs`, and later at the first
#'   replay with input shapes or dtypes not compared before (values only).
#' @param tol Relative tolerance of the check.
#' @param check_inputs `NULL`, or a list of further input lists (each like `inputs`, possibly of other shapes) at
#'   which the replay is compared with `f` when `check` is `TRUE`.
#' @return A function of the same arguments as `f` that replays the tape (returning a tensor or a list, as `f`
#'   does), with attributes `n_ops` (operators replayed), `n_recorded`, `n_folded`, `n_dead`, `ops` and `checked`
#'   (the comparisons made at the recording). An error says why when the recording cannot be replayed or a check
#'   fails.
#' @export
lumos_tape <- function(f, inputs, check = TRUE, tol = 1e-10, check_inputs = NULL) {
  stopifnot(is.list(inputs), all(vapply(inputs, inherits, logical(1), "torch_tensor")))
  if (!is.null(check_inputs)) {
    ok <- is.list(check_inputs) && all(vapply(check_inputs, \(x) is.list(x) && length(x) == length(inputs) &&
      all(vapply(x, inherits, logical(1), "torch_tensor")), logical(1)))
    if (!ok) stop("lumos_tape: `check_inputs` must be a list of lists of tensors, each with as many tensors as `inputs`", call. = FALSE)
  }
  single <- FALSE
  nms <- NULL
  guard <- isTRUE(check)
  record <- function() {
    tp <- .Call(C_lumos_tape_begin, inputs)
    # the recorder must come off on every way out of f: an error, an interrupt, or a jump to an outer handler
    # (tryCatch(error =) alone left it installed, and every later lumos_tape() in the session failed)
    ended <- FALSE
    on.exit(if (!ended) .Call(C_lumos_tape_end, tp, NULL), add = TRUE)
    unguard <- tape_guard_reads()
    on.exit(unguard(), add = TRUE)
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
  # The first replay at input shapes (or dtypes) at which the replay has not been compared with f: compare the values.
  # A size that f read in R is a number in the tape, and at another size the replay can be wrong without an error.
  first_at <- function(ins) {
    h <- live()
    if (.Call(C_lumos_tape_seen, h, ins, FALSE)) return(.Call(C_lumos_tape_run, h, ins, FALSE))
    # called inside another recording: that tape has its own checks, and reading values here would stop it
    if (length(ins) > 0L && .Call(C_lumos_tape_is_dyn, ins[[1L]]) >= 0L) return(.Call(C_lumos_tape_run, h, ins, FALSE))
    where <- sprintf("input shapes %s (recorded at %s)", tape_shapes(ins), tape_shapes(inputs))
    hint <- paste0("`f` probably reads a size of its inputs in R (length(x), dim(x), x$shape) or makes a tensor of a ",
      "fixed size, and the tape kept the number of the recording; see ?lumos_tape")
    rng <- torch::torch_get_rng_state()
    a <- tryCatch(tape_values(do.call(f, ins)), error = \(e) stop("lumos_tape: the replay has not been compared with `f` at ",
      where, ", and `f` fails there: ", conditionMessage(e), call. = FALSE))
    torch::torch_set_rng_state(rng)
    r <- tryCatch(.Call(C_lumos_tape_run, h, ins, FALSE), error = \(e) stop("lumos_tape: the replay fails at ", where, ": ",
      conditionMessage(e), ". ", hint, call. = FALSE))
    b <- tape_values(r)
    if (!tape_close(a, b, tol)) {
      stop(sprintf("lumos_tape: the replay differs from `f` at %s%s. %s", where,
        if (length(a) == length(b)) sprintf(" (max diff %.3g)", max(abs(a - b), na.rm = TRUE)) else " (another number of values)",
        hint), call. = FALSE)
    }
    .Call(C_lumos_tape_seen, h, ins, TRUE)
    r
  }
  g <- if (single) {
    function(...) {
      r <- .Call(C_lumos_tape_run, live(), list(...), guard)
      if (is.null(r)) r <- first_at(list(...))
      r[[1L]]
    }
  } else {
    function(...) {
      r <- .Call(C_lumos_tape_run, live(), list(...), guard)
      if (is.null(r)) r <- first_at(list(...))
      names(r) <- nms
      r
    }
  }
  checked <- character()
  if (guard) {
    # the checks themselves replay without the shape guard: they are the comparison
    g0 <- function(...) {
      r <- .Call(C_lumos_tape_run, tp, list(...), FALSE)
      if (single) r[[1L]] else r
    }
    why <- tape_check(f, g0, inputs, tol)
    if (nzchar(why)) stop("lumos_tape: check failed: ", why, call. = FALSE)
    checked <- "inputs"
    # A second point of the same shapes: a value of the inputs that the tape kept as a constant shows up here. All
    # floating-point inputs move; when f fails there (data that must be whole numbers, say), only those that require grad.
    for (only_grad in c(FALSE, TRUE)) {
      x2 <- tryCatch(tape_second_point(inputs, only_grad), error = \(e) NULL)
      if (is.null(x2)) next
      why <- suppressWarnings(tape_check(f, g0, x2, tol, f_may_fail = TRUE))
      if (is.na(why)) next
      if (nzchar(why)) {
        stop("lumos_tape: check failed at a second point (the inputs moved by about 0.1 percent): ", why,
          ". The tape kept something that depends on the values of the inputs; see ?lumos_tape", call. = FALSE)
      }
      checked <- c(checked, "second point")
      break
    }
    for (k in seq_along(check_inputs)) {
      why <- tape_check(f, g0, check_inputs[[k]], tol)
      if (nzchar(why)) {
        stop(sprintf("lumos_tape: check failed at check_inputs[[%d]] (shapes %s, recorded at %s): %s", k,
          tape_shapes(check_inputs[[k]]), tape_shapes(inputs), why), call. = FALSE)
      }
      .Call(C_lumos_tape_seen, tp, check_inputs[[k]], TRUE)
      checked <- c(checked, sprintf("check_inputs[[%d]]", k))
    }
  }
  structure(g, n_ops = info[[1]][1], n_consts = info[[1]][2], n_recorded = info[[1]][5], n_folded = info[[1]][6],
    n_dead = info[[1]][7], ops = info[[2]], checked = checked, class = c("lumos_tape", "function"))
}

# The R conversions of a tensor call no aten operator, so the recorder (lumos_tape.cpp) cannot see them. While a
# recording runs, the torch_tensor methods of these generics are replaced by ones that first ask the recorder whether
# the tensor depends on the inputs, and stop when it does. The methods are put back when the recording ends. Calls
# made from the R code of torch itself find torch's own functions before the registered methods and are not guarded.
tape_read_generics <- c("as_array", "as.array", "as.matrix", "as.numeric", "as.double", "as.integer", "as.logical",
  "as.complex")
tape_guard_env <- new.env(parent = emptyenv())
tape_guard_reads <- function() {
  e <- tape_guard_env
  if (is.null(e$methods)) {
    ns <- asNamespace("torch")
    e$methods <- lapply(stats::setNames(nm = tape_read_generics), function(gen) {
      orig <- utils::getS3method(gen, "torch_tensor", optional = TRUE, envir = ns)
      if (!is.function(orig)) return(NULL)
      guarded <- function(x, ...) {
        if (identical(.Call(C_lumos_tape_is_dyn, x), 1L)) {
          stop("lumos_tape: the value of an input-dependent tensor was read in R (", gen, "()), so the control flow ",
            "may depend on it; pass it as an input or keep it as a tensor", call. = FALSE)
        }
        orig(x, ...)
      }
      # The table registerS3method() writes to (that of the namespace of the generic; base for an internal generic).
      # Writing there directly is 30 times faster, which counts when one tape is recorded per chunk of the data; it
      # is used only when the table is seen to hold torch's method under the expected name.
      gf <- get(gen, envir = ns)
      tbl <- (if (typeof(gf) == "closure") environment(gf) else baseenv())[[".__S3MethodsTable__."]]
      key <- paste0(gen, ".torch_tensor")
      if (!is.environment(tbl) || !identical(tbl[[key]], orig)) tbl <- NULL
      list(gen = gen, key = key, orig = orig, guarded = guarded, tbl = tbl, ns = ns)
    })
    e$methods <- Filter(Negate(is.null), e$methods)
  }
  put <- function(m, method) {
    if (is.null(m$tbl)) registerS3method(m$gen, "torch_tensor", method, envir = m$ns) else assign(m$key, method, envir = m$tbl)
  }
  for (m in e$methods) put(m, m$guarded)
  function() for (m in e$methods) put(m, m$orig)
}

tape_shapes <- function(x) {
  paste(vapply(x, \(t) sprintf("[%s]", paste(dim(t), collapse = ", ")), character(1)), collapse = " ")
}
tape_values <- function(y) {
  if (inherits(y, "torch_tensor")) y <- list(y)
  unlist(lapply(y, \(v) as.numeric(v$detach()$cpu())))
}
tape_close <- function(u, v, tol) {
  length(u) == length(v) && all(is.finite(v) == is.finite(u)) &&
    all(abs(u - v)[is.finite(u)] <= tol * pmax(1, abs(u[is.finite(u)])))
}
# The floating-point inputs moved by about 0.1 percent (each element by another amount), the others as they are.
tape_second_point <- function(inputs, only_grad = FALSE) {
  moved <- FALSE
  out <- lapply(inputs, function(x) {
    if (!x$is_floating_point() || x$numel() == 0L || (only_grad && !x$requires_grad)) return(x)
    moved <<- TRUE
    xd <- x$detach()
    k <- torch::torch_arange(1, x$numel(), dtype = x$dtype, device = x$device)$cos()$view_as(xd)
    xd$add(xd$abs()$add(1)$mul(k)$mul(1e-3))$requires_grad_(x$requires_grad)
  })
  if (moved) out else NULL
}

# "" when the replay g agrees with f at `inputs` (values, and gradients with respect to the inputs that require grad),
# else what differs. f_may_fail: NA when f itself fails at these inputs. Both runs start from the same state of the
# torch generator, so a function that draws random numbers agrees with its replay.
tape_check <- function(f, g, inputs, tol, f_may_fail = FALSE) {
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
  rng <- torch::torch_get_rng_state()
  a <- if (f_may_fail) tryCatch(one(f), error = \(e) NULL) else one(f)
  if (is.null(a)) return(NA_character_)
  torch::torch_set_rng_state(rng)
  b <- tryCatch(one(g), error = \(e) conditionMessage(e))
  if (is.character(b)) return(paste0("the replay fails: ", b))
  close <- function(u, v) tape_close(u, v, tol)
  if (!close(a$y, b$y)) {
    return(if (length(a$y) != length(b$y)) "replay returns another number of values than f" else
      sprintf("replay value differs from f (max diff %.3g)", max(abs(a$y - b$y), na.rm = TRUE)))
  }
  for (j in seq_along(a$gr)) {
    if (!close(a$gr[[j]], b$gr[[j]])) return(sprintf("replay gradient %d differs from f (max diff %.3g)", j,
      max(abs(a$gr[[j]] - b$gr[[j]]), na.rm = TRUE)))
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

# The operator lines of a tape (attribute `ops`, written by core_tape_ops() in lumos_tape.cpp) as nodes and edges.
# A line is "aten::add.Tensor | t:2 t:0i other -> 3": operator | arguments -> result slots. An argument is `other`
# (not a tensor), `t:<slot>` or `list:<slot>:<slot>...`, with `!` after `t` or `list` when the operator writes into
# it. A slot ends in `i` for an input of the tape and in `c` for a constant; -1 is an empty entry of a list.
tape_parse_ops <- function(ops) {
  ops <- as.character(ops %||% character())
  nodes <- list()
  edges <- list()
  producer <- character()  # slot -> id of the operator that made it
  node <- function(id, label, kind) {
    nodes[[length(nodes) + 1L]] <<- data.frame(id = id, label = label, kind = kind, stringsAsFactors = FALSE)
  }
  for (i in seq_along(ops)) {
    ln <- trimws(ops[i])
    if (!nzchar(ln)) next
    m <- regmatches(ln, regexec("^(\\S+) \\|(.*) ->(.*)$", ln))[[1L]]
    if (length(m) != 4L) stop("lumos_tape: cannot read the operator line \"", ln, "\"", call. = FALSE)
    nid <- sprintf("op_%d", i)
    node(nid, sprintf("%d: %s", i, m[2L]), "op")
    args <- strsplit(trimws(m[3L]), " +")[[1L]]
    args <- sub("^(t|list)!?:", "", args[grepl("^(t|list)!?:", args)])
    for (sl in unique(unlist(strsplit(args, ":", fixed = TRUE)))) {
      num <- sub("[ci]$", "", sl)
      if (!grepl("^[0-9]+$", num)) next
      src <- if (endsWith(sl, "i")) {
        node(paste0("in_", num), sprintf("input %d", as.integer(num) + 1L), "input")
        paste0("in_", num)
      } else if (endsWith(sl, "c") || is.na(producer[num])) {
        node(paste0("const_", num), sprintf("constant (slot %s)", num), "const")
        paste0("const_", num)
      } else {
        producer[[num]]
      }
      edges[[length(edges) + 1L]] <- data.frame(from = src, to = nid, label = num, stringsAsFactors = FALSE)
    }
    out <- strsplit(trimws(m[4L]), " +")[[1L]]
    producer[out[nzchar(out)]] <- nid
  }
  ndf <- if (length(nodes) > 0L) do.call(rbind, nodes) else data.frame(id = character(), label = character(), kind = character(), stringsAsFactors = FALSE)
  ndf <- ndf[!duplicated(ndf$id), , drop = FALSE]
  edf <- if (length(edges) > 0L) do.call(rbind, edges) else data.frame(from = character(), to = character(), label = character(), stringsAsFactors = FALSE)
  list(nodes = ndf, edges = edf)
}

#' Export a recorded `lumos_tape` computation graph as Mermaid or Graphviz DOT
#'
#' One node per replayed operator, per input of the tape and per constant; an edge from the node that made a tensor
#' to every operator that reads it, labelled with the slot number of the tensor.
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
    } else if (g$nodes$kind[i] == "const") {
      lines <- c(lines, sprintf("  %s([\"%s\"]):::const", g$nodes$id[i], lbl))
    } else {
      lines <- c(lines, sprintf("  %s[\"%s\"]:::op", g$nodes$id[i], lbl))
    }
  }
  for (i in seq_len(nrow(g$edges))) {
    lines <- c(lines, sprintf("  %s -->|%s| %s", g$edges$from[i], g$edges$label[i], g$edges$to[i]))
  }
  lines <- c(lines,
    "  classDef inp fill:#E8F1FA,stroke:#2B6CB0,color:#1A365D",
    "  classDef const fill:#FFF8E1,stroke:#B7791F,color:#5F370E",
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
    } else if (g$nodes$kind[i] == "const") {
      lines <- c(lines, sprintf("  %s [label=\"%s\", shape=ellipse, fillcolor=\"#FFF8E1\"];", g$nodes$id[i], lbl))
    } else {
      lines <- c(lines, sprintf("  %s [label=\"%s\", shape=box, fillcolor=\"#F7FAFC\"];", g$nodes$id[i], lbl))
    }
  }
  for (i in seq_len(nrow(g$edges))) {
    lines <- c(lines, sprintf("  %s -> %s [label=\"%s\"];", g$edges$from[i], g$edges$to[i], g$edges$label[i]))
  }
  paste(c(lines, "}"), collapse = "\n")
}
