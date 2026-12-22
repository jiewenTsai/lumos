# Function transforms for R torch, following PyTorch's torch.func: grad(),
# vjp(), jvp(), vmap(), jacrev(), jacfwd(), hessian(). Transforms compose
# (vmap(grad(f)), jacfwd(jacrev(f)), grad(grad(f)) ...).
#
# libtorch has the machinery (functorch levels, tensor wrappers, batching
# rules, dual tensors); lumos adds the level management that torch.func does
# in Python (src/lumos_core.cpp) and runs autograd on the calling thread,
# where functorch keeps its level stack.
#
# Dimensions are 1-based as everywhere in R torch: in_dims = 1 is the first
# dimension. Functions return named lists where torch.func returns tuples.

#' Function transforms: grad, vjp, jvp, vmap, Jacobians and Hessians
#'
#' Composable function transforms in the style of PyTorch's `torch.func`.
#' `lumos_grad()`, `lumos_grad_and_value()`, `lumos_vmap()`, `lumos_jacrev()`,
#' `lumos_jacfwd()`, `lumos_hessian()` and the `lumos_unit_*()` helpers take a
#' function and return a function; `lumos_jvp()`, `lumos_vjp()` and `lumos_hvp()`
#' compute directly, as in `torch.func`. Dimensions are 1-based.
#'
#' Tensors that a transform creates inside its level are wrapped and cannot be
#' printed there; print results after the transform returns.
#' lumos is compiled against the libtorch of the installed R torch:
#' `lumos_ad_available()` checks this; reinstall lumos after upgrading torch.
#'
#' @param f A function of tensors.
#' @param argnums Position(s) (1-based integer scalar or vector) of the argument(s)
#'   to differentiate. When a vector of length > 1 is given, gradients/Jacobians are
#'   returned as a list matching `argnums`.
#' @param has_aux If `TRUE`, `f` returns `list(value, aux)` where `value` is a
#'   scalar tensor to differentiate and `aux` is returned untouched (unwrapped).
#' @param primals,tangents A tensor or a list of tensors, matched in order.
#' @param x,v Tensors of the same shape.
#' @param ... Arguments of `f`.
#' @param X Tensor `[N, d]` with independent units in rows.
#' @param fsum Function of `X` returning a scalar, the sum of unit terms.
#' @param fn Function of `X` returning `[N, m]` (or `[N]`), row `i` depending on `X[i, ]` only.
#' @param in_dims Batched dimension of each argument (1-based or negative; `NA`/`NULL` = not batched).
#' @param out_dims Dimension of the result that holds the batch (1-based or negative).
#' @param randomness Random calls inside vmap: `"error"`, `"same"` or `"different"`.
#' @param chunk_size Optional positive integer batch chunk size for `lumos_vmap()`
#'   to bound peak memory on large batches.
#' @param create_graph Keep the graph of the result so that it can be differentiated
#'   again outside the transforms.
#' @param batch_size Size of the vmap batch.
#' @return See the description; `lumos_jvp()` returns `list(value, jvp)`,
#'   `lumos_vjp()` returns `list(value, vjp_fn)`, `lumos_grad_and_value()` returns a
#'   function returning `list(grad, value)`.
#' @name lumos-func
NULL

.lumos_state <- new.env(parent = emptyenv())
.lumos_state$jvp_nesting <- 0L
.lumos_state$ready <- FALSE

# ---- availability ----

#' @rdname lumos-func
#' @export
lumos_torch_build <- function() {
  tryCatch(.Call(C_lumos_torch_build), error = function(e) NA_character_)
}

# The id of a libtorch build, read the same way as in ./configure: the first line of torch's build-version file, or,
# when an installation of torch has no such file, MAJOR.MINOR.PATCH from the libtorch header.
.torch_build_id <- function(home) {
  f <- file.path(home, "build-version")
  if (file.exists(f)) return(gsub("[[:space:]]", "", readLines(f, n = 1L, warn = FALSE)))
  h <- file.path(home, "include", "torch", "csrc", "api", "include", "torch", "version.h")
  if (!file.exists(h)) return(NA_character_)
  x <- readLines(h, warn = FALSE)
  num <- function(k) sub(sprintf("^#define TORCH_VERSION_%s[[:space:]]*([0-9]+).*", k), "\\1",
    grep(sprintf("^#define TORCH_VERSION_%s[[:space:]]*[0-9]", k), x, value = TRUE)[1L])
  v <- c(num("MAJOR"), num("MINOR"), num("PATCH"))
  if (anyNA(v)) NA_character_ else paste(v, collapse = ".")
}
.torch_build_now <- function() .torch_build_id(system.file(package = "torch"))

#' @rdname lumos-func
#' @export
lumos_ad_available <- function() {
  b <- lumos_torch_build()
  isTRUE(!is.na(b) && nzchar(b) && identical(b, .torch_build_now()))
}

.check_ad <- function() {
  if (isTRUE(.lumos_state$ready)) return(invisible(TRUE))
  if (!lumos_ad_available()) {
    b <- lumos_torch_build()
    if (is.na(b) || !nzchar(b)) {
      stop("lumos: lumos was installed without the function transforms (no libtorch at install time); ",
        "install torch, run torch::install_torch(), then reinstall lumos from source: ",
        "install.packages(\"lumos\", type = \"source\")", call. = FALSE)
    }
    stop(sprintf(paste0("lumos: the function transforms were built against torch %s but torch %s is installed; ",
      "reinstall lumos from source: install.packages(\"lumos\", type = \"source\")"), b, .torch_build_now()), call. = FALSE)
  }
  .lumos_state$ready <- TRUE
  invisible(TRUE)
}

# ---- levels ----

.LUMOS_VMAP <- 1L
.LUMOS_GRAD <- 2L
.LUMOS_JVP <- 3L

.with_level <- function(type, f, batch = 0L, randomness = 0L) {
  .check_ad()
  depth <- .Call(C_lumos_depth)
  lv <- .Call(C_lumos_push, as.integer(type), as.integer(batch), as.integer(randomness))
  on.exit(while (.Call(C_lumos_depth) > depth) .Call(C_lumos_pop), add = TRUE)
  f(lv)
}

#' @rdname lumos-func
#' @export
lumos_with_vmap <- function(batch_size, f, randomness = c("error", "same", "different")) {
  r <- match(match.arg(randomness), c("error", "same", "different")) - 1L
  .with_level(.LUMOS_VMAP, f, batch = batch_size, randomness = r)
}

.dim0 <- function(d) {
  d <- as.integer(d)
  if (is.na(d) || d == 0L) stop("lumos: dimension must be a non-zero integer (1-based or negative)", call. = FALSE)
  if (d > 0L) d - 1L else d
}

.wrap <- function(x, lv) {
  if (inherits(x, "torch_tensor")) .Call(C_lumos_wrap, x, as.integer(lv))
  else if (is.list(x)) lapply(x, .wrap, lv = lv)
  else x
}
.unwrap <- function(x, lv) {
  if (inherits(x, "torch_tensor")) .Call(C_lumos_unwrap, x, as.integer(lv))
  else if (is.list(x)) lapply(x, .unwrap, lv = lv)
  else x
}
.add_bdim <- function(x, dim0, lv) .Call(C_lumos_add_batch_dim, x, as.integer(dim0), as.integer(lv))
.rm_bdim <- function(x, lv, B, out0) .Call(C_lumos_remove_batch_dim, x, as.integer(lv), as.integer(B), as.integer(out0))

# autograd::grad on the calling thread; unused inputs get zeros
.autograd_grad <- function(outputs, inputs, grad_outputs = NULL, retain_graph = create_graph, create_graph = FALSE) {
  if (inherits(outputs, "torch_tensor")) outputs <- list(outputs)
  if (inherits(inputs, "torch_tensor")) inputs <- list(inputs)
  if (inherits(grad_outputs, "torch_tensor")) grad_outputs <- list(grad_outputs)
  .Call(C_lumos_autograd_grad, outputs, inputs, grad_outputs, retain_graph, create_graph)
}

.argnums <- function(argnums, n) {
  a <- as.integer(argnums)
  if (length(a) < 1L || anyNA(a) || any(a < 1L) || any(a > n) || anyDuplicated(a)) {
    stop("lumos: `argnums` must be unique 1-based argument position(s) in 1..nargs", call. = FALSE)
  }
  a
}

# ---- reverse mode ----

#' @rdname lumos-func
#' @export
lumos_grad_and_value <- function(f, argnums = 1L, has_aux = FALSE) {
  has_aux <- isTRUE(has_aux)
  function(...) {
    args <- list(...)
    a <- .argnums(argnums, length(args))
    for (idx in a) {
      if (!inherits(args[[idx]], "torch_tensor")) {
        stop(sprintf("lumos: argument %d selected by `argnums` must be a torch_tensor", idx), call. = FALSE)
      }
    }
    .with_level(.LUMOS_GRAD, function(lv) {
      torch::with_enable_grad({
        args <- lapply(args, .wrap, lv = lv)
        for (idx in a) args[[idx]]$requires_grad_(TRUE)
        res <- do.call(f, args)
        if (has_aux) {
          if (!is.list(res) || length(res) != 2L) {
            stop("lumos: with `has_aux = TRUE`, `f` must return a length-2 list `list(value, aux)`", call. = FALSE)
          }
          y <- res[[1L]]
          aux <- res[[2L]]
        } else {
          y <- res
        }
        if (!inherits(y, "torch_tensor") || y$numel() != 1L) {
          stop("lumos: lumos_grad() needs `f` to return a scalar tensor", call. = FALSE)
        }
        gs <- .autograd_grad(y, args[a], retain_graph = FALSE, create_graph = TRUE)
        grad_out <- if (length(a) == 1L) .unwrap(gs[[1L]], lv) else lapply(gs, .unwrap, lv = lv)
        if (has_aux) {
          list(grad = grad_out, value = .unwrap(y, lv), aux = .unwrap(aux, lv))
        } else {
          list(grad = grad_out, value = .unwrap(y, lv))
        }
      })
    })
  }
}

#' @rdname lumos-func
#' @export
lumos_grad <- function(f, argnums = 1L, has_aux = FALSE) {
  has_aux <- isTRUE(has_aux)
  gv <- lumos_grad_and_value(f, argnums, has_aux = has_aux)
  if (has_aux) {
    function(...) {
      r <- gv(...)
      list(grad = r$grad, aux = r$aux)
    }
  } else {
    function(...) gv(...)$grad
  }
}

#' @rdname lumos-func
#' @export
lumos_vjp <- function(f, ...) {
  args <- list(...)
  st <- .with_level(.LUMOS_GRAD, function(lv) {
    torch::with_enable_grad({
      args <- lapply(args, .wrap, lv = lv)
      for (k in seq_along(args)) if (inherits(args[[k]], "torch_tensor")) args[[k]]$requires_grad_(TRUE)
      y <- do.call(f, args)
      list(y_w = y, args_w = args, value = .unwrap(y, lv), lv = lv)
    })
  })
  is_t <- vapply(st$args_w, inherits, logical(1), what = "torch_tensor")
  list(value = st$value, vjp_fn = function(cotangent) {
    g <- .autograd_grad(st$y_w, st$args_w[is_t], cotangent, retain_graph = TRUE, create_graph = TRUE)
    g <- lapply(g, .unwrap, lv = st$lv)
    if (length(g) == 1L) g[[1]] else g
  })
}

# ---- forward mode ----

.unpack_dual_tree <- function(y, dl, lv) {
  if (inherits(y, "torch_tensor")) {
    u <- .Call(C_lumos_unpack_dual, y, as.integer(dl))
    list(value = .unwrap(u[[1]], lv), jvp = .unwrap(u[[2]], lv))
  } else if (is.list(y)) {
    parts <- lapply(y, .unpack_dual_tree, dl = dl, lv = lv)
    list(
      value = lapply(parts, `[[`, "value"),
      jvp = lapply(parts, `[[`, "jvp")
    )
  } else {
    list(value = y, jvp = NULL)
  }
}

#' @rdname lumos-func
#' @export
lumos_jvp <- function(f, primals, tangents) {
  if (inherits(primals, "torch_tensor")) primals <- list(primals)
  if (inherits(tangents, "torch_tensor")) tangents <- list(tangents)
  if (length(primals) != length(tangents)) stop("lumos: `primals` and `tangents` differ in length", call. = FALSE)
  .with_level(.LUMOS_JVP, function(lv) {
    prev <- .Call(C_lumos_fwd_grad_enabled)
    .Call(C_lumos_set_fwd_grad_enabled, TRUE)
    on.exit(.Call(C_lumos_set_fwd_grad_enabled, prev), add = TRUE)
    outer <- .lumos_state$jvp_nesting == 0L
    .lumos_state$jvp_nesting <- .lumos_state$jvp_nesting + 1L
    on.exit(.lumos_state$jvp_nesting <- .lumos_state$jvp_nesting - 1L, add = TRUE)
    dl <- 0L
    if (outer) {
      dl <- as.integer(.Call(C_lumos_fwad_enter))
      on.exit(.Call(C_lumos_fwad_exit, dl), add = TRUE)
    }
    duals <- Map(function(p, t) {
      pw <- .wrap(p, lv)
      tw <- .wrap(t, lv)
      .Call(C_lumos_make_dual, pw, tw, as.integer(dl))
    }, primals, tangents)
    y <- do.call(f, duals)
    .unpack_dual_tree(y, dl, lv)
  })
}

#' @rdname lumos-func
#' @export
lumos_hvp <- function(f, x, v) lumos_jvp(lumos_grad(f), x, v)$jvp

# ---- vmap ----

.normalize_dims <- function(dims, n, name) {
  if (is.list(dims)) {
    if (length(dims) == 1L) dims <- rep(dims, n)
    if (length(dims) != n) stop(sprintf("lumos: `%s` must have length 1 or %d", name, n), call. = FALSE)
    return(vapply(dims, function(d) if (is.null(d) || is.na(d)) NA_integer_ else as.integer(d), integer(1)))
  }
  if (length(dims) == 1L) return(rep(as.integer(dims), n))
  if (length(dims) != n) stop(sprintf("lumos: `%s` must have length 1 or %d", name, n), call. = FALSE)
  as.integer(dims)
}

.cat_chunks <- function(chunks, od) {
  first <- chunks[[1L]]
  if (inherits(first, "torch_tensor")) {
    if (is.null(od) || is.na(od)) first else torch::torch_cat(chunks, dim = as.integer(od))
  } else if (is.list(first)) {
    ods <- if (length(od) == 1L && !is.list(od)) rep(list(od), length(first))
           else if (length(od) == length(first)) as.list(od)
           else stop("lumos: `out_dims` must have length 1 or match the output list length", call. = FALSE)
    res <- lapply(seq_along(first), function(k) .cat_chunks(lapply(chunks, `[[`, k), ods[[k]]))
    names(res) <- names(first)
    res
  } else {
    first
  }
}

#' @rdname lumos-func
#' @export
lumos_vmap <- function(f, in_dims = 1L, out_dims = 1L, randomness = c("error", "same", "different"), chunk_size = NULL) {
  randomness <- match.arg(randomness)
  if (!is.null(chunk_size)) {
    chunk_size <- as.integer(chunk_size)
    if (length(chunk_size) != 1L || is.na(chunk_size) || chunk_size < 1L) {
      stop("lumos: `chunk_size` must be NULL or a positive integer", call. = FALSE)
    }
  }
  function(...) {
    args <- list(...)
    dims <- .normalize_dims(in_dims, length(args), "in_dims")
    bat <- which(!is.na(dims))
    if (length(bat) == 0L) stop("lumos: lumos_vmap() needs at least one batched argument", call. = FALSE)
    for (j in bat) {
      if (!inherits(args[[j]], "torch_tensor")) {
        stop(sprintf("lumos: lumos_vmap() batched argument %d must be a torch_tensor", j), call. = FALSE)
      }
    }
    B <- unique(vapply(bat, \(j) args[[j]]$size(dims[j]), numeric(1)))
    if (length(B) != 1L) stop("lumos: lumos_vmap() batched arguments differ in batch size", call. = FALSE)

    run_one <- function(cur_args, B_cur) {
      lumos_with_vmap(B_cur, function(lv) {
        for (j in bat) cur_args[[j]] <- .add_bdim(cur_args[[j]], .dim0(dims[j]), lv)
        out <- do.call(f, cur_args)
        unb <- function(o, od) {
          if (inherits(o, "torch_tensor")) {
            if (is.null(od) || is.na(od)) o else .rm_bdim(o, lv, B_cur, .dim0(od))
          } else if (is.list(o)) {
            ods <- if (length(od) == 1L && !is.list(od)) rep(list(od), length(o))
                   else if (length(od) == length(o)) as.list(od)
                   else stop("lumos: `out_dims` must have length 1 or match the output list length", call. = FALSE)
            res <- Map(unb, o, ods)
            names(res) <- names(o)
            res
          } else {
            o
          }
        }
        unb(out, out_dims)
      }, randomness = randomness)
    }

    if (is.null(chunk_size) || chunk_size >= B) {
      return(run_one(args, B))
    }
    splits <- lapply(bat, function(j) torch::torch_split(args[[j]], split_size = chunk_size, dim = dims[j]))
    n_chunks <- length(splits[[1L]])
    chunks_out <- vector("list", n_chunks)
    for (c_idx in seq_len(n_chunks)) {
      c_args <- args
      for (k in seq_along(bat)) c_args[[bat[k]]] <- splits[[k]][[c_idx]]
      B_cur <- c_args[[bat[1L]]]$size(dims[bat[1L]])
      chunks_out[[c_idx]] <- run_one(c_args, B_cur)
    }
    .cat_chunks(chunks_out, out_dims)
  }
}

# ---- Jacobians and Hessians ----

.basis <- function(x) {
  n <- x$numel()
  torch::torch_eye(n, dtype = x$dtype, device = x$device)$reshape(c(n, x$shape))
}

#' @rdname lumos-func
#' @export
lumos_jacrev <- function(f, argnums = 1L) {
  function(...) {
    args <- list(...)
    a <- .argnums(argnums, length(args))
    g <- function(...) {
      zs <- list(...)
      cur <- args
      for (k in seq_along(a)) cur[[a[k]]] <- zs[[k]]
      do.call(f, cur)
    }
    vj <- do.call(lumos_vjp, c(list(g), args[a]))
    E <- .basis(vj$value)
    J <- lumos_vmap(vj$vjp_fn)(E)                      # [m, x...] or list of [m, x_k...]
    if (length(a) == 1L) {
      J$reshape(c(vj$value$shape, args[[a]]$shape))
    } else {
      Map(function(jk, xk) jk$reshape(c(vj$value$shape, xk$shape)), J, args[a])
    }
  }
}

#' @rdname lumos-func
#' @export
lumos_jacfwd <- function(f, argnums = 1L) {
  function(...) {
    args <- list(...)
    a <- .argnums(argnums, length(args))
    one <- function(idx) {
      x <- args[[idx]]
      g <- function(z) { cur <- args; cur[[idx]] <- z; do.call(f, cur) }
      J <- lumos_vmap(function(t) lumos_jvp(g, x, t)$jvp, out_dims = 1L)(.basis(x))   # [n, out...]
      out_shape <- J$shape[-1]
      J <- J$reshape(c(x$numel(), -1))$t()                # [out, n]
      J$reshape(c(out_shape, x$shape))
    }
    if (length(a) == 1L) one(a) else lapply(a, one)
  }
}

# 批次 VJP（is_grads_batched）：一次反傳給 B 組餘切向量；說明見 man/lumos-func.Rd
#' @rdname lumos-func
#' @export
lumos_batched_grad <- function(output, input, cotangents, retain_graph = TRUE, create_graph = FALSE,
                               fallback = TRUE) {
  B <- cotangents$size(1)
  loop <- function() {
    torch::torch_stack(lapply(seq_len(B), function(b) {
      .autograd_grad(output, input, cotangents[b, ..], retain_graph = TRUE, create_graph = create_graph)[[1]]
    }), dim = 1L)
  }
  if (B == 1L) return(loop())
  res <- tryCatch(lumos_with_vmap(B, function(lv) {
    h <- .autograd_grad(output, input, .add_bdim(cotangents, 0L, lv),
      retain_graph = TRUE, create_graph = create_graph)[[1]]
    .rm_bdim(h, lv, B, 0L)
  }), error = function(e) if (isTRUE(fallback)) NULL else stop(e))
  if (is.null(res)) res <- loop()
  res
}

#' @rdname lumos-func
#' @export
lumos_hessian <- function(f, argnums = 1L) lumos_jacfwd(lumos_jacrev(f, argnums), argnums)

# ---- per-unit blocks for functions with independent units ----

#' @rdname lumos-func
#' @export
lumos_unit_hessian <- function(fsum, create_graph = FALSE) {
  function(X) {
    if (X$dim() != 2L) stop("lumos: lumos_unit_hessian() needs X of shape [N, d]", call. = FALSE)
    N <- X$size(1); d <- X$size(2)
    torch::with_enable_grad({
      Xr <- if (X$requires_grad) X else X$detach()$requires_grad_(TRUE)
      g <- .autograd_grad(fsum(Xr), Xr, create_graph = TRUE)[[1]]
      E <- torch::torch_eye(d, dtype = X$dtype, device = X$device)$unsqueeze(2)$expand(c(d, N, d))$contiguous()
      lumos_with_vmap(d, function(lv) {
        h <- .autograd_grad(g, Xr, .add_bdim(E, 0L, lv), retain_graph = create_graph, create_graph = create_graph)[[1]]
        .rm_bdim(h, lv, d, 2L)                             # [N, d, d]
      })
    })
  }
}

#' @rdname lumos-func
#' @export
lumos_unit_jacobian <- function(fn) {
  function(X) {
    if (X$dim() != 2L) stop("lumos: lumos_unit_jacobian() needs X of shape [N, d]", call. = FALSE)
    N <- X$size(1); d <- X$size(2)
    E <- torch::torch_eye(d, dtype = X$dtype, device = X$device)$unsqueeze(2)$expand(c(d, N, d))$contiguous()
    lumos_vmap(function(t) lumos_jvp(fn, X, t)$jvp, out_dims = -1L)(E)   # [N, ..., d]
  }
}
