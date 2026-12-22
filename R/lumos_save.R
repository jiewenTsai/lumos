# Fits hold torch tensors, tapes and C++ handles, which are external pointers: saveRDS() writes them as NULL. lumos_save()
# writes the tensors (and dtypes, devices) beside the object through the `refhook` of serialize(), and lumos_load() puts
# them back. Tapes and handles are not written: they are recorded again at their first use (lumos_tape(), um_live()).

ptr_live <- function(x) .Call(C_lumos_ptr_live, x)

# an error that says what to do, for an object that went through saveRDS() / readRDS()
need_tensors <- function(x) {
  dead <- vapply(x, \(t) inherits(t, "torch_tensor") && !ptr_live(t), logical(1))
  if (any(dead)) {
    stop("lumos: the tensors of this object are gone: it was saved with saveRDS() or save(), which cannot write torch ",
      "tensors. Save fits with lumos_save(fit, file) and read them with lumos_load(file)", call. = FALSE)
  }
  invisible(TRUE)
}

#' Save a fit to a file and read it back
#'
#' A fit holds torch tensors and recorded C++ tapes, which `saveRDS()` cannot write: read back with `readRDS()` they are
#' empty pointers. `lumos_save()` writes the tensors too, and the object that `lumos_load()` returns works as before:
#' summaries, new evaluations, profiles, sampling. The tapes are recorded again at the first evaluation, and each unit's
#' mode is then solved from zero, so values may differ in the last digits.
#'
#' Works for any R object that holds tensors (lists, functions, environments), not only for fits. The functions inside
#' the object are saved as they are, so read the file with the package versions that wrote it (a warning says when they
#' differ). Like `readRDS()`, only load files that you trust.
#'
#' @param object A `lumos_fit`, `lumos_draws` or other object.
#' @param file Path of the file.
#' @param compress Passed to [saveRDS()].
#' @param device Device to put the tensors on; `NULL`: the device they were on, or the CPU when it is not available.
#' @return `lumos_save()`: `file`, invisibly. `lumos_load()`: the object.
#' @export
lumos_save <- function(object, file, compress = TRUE) {
  stopifnot(is.character(file), length(file) == 1L)
  tensors <- list()
  ids <- new.env(parent = emptyenv())
  hook <- function(x) {
    if (typeof(x) != "externalptr") return(NULL)
    if (inherits(x, "torch_tensor")) {
      if (!ptr_live(x)) need_tensors(list(x))
      key <- .Call(C_lumos_ptr_key, x)
      id <- ids[[key]]
      if (is.null(id)) {
        id <- length(tensors) + 1L
        ids[[key]] <- id
        # views are written alone (contiguous), not with the storage they look into
        tensors[[id]] <<- list(value = x$detach()$cpu()$contiguous()$clone(), device = as.character(x$device),
          grad = x$requires_grad && x$is_leaf, class = class(x))
      }
      return(c("lumos:tensor", as.character(id)))
    }
    if (!ptr_live(x)) return(NULL)
    if (inherits(x, "torch_dtype")) return(c("lumos:dtype", tolower(x$.type())))
    if (inherits(x, "torch_device")) return(c("lumos:device", as.character(x)))
    if (inherits(x, "torch_layout")) return("lumos:layout")
    NULL   # tapes, handles and other pointers: NULL in the file
  }
  blob <- serialize(object, NULL, refhook = hook)
  out <- list(format = "lumos_save 1", versions = save_versions(), blob = blob,
    tensors = torch::torch_serialize(lapply(tensors, `[[`, "value")), meta = lapply(tensors, `[`, c("device", "grad", "class")))
  saveRDS(out, file, compress = compress)
  invisible(file)
}

#' @rdname lumos_save
#' @export
lumos_load <- function(file, device = NULL) {
  x <- readRDS(file)
  if (!is.list(x) || !identical(x$format, "lumos_save 1")) {
    stop("lumos_load: `file` was not written by lumos_save()", call. = FALSE)
  }
  now <- save_versions()
  diff <- names(now)[vapply(names(now), \(k) !identical(now[[k]], x$versions[[k]]), logical(1))]
  if (length(diff)) {
    warning("lumos_load: written with ", paste(sprintf("%s %s (now %s)", diff, x$versions[diff], now[diff]), collapse = ", "),
      call. = FALSE)
  }
  con <- rawConnection(x$tensors)
  on.exit(close(con), add = TRUE)
  value <- torch::torch_load(con)
  put <- function(d) {
    d <- device %||% d
    if (inherits(d, "torch_device")) return(d)
    if (startsWith(d, "cuda") && !torch::cuda_is_available()) d <- "cpu"
    if (startsWith(d, "mps") && !torch::backends_mps_is_available()) d <- "cpu"
    torch::torch_device(d)
  }
  tensors <- Map(function(v, m) {
    v <- v$to(device = put(m$device))
    if (isTRUE(m$grad)) v$requires_grad_(TRUE)
    class(v) <- m$class
    v
  }, value, x$meta)
  hook <- function(s) switch(s[1L],
    "lumos:tensor" = tensors[[as.integer(s[2L])]],
    "lumos:dtype" = save_dtype(s[2L]),
    "lumos:device" = put(s[2L]),
    "lumos:layout" = torch::torch_strided(),
    stop("lumos_load: unknown entry ", s[1L], call. = FALSE))
  unserialize(x$blob, refhook = hook)
}

save_versions <- function() {
  c(R = as.character(getRversion()), torch = as.character(utils::packageVersion("torch")),
    lumos = as.character(utils::packageVersion("lumos")))
}

save_dtype <- function(k) {
  switch(k, double = torch::torch_float64(), float = torch::torch_float32(), half = torch::torch_float16(),
    long = torch::torch_int64(), int = torch::torch_int32(), short = torch::torch_int16(), char = torch::torch_int8(),
    byte = torch::torch_uint8(), bool = torch::torch_bool(),
    stop("lumos_load: unknown dtype ", k, call. = FALSE))
}
