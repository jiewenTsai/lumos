utils::globalVariables(c("self", "super", ".."))  # ..: torch's ellipsis index (x[.., 1])

# ---- loading the C++ engine ----
# lumos is two shared libraries (see ./configure). lumos.so needs no libtorch and is loaded by useDynLib(); it
# registers every entry point, with a stand-in for those of the engine. lumos_engine.so is compiled against the
# libtorch and the lantern library of one version of R torch, and uses parts of both that are not a public
# interface (src/lumos_shim.h lists them). So it is loaded here, and only when
#   1. it was built, and LUMOS_NO_AD is not 1;
#   2. the R package torch and the libtorch that are installed are the versions it was built against;
#   3. that torch is not newer than the newest one lumos was tested with (.torch_tested), or LUMOS_UNTESTED_TORCH is 1;
#   4. it loads (the libraries of torch are there), and
#   5. its self check passes (lumos and the loaded libtorch agree on the layout of the objects lumos reads) and its
#      operators register.
# Then the entry points (the C_lumos_* objects of the namespace) are pointed at the engine. Otherwise the stand-ins
# stay: lumos_ad_available() is FALSE, the fits use the R engine, and everything that needs the engine stops with
# the reason found here. Nothing of the engine runs against a torch it was not built for.

.lumos_engine <- new.env(parent = emptyenv())
.lumos_engine$loaded <- FALSE
.lumos_engine$built <- FALSE
.lumos_engine$mismatch <- FALSE
.lumos_engine$reason <- "the C++ engine of lumos has not been loaded"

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
# the torch that is loaded with lumos: its directory, the version of the R package, the id of its libtorch
.torch_now <- function() {
  home <- tryCatch(getNamespaceInfo(asNamespace("torch"), "path"), error = function(e) "")
  if (!nzchar(home)) home <- system.file(package = "torch")
  list(home = home,
       torch = tryCatch(as.character(utils::packageVersion("torch", lib.loc = dirname(home))), error = function(e) NA_character_),
       libtorch = .torch_build_id(home))
}
.torch_build_now <- function() .torch_now()$libtorch

.reinstall_hint <- "Reinstall lumos from source, the way it was installed, to build the engine for the installed torch."

# Decide and load. Returns list(loaded, built, mismatch, reason, built_with, installed). `ns`: where the C_lumos_*
# objects are (the namespace). Never fails: any error becomes the reason.
.engine_load <- function(libname, pkgname, ns) {
  info <- .Call(C_lumos_build_info)
  now <- .torch_now()
  st <- list(loaded = FALSE, built = identical(info[["engine"]], "1"), mismatch = FALSE, reason = "",
    built_with = c(torch = info[["torch"]], libtorch = info[["libtorch"]]),
    installed = c(torch = now$torch, libtorch = now$libtorch), path = NA_character_)
  no <- function(...) {
    st$reason <- paste0(...)
    st
  }
  if (!st$built) {
    return(no("lumos was installed without its C++ engine (", info[["why"]], "). The R engine is used for fits; the ",
      "function transforms, lumos_tape() and t_betainc(), t_gammainc(), t_stdtr() are not available. To get the engine: ",
      "install torch, run torch::install_torch(), then reinstall lumos from source."))
  }
  if (identical(Sys.getenv("LUMOS_NO_AD"), "1")) {
    return(no("LUMOS_NO_AD=1 is set, so the C++ engine of lumos is not loaded"))
  }
  same <- !is.na(now$torch) && !is.na(now$libtorch) && identical(now$torch, info[["torch"]]) &&
    identical(now$libtorch, info[["libtorch"]])
  if (!same) {
    st$mismatch <- TRUE
    return(no(sprintf(paste0("the C++ engine of lumos was built against torch %s (libtorch %s), but torch %s ",
      "(libtorch %s) is installed, so the engine is not loaded and the R engine is used. "),
      info[["torch"]], info[["libtorch"]], now$torch, now$libtorch), .reinstall_hint))
  }
  if (utils::compareVersion(now$torch, .torch_tested) > 0L && !identical(Sys.getenv("LUMOS_UNTESTED_TORCH"), "1")) {
    st$mismatch <- TRUE
    return(no(sprintf(paste0("the installed torch %s is newer than torch %s, the newest version the C++ engine of lumos was ",
      "tested with. The engine uses parts of torch that can change between versions, so it is not loaded and the R engine ",
      "is used. Set LUMOS_UNTESTED_TORCH=1 before loading lumos to use the engine anyway."), now$torch, .torch_tested)))
  }
  arch <- .Platform$r_arch
  libs <- file.path(libname, pkgname, "libs")
  dirs <- c(if (nzchar(arch)) file.path(libs, arch), libs,
            file.path(libname, pkgname, "src"))            # the last: a source tree loaded by pkgload
  path <- file.path(dirs, paste0("lumos_engine", .Platform$dynlib.ext))
  path <- path[file.exists(path)][1L]
  if (is.na(path)) {
    st$mismatch <- TRUE
    return(no("the library of the C++ engine (lumos_engine", .Platform$dynlib.ext, ") is missing from the installed lumos. ",
      .reinstall_hint))
  }
  path <- normalizePath(path)
  st$path <- path
  # An engine that this session already loaded is used again: loading the file a second time would unload the first
  # copy, and tapes and engines made with it are still alive.
  dll <- NULL
  for (d in getLoadedDLLs()) {
    if (identical(d[["name"]], "lumos_engine") && identical(normalizePath(d[["path"]], mustWork = FALSE), path)) dll <- d
  }
  if (is.null(dll)) {
    dll <- tryCatch(dyn.load(path), error = function(e) conditionMessage(e))
    if (is.character(dll)) {
      st$mismatch <- TRUE
      return(no("the C++ engine of lumos could not be loaded with the installed torch (", dll, "). ", .reinstall_hint))
    }
  }
  why <- tryCatch(.Call(getNativeSymbolInfo("lumos_engine_init", dll)), error = function(e) conditionMessage(e))
  if (!identical(why, "")) {
    st$mismatch <- TRUE
    return(no("the C++ engine of lumos does not agree with the installed torch ", now$torch, " (libtorch ", now$libtorch,
      "): ", why, ". It is not used. ", .reinstall_hint))
  }
  routines <- getDLLRegisteredRoutines(dll)[[".Call"]]
  # The address of each routine is bound, not its NativeSymbolInfo: .Call() takes it and still checks the number of
  # arguments (it is a registered routine). R CMD check reads the `dll` of a NativeSymbolInfo and reports a routine of
  # a library that is not named after the package as a call into another package; lumos_engine is lumos's own.
  for (nm in setdiff(names(routines), "lumos_engine_init")) assign(paste0("C_", nm), routines[[nm]]$address, envir = ns)
  st$loaded <- TRUE
  st
}

.onLoad <- function(libname, pkgname) {
  ns <- parent.env(environment())
  st <- tryCatch(.engine_load(libname, pkgname, ns), error = function(e) {
    list(loaded = FALSE, built = NA, mismatch = TRUE, built_with = c(torch = NA_character_, libtorch = NA_character_),
      installed = c(torch = NA_character_, libtorch = NA_character_), path = NA_character_,
      reason = paste0("the C++ engine of lumos could not be loaded: ", conditionMessage(e)))
  })
  for (nm in names(st)) assign(nm, st[[nm]], envir = .lumos_engine)
  # the stand-ins of the entry points stop with this sentence
  if (!st$loaded) try(.Call(C_lumos_stub_reason, st$reason), silent = TRUE)
  invisible()
}

.onAttach <- function(libname, pkgname) {
  if (!isTRUE(.lumos_engine$loaded)) packageStartupMessage("lumos: ", .lumos_engine$reason)
}
