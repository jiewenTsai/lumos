# How lumos decides to use its C++ engine (R/zzz.R), and what it says when it does not.
# The engine is a second shared library, loaded only when the installed torch is the one it was built against.

test_that("lumos_sitrep() reports the build, the installed torch and the state of the engine", {
  s <- lumos_sitrep()
  expect_s3_class(s, "lumos_sitrep")
  expect_identical(s$engine, lumos_ad_available())
  expect_identical(unname(s$installed[["torch"]]), as.character(utils::packageVersion("torch")))
  expect_true(all(c("torch", "libtorch") %in% names(s$built_with)))
  out <- capture.output(print(s))
  expect_match(out[1], "^lumos ")
  if (s$engine) {
    expect_identical(s$reason, "")
    expect_identical(s$built_with, s$installed)
    expect_identical(lumos_torch_build(), unname(s$installed[["libtorch"]]))
    expect_true(any(grepl("C\\+\\+ engine: +loaded", out)))
  } else {
    expect_true(nzchar(s$reason))
    expect_true(any(grepl(substr(s$reason, 1, 30), out, fixed = TRUE)))
  }
})

test_that("an engine built against another torch is not loaded, and the reason names both versions", {
  skip_if_not(isTRUE(lumos:::.lumos_engine$built), "this lumos was installed without its C++ engine")
  now <- lumos:::.torch_now()
  before <- lumos_ad_available()
  ns <- asNamespace("lumos")
  # nothing is loaded or changed by a refusal, so the decision can be asked again with other answers for "installed"
  local_mocked_bindings(.torch_now = function() list(home = now$home, torch = "0.99.0", libtorch = now$libtorch), .package = "lumos")
  st <- lumos:::.engine_load(dirname(system.file(package = "lumos")), "lumos", new.env())
  expect_false(st$loaded)
  expect_true(st$mismatch)
  expect_match(st$reason, "was built against torch ", fixed = TRUE)
  expect_match(st$reason, "but torch 0.99.0 ", fixed = TRUE)
  expect_match(st$reason, "Reinstall lumos from source", fixed = TRUE)
  local_mocked_bindings(.torch_now = function() list(home = now$home, torch = now$torch, libtorch = "9.9.9"), .package = "lumos")
  st <- lumos:::.engine_load(dirname(system.file(package = "lumos")), "lumos", new.env())
  expect_false(st$loaded)
  expect_match(st$reason, "(libtorch 9.9.9) is installed", fixed = TRUE)
  expect_identical(lumos_ad_available(), before)
})

test_that("with a torch newer than the tested one the engine stays off unless LUMOS_UNTESTED_TORCH=1", {
  skip_if_not(lumos_ad_available())
  old <- Sys.getenv("LUMOS_UNTESTED_TORCH", unset = NA)
  on.exit(if (is.na(old)) Sys.unsetenv("LUMOS_UNTESTED_TORCH") else Sys.setenv(LUMOS_UNTESTED_TORCH = old), add = TRUE)
  local_mocked_bindings(.torch_tested = "0.1.0", .package = "lumos")
  libs <- dirname(system.file(package = "lumos"))
  Sys.unsetenv("LUMOS_UNTESTED_TORCH")
  st <- lumos:::.engine_load(libs, "lumos", new.env())
  expect_false(st$loaded)
  expect_true(st$mismatch)
  expect_match(st$reason, "is newer than torch 0.1.0", fixed = TRUE)
  expect_match(st$reason, "LUMOS_UNTESTED_TORCH=1", fixed = TRUE)
  Sys.setenv(LUMOS_UNTESTED_TORCH = "1")
  expect_true(lumos:::.engine_load(libs, "lumos", new.env())$loaded)
})

test_that("LUMOS_NO_AD=1 at load time keeps the engine out", {
  skip_if_not(isTRUE(lumos:::.lumos_engine$built), "this lumos was installed without its C++ engine")
  old <- Sys.getenv("LUMOS_NO_AD", unset = NA)
  Sys.setenv(LUMOS_NO_AD = "1")
  on.exit(if (is.na(old)) Sys.unsetenv("LUMOS_NO_AD") else Sys.setenv(LUMOS_NO_AD = old), add = TRUE)
  st <- lumos:::.engine_load(dirname(system.file(package = "lumos")), "lumos", new.env())
  expect_false(st$loaded)
  expect_false(st$mismatch)
  expect_match(st$reason, "LUMOS_NO_AD=1 is set", fixed = TRUE)
})

test_that("the self check of the engine passes against the loaded libtorch, and can be repeated", {
  skip_if_not(lumos_ad_available())
  dll <- getLoadedDLLs()[["lumos_engine"]]
  expect_false(is.null(dll))
  th <- torch::torch_get_num_threads()
  expect_identical(.Call(getNativeSymbolInfo("lumos_engine_init", dll)), "")
  expect_identical(torch::torch_get_num_threads(), th)
  # the transforms still work after it (it pushes and pops its own levels)
  x <- torch::torch_tensor(c(0.5, 2), dtype = torch::torch_float64())
  expect_equal(as.numeric(lumos_grad(function(v) (v^3)$sum())(x)), 3 * c(0.5, 2)^2)
})

# What a session without the engine sees. In a build with the engine this is a second R process with LUMOS_NO_AD=1;
# in a build without it (LUMOS_NO_AD=1 at install time, or no libtorch), the process is like this one.
no_engine_script <- '
suppressPackageStartupMessages(library(lumos))
tt <- function(x) torch::torch_tensor(x, dtype = torch::torch_float64())
say <- function(label, expr) {
  r <- tryCatch({force(expr); "no error"}, error = function(e) conditionMessage(e), warning = function(w) paste("WARNING", conditionMessage(w)))
  cat(label, "=>", gsub("\\n", " ", r), "\\n")
}
cat("available =>", lumos_ad_available(), "\\n")
cat("build =>", lumos_torch_build(), "\\n")
x <- tt(c(0.5, 2))
f <- function(v) (v^2)$sum()
say("lumos_grad", lumos_grad(f)(x))
say("lumos_grad_and_value", lumos_grad_and_value(f)(x))
say("lumos_jvp", lumos_jvp(f, x, x))
say("lumos_vjp", lumos_vjp(f, x))
say("lumos_vmap", lumos_vmap(function(v) v * 2)(x))
say("lumos_jacrev", lumos_jacrev(f)(x))
say("lumos_jacfwd", lumos_jacfwd(f)(x))
say("lumos_hessian", lumos_hessian(f)(x))
say("lumos_tape", lumos_tape(f, list(x)))
say("t_betainc", t_betainc(2, 3, 0.4))
say("t_gammainc", t_gammainc(2, 0.4))
say("t_gammaincc", t_gammaincc(2, 0.4))
say("t_stdtr", t_stdtr(5, 0.4))
say("lumos_index_select", lumos_index_select(x, 1L, 2L))
say("lumos_gather", lumos_gather(x, 1L, 2L))
say("sobol", stopifnot(all(dim(lumos_sobol(8, 3)) == c(8L, 3L))))
say("halton", stopifnot(all(dim(lumos_halton(8, 3)) == c(8L, 3L))))
say("t_ndtr", stopifnot(abs(as.numeric(t_ndtr(tt(0.3))) - pnorm(0.3)) < 1e-15))
set.seed(3); N <- 150L; J <- 4L; a <- exp(rnorm(J, 0, 0.3)); b <- rnorm(J); th <- rnorm(N)
y <- matrix(as.numeric(runif(N * J) < plogis(outer(th, a) - matrix(b, N, J, byrow = TRUE))), N, J)
model <- function() list(d = 1L, points = 7L, par = list(la = tt(rep(0, J)), b = tt(rep(0, J))), data = list(y = tt(y)),
  lj = function(par, u, dat) {
    eta <- par$la$exp() * u - par$b
    (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
  })
say("fit cpp", lumos_fit(lumos_setup(model(), backend = "cpp"), se = FALSE, threads = 1L))
fa <- NULL
say("fit auto", fa <- lumos_fit(lumos_setup(model(), backend = "auto"), se = FALSE, threads = 1L))
cat("fit auto backend =>", fa$backend, "| why =>", fa$backend_why, "\\n")
fr <- NULL
say("fit r", fr <- lumos_fit(lumos_setup(model(), backend = "r"), se = FALSE, threads = 1L))
cat("fits agree =>", isTRUE(all.equal(fa$value, fr$value, tolerance = 1e-10)), "\\n")
cat("done\\n")
'
check_no_engine <- function(out) {
  val <- function(label) sub(paste0("^", label, " => ?"), "", grep(paste0("^", label, " =>"), out, value = TRUE))
  expect_true(any(grepl("^done", out)), info = paste(out, collapse = "\n"))
  expect_identical(trimws(val("available")), "FALSE")
  # everything that needs the engine stops with a sentence that starts "lumos:" and gives the reason
  for (nm in c("lumos_grad", "lumos_grad_and_value", "lumos_jvp", "lumos_vjp", "lumos_vmap", "lumos_jacrev", "lumos_jacfwd",
    "lumos_hessian", "lumos_tape", "t_betainc", "t_gammainc", "t_gammaincc", "t_stdtr", "lumos_index_select", "lumos_gather")) {
    expect_match(val(nm), "^lumos: .*(C\\+\\+ engine|LUMOS_NO_AD)", info = nm)
  }
  # what does not need it works
  for (nm in c("sobol", "halton", "t_ndtr", "fit auto", "fit r")) expect_identical(trimws(val(nm)), "no error", info = nm)
  expect_match(val("fit cpp"), "^lumos: backend = \"cpp\" was asked for and cannot be used: ")
  expect_match(val("fit auto backend"), "^r \\| why => .+")
  expect_identical(trimws(val("fits agree")), "TRUE")
}

test_that("without the engine every entry point stops with the reason, and fits run on the R engine", {
  skip_if_not(nzchar(system.file(package = "lumos")), "lumos is not installed (a second R process must load it)")
  f <- tempfile(fileext = ".R")
  writeLines(no_engine_script, f)
  out <- suppressWarnings(system2(file.path(R.home("bin"), "Rscript"), shQuote(f), stdout = TRUE, stderr = TRUE,
    env = c("LUMOS_NO_AD=1", paste0("R_LIBS=", paste(.libPaths(), collapse = .Platform$path.sep)))))
  check_no_engine(out)
  why <- sub(".*why => ", "", grep("^fit auto backend", out, value = TRUE))
  if (isTRUE(lumos:::.lumos_engine$built)) expect_match(why, "LUMOS_NO_AD=1 is set") else expect_match(why, "installed without its C\\+\\+ engine")
})
