#!/bin/sh
# Builds lumos without its C++ engine, installs it into a library of its own and runs the whole test suite against
# that installation. This is the build that Windows and a machine without libtorch get.
#
#   tools/check-no-engine.sh [work directory]
#
# LUMOS_NO_AD=1 at install time is what leaves the engine out (see ./configure). The work directory (default: a new
# temporary one) receives a copy of the sources, the library `lib` and the logs `install.log` and `tests.log`.
# The packages that lumos needs (torch, Rcpp, R6, testthat) are taken from the library paths of the calling R.
# The exit status is 0 when the installation has no engine, no test fails and none ends in an error.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
work=${1:-$(mktemp -d "${TMPDIR:-/tmp}/lumos-no-engine.XXXXXX")}
mkdir -p "$work/lib"
work=$(cd "$work" && pwd)
rm -rf "$work/lumos"
mkdir "$work/lumos"
(cd "$here" && tar -cf - --exclude .git --exclude 'src/*.o' --exclude 'src/*.so' --exclude 'src/*.dll' \
  --exclude src/Makevars --exclude src/Makevars.win --exclude src/lumos_build.h .) | (cd "$work/lumos" && tar -xf -)

echo "installing without the engine into $work/lib (log: $work/install.log)"
LUMOS_NO_AD=1 R CMD INSTALL --no-multiarch -l "$work/lib" "$work/lumos" > "$work/install.log" 2>&1 || {
  tail -n 30 "$work/install.log"; echo "the installation failed"; exit 1; }

cat > "$work/run.R" <<'REOF'
args <- commandArgs(trailingOnly = TRUE)
lib <- args[1]; src <- args[2]
.libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages({library(testthat); library(lumos, lib.loc = lib)})
print(lumos_sitrep())
stopifnot(!lumos_ad_available(), !lumos_sitrep()$engine_built,
  !file.exists(file.path(lib, "lumos", "libs", paste0("lumos_engine", .Platform$dynlib.ext))))
res <- as.data.frame(testthat::test_dir(file.path(src, "tests", "testthat"), package = "lumos", load_package = "installed",
  reporter = testthat::ProgressReporter$new(show_praise = FALSE), stop_on_failure = FALSE, stop_on_warning = FALSE))
cat(sprintf("\nNO-ENGINE SUMMARY: PASS=%d FAIL=%d ERROR=%d WARN=%d SKIP=%d files=%d\n", sum(res$passed), sum(res$failed),
  sum(res$error), sum(res$warning), sum(res$skipped), length(unique(res$file))))
quit(status = if (sum(res$failed) + sum(res$error) > 0) 1L else 0L)
REOF
echo "running the tests (log: $work/tests.log)"
status=0
NOT_CRAN=true R_LIBS="$work/lib${R_LIBS:+:$R_LIBS}" Rscript "$work/run.R" "$work/lib" "$work/lumos" > "$work/tests.log" 2>&1 || status=$?
grep -a "NO-ENGINE SUMMARY" "$work/tests.log" || tail -n 30 "$work/tests.log"
exit $status
