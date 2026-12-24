// lumos.so: the part of lumos that needs no libtorch. R loads it with the package (useDynLib), whatever torch is
// installed. It registers every entry point of the package:
//   - the ones written in plain C++ (Sobol and Halton points), which are complete here;
//   - what ./configure recorded about the build (lumos_build_info);
//   - for every entry point of the C++ engine, a stand-in that stops with the reason why the engine is not there.
// The engine itself is a second library, lumos_engine.so, built when ./configure finds libtorch. R/zzz.R loads it
// only after it has compared the torch that is installed with the one the engine was built against, and then
// points the entry points at it. So a torch that does not match never has lumos's code run against it: the
// stand-ins below stay in place and say why.
#ifndef R_NO_REMAP
#define R_NO_REMAP
#endif
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

#include <cstdio>

#include "lumos_build.h"  // written by ./configure

extern "C" {

// why the engine is not in use; R/zzz.R replaces it with what it found when the package was loaded
static char g_reason[1024] =
    "the C++ engine of lumos is not loaded; install torch, run torch::install_torch(), then reinstall lumos from "
    "source";
static SEXP lumos_unavailable() {
  Rf_error("lumos: %s", g_reason);
  return R_NilValue;
}
SEXP lumos_stub_reason(SEXP why) {
  if (TYPEOF(why) == STRSXP && Rf_length(why) == 1 && STRING_ELT(why, 0) != NA_STRING) {
    std::snprintf(g_reason, sizeof(g_reason), "%s", CHAR(STRING_ELT(why, 0)));
  }
  return R_NilValue;
}
// the libtorch the engine was built against; "" when no engine was built
SEXP lumos_torch_build() { return Rf_mkString(LUMOS_HAS_ENGINE ? LUMOS_BUILD_LIBTORCH : ""); }
// what ./configure recorded: engine ("1" or "0"), libtorch and torch (the versions the engine was built against),
// why (the reason no engine was built)
SEXP lumos_build_info() {
  SEXP out = PROTECT(Rf_allocVector(STRSXP, 4));
  SEXP nm = PROTECT(Rf_allocVector(STRSXP, 4));
  SET_STRING_ELT(out, 0, Rf_mkChar(LUMOS_HAS_ENGINE ? "1" : "0"));
  SET_STRING_ELT(out, 1, Rf_mkChar(LUMOS_BUILD_LIBTORCH));
  SET_STRING_ELT(out, 2, Rf_mkChar(LUMOS_BUILD_TORCH_R));
  SET_STRING_ELT(out, 3, Rf_mkChar(LUMOS_BUILD_WHY));
  SET_STRING_ELT(nm, 0, Rf_mkChar("engine"));
  SET_STRING_ELT(nm, 1, Rf_mkChar("libtorch"));
  SET_STRING_ELT(nm, 2, Rf_mkChar("torch"));
  SET_STRING_ELT(nm, 3, Rf_mkChar("why"));
  Rf_setAttrib(out, R_NamesSymbol, nm);
  UNPROTECT(2);
  return out;
}
SEXP lumos_fwad_enter() { return lumos_unavailable(); }
SEXP lumos_fwad_exit(SEXP) { return lumos_unavailable(); }
SEXP lumos_fwd_grad_enabled() { return lumos_unavailable(); }
SEXP lumos_set_fwd_grad_enabled(SEXP) { return lumos_unavailable(); }
SEXP lumos_push(SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_pop() { return lumos_unavailable(); }
SEXP lumos_depth() { return lumos_unavailable(); }
SEXP lumos_wrap(SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_unwrap(SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_make_dual(SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_unpack_dual(SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_autograd_grad(SEXP, SEXP, SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_add_batch_dim(SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_remove_batch_dim(SEXP, SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_tape_begin(SEXP) { return lumos_unavailable(); }
SEXP lumos_tape_end(SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_tape_run(SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_tape_seen(SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_special_max_steps(SEXP) { return lumos_unavailable(); }
SEXP lumos_threads_settable() { return lumos_unavailable(); }
SEXP lumos_tape_info(SEXP) { return lumos_unavailable(); }
SEXP lumos_tape_scope_info(SEXP, SEXP) { return lumos_unavailable(); }
// asked by the densities for every tensor they get: without the engine nothing is being recorded
SEXP lumos_tape_is_dyn(SEXP) { return Rf_ScalarInteger(0); }

SEXP lumos_sobol_(SEXP, SEXP, SEXP, SEXP);       // lumos_sobol.cpp (plain C++)
SEXP lumos_halton_(SEXP, SEXP);
SEXP lumos_index_select(SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_gather(SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_betainc(SEXP, SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_gammainc(SEXP, SEXP, SEXP) { return lumos_unavailable(); }

// Plain R, the same as in the engine (lumos_func.cpp): the R engine and lumos_save() need them too.
// TRUE for an external pointer that still points somewhere (after readRDS() it does not)
SEXP lumos_ptr_live(SEXP x) { return Rf_ScalarLogical(TYPEOF(x) == EXTPTRSXP && R_ExternalPtrAddr(x) != nullptr); }
// the address as text: the same R object gives the same key while it is alive
SEXP lumos_ptr_key(SEXP x) {
  char buf[40];
  std::snprintf(buf, sizeof(buf), "%p", TYPEOF(x) == EXTPTRSXP ? R_ExternalPtrAddr(x) : nullptr);
  return Rf_mkString(buf);
}
SEXP lumos_um_new(SEXP, SEXP, SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_um_eval(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_um_eval_batch(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_um_new_data(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_um_learned(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_um_clone(SEXP) { return lumos_unavailable(); }
SEXP lumos_um_rows_why(SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_um_sparse_hess(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_cvi_tri_fwd(SEXP, SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_cvi_tri_bwd(SEXP, SEXP, SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_cvi_batch(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP) { return lumos_unavailable(); }

static const R_CallMethodDef call_methods[] = {
    {"lumos_ptr_live", (DL_FUNC)&lumos_ptr_live, 1},
    {"lumos_ptr_key", (DL_FUNC)&lumos_ptr_key, 1},
    {"lumos_um_new", (DL_FUNC)&lumos_um_new, 5},
    {"lumos_um_eval", (DL_FUNC)&lumos_um_eval, 6},
    {"lumos_um_eval_batch", (DL_FUNC)&lumos_um_eval_batch, 6},
    {"lumos_um_new_data", (DL_FUNC)&lumos_um_new_data, 11},
    {"lumos_um_clone", (DL_FUNC)&lumos_um_clone, 1},
    {"lumos_um_learned", (DL_FUNC)&lumos_um_learned, 6},
    {"lumos_um_rows_why", (DL_FUNC)&lumos_um_rows_why, 2},
    {"lumos_um_sparse_hess", (DL_FUNC)&lumos_um_sparse_hess, 8},
    {"lumos_cvi_tri_fwd", (DL_FUNC)&lumos_cvi_tri_fwd, 4},
    {"lumos_cvi_tri_bwd", (DL_FUNC)&lumos_cvi_tri_bwd, 5},
    {"lumos_cvi_batch", (DL_FUNC)&lumos_cvi_batch, 14},
    {"lumos_fwad_enter", (DL_FUNC)&lumos_fwad_enter, 0},
    {"lumos_fwad_exit", (DL_FUNC)&lumos_fwad_exit, 1},
    {"lumos_fwd_grad_enabled", (DL_FUNC)&lumos_fwd_grad_enabled, 0},
    {"lumos_set_fwd_grad_enabled", (DL_FUNC)&lumos_set_fwd_grad_enabled, 1},
    {"lumos_push", (DL_FUNC)&lumos_push, 3},
    {"lumos_pop", (DL_FUNC)&lumos_pop, 0},
    {"lumos_depth", (DL_FUNC)&lumos_depth, 0},
    {"lumos_wrap", (DL_FUNC)&lumos_wrap, 2},
    {"lumos_unwrap", (DL_FUNC)&lumos_unwrap, 2},
    {"lumos_make_dual", (DL_FUNC)&lumos_make_dual, 3},
    {"lumos_unpack_dual", (DL_FUNC)&lumos_unpack_dual, 2},
    {"lumos_autograd_grad", (DL_FUNC)&lumos_autograd_grad, 5},
    {"lumos_torch_build", (DL_FUNC)&lumos_torch_build, 0},
    {"lumos_build_info", (DL_FUNC)&lumos_build_info, 0},
    {"lumos_stub_reason", (DL_FUNC)&lumos_stub_reason, 1},
    {"lumos_add_batch_dim", (DL_FUNC)&lumos_add_batch_dim, 3},
    {"lumos_remove_batch_dim", (DL_FUNC)&lumos_remove_batch_dim, 4},
    {"lumos_tape_begin", (DL_FUNC)&lumos_tape_begin, 1},
    {"lumos_tape_end", (DL_FUNC)&lumos_tape_end, 2},
    {"lumos_tape_run", (DL_FUNC)&lumos_tape_run, 3},
    {"lumos_tape_seen", (DL_FUNC)&lumos_tape_seen, 3},
    {"lumos_special_max_steps", (DL_FUNC)&lumos_special_max_steps, 1},
    {"lumos_threads_settable", (DL_FUNC)&lumos_threads_settable, 0},
    {"lumos_tape_info", (DL_FUNC)&lumos_tape_info, 1},
    {"lumos_tape_scope_info", (DL_FUNC)&lumos_tape_scope_info, 2},
    {"lumos_tape_is_dyn", (DL_FUNC)&lumos_tape_is_dyn, 1},
    {"lumos_sobol_", (DL_FUNC)&lumos_sobol_, 4},
    {"lumos_halton_", (DL_FUNC)&lumos_halton_, 2},
    {"lumos_index_select", (DL_FUNC)&lumos_index_select, 3},
    {"lumos_gather", (DL_FUNC)&lumos_gather, 3},
    {"lumos_betainc", (DL_FUNC)&lumos_betainc, 4},
    {"lumos_gammainc", (DL_FUNC)&lumos_gammainc, 3},
    {NULL, NULL, 0}};

void R_init_lumos(DllInfo* dll) {
  R_registerRoutines(dll, NULL, call_methods, NULL, NULL);
  R_useDynamicSymbols(dll, FALSE);
}
}
