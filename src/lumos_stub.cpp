// Stub build of lumos (no libtorch found at install time, or LUMOS_NO_AD=1):
// registers the same entry points; lumos_torch_build() returns "" so that
// lumos_ad_available() is FALSE and the transforms stop with an explanation.
#ifndef R_NO_REMAP
#define R_NO_REMAP
#endif
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

extern "C" {

static SEXP lumos_unavailable() {
  Rf_error("lumos: lumos was installed without the function transforms; install torch, run "
           "torch::install_torch(), then reinstall lumos from source");
  return R_NilValue;
}
SEXP lumos_torch_build() { return Rf_mkString(""); }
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
SEXP lumos_tape_is_dyn(SEXP) { return lumos_unavailable(); }

SEXP lumos_sobol_(SEXP, SEXP, SEXP, SEXP);       // lumos_sobol.cpp (plain C++, both builds)
SEXP lumos_halton_(SEXP, SEXP);
SEXP lumos_index_select(SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_gather(SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_betainc(SEXP, SEXP, SEXP) { return lumos_unavailable(); }
SEXP lumos_gammainc(SEXP, SEXP, SEXP) { return lumos_unavailable(); }

SEXP lumos_ptr_live(SEXP) { return Rf_ScalarLogical(0); }
SEXP lumos_ptr_key(SEXP) { return Rf_mkString(""); }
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
    {"lumos_betainc", (DL_FUNC)&lumos_betainc, 3},
    {"lumos_gammainc", (DL_FUNC)&lumos_gammainc, 3},
    {NULL, NULL, 0}};

void R_init_lumos(DllInfo* dll) {
  R_registerRoutines(dll, NULL, call_methods, NULL, NULL);
  R_useDynamicSymbols(dll, FALSE);
}
}
