// lumos entry points of the C++ engine for R (.Call). Converts R torch tensors to lantern raw
// pointers and calls the libtorch side in lumos_core.cpp.
//
// This file is part of lumos_engine.so, which R/zzz.R loads after it has checked the installed torch; the entry
// points registered here then replace the stand-ins of lumos.so (lumos_stub.cpp). This file includes R torch's
// own header (torch.h: lantern's types and Rcpp) and no libtorch header.
#define TORCH_IMPL
#define IMPORT_TORCH
#include <torch.h>

#include <R_ext/Rdynload.h>

#include <string>
#include <vector>

int64_t core_fwad_enter();
void core_fwad_exit(int64_t idx);
bool core_fwd_grad_enabled();
void core_set_fwd_grad_enabled(bool on);
int64_t core_push(int type, int64_t batch, int randomness);
void core_pop();
int core_depth();
void* core_add_batch_dim(void* t, int64_t bdim, int64_t level);
void* core_remove_batch_dim(void* t, int64_t level, int64_t batch_size, int64_t out_dim);
void* core_wrap(void* t, int64_t level);
void* core_unwrap(void* t, int64_t level);
void* core_make_dual(void* primal, void* tangent, int64_t fwad_level);
std::vector<void*> core_unpack_dual(void* dual, int64_t fwad_level);
std::vector<void*> core_grad(const std::vector<void*>& outs, const std::vector<void*>& ins,
                             const std::vector<void*>& gos, bool retain_graph, bool create_graph);
void* core_tape_begin(const std::vector<void*>& inputs);
std::string core_tape_end(void* h, const std::vector<void*>& outputs);
std::vector<void*> core_tape_run(void* h, const std::vector<void*>& inputs, bool guard, bool* unseen);
bool core_tape_seen(void* h, const std::vector<void*>& inputs, bool mark);
void core_tape_free(void* h);
int core_tape_is_dyn(void* x);
std::vector<double> core_tape_info(void* h);
std::vector<double> core_tape_scope_info(void* h, int hoist_mask);
std::vector<std::string> core_tape_ops(void* h);
void* core_um_new(void* extra, const std::vector<std::vector<void*>>& one, const std::vector<std::vector<void*>>& all,
                  const std::vector<void*>& nodes, const std::vector<void*>& logw);
void* core_um_new_data(void* extra, const std::vector<void*>& tapes, const std::vector<void*>& data, int64_t n_unit,
                       int64_t chunk, void* z, void* logw, void* wm, void* shift, double shift_scale, int64_t n_class);
void core_um_free(void* h);
void* core_um_clone(void* h);
void core_pool_shutdown();
void* core_index_select(void* x, int64_t dim, void* idx);
void* core_gather(void* x, int64_t dim, void* idx);
void* core_betainc(void* a, void* b, void* x, bool upper);
void* core_gammainc(void* a, void* x, bool upper);
std::string core_special_take_warning();
int core_special_max_steps(int n);
int core_threads_settable();
std::string core_self_check();
std::string core_special_register();
void core_special_unregister();
std::vector<void*> core_um_learned(void* h, void* p, void* m, void* s, int with_grad, int threads);
std::vector<void*> core_um_eval(void* h, int mode, void* p, void* psi, void* m, int threads);
std::vector<std::vector<void*>> core_um_eval_batch(const std::vector<void*>& hs, int mode,
                                                   const std::vector<void*>& ps, const std::vector<void*>& psis,
                                                   const std::vector<void*>& ms, int threads);
std::vector<std::string> core_um_rows_why(void* h, int ip);
std::vector<std::string> core_um_take_msgs();
void core_cvi_tri_fwd(const int* col_ptr, const int* row_idx, const double* L_val,
                      const double* Z, double* delta, int q, int S);
void core_cvi_tri_bwd(const int* col_ptr, const int* row_idx, const double* L_val,
                      const double* delta, const double* G_psi, double* gL, int q, int S, int nnz);
struct CviBatchOut {
  double f_mean = 0.0;
  std::vector<double> gp_mean;
  std::vector<double> gmu_mean;
  std::vector<double> H_mean;
  int n_ok = 0;
};
struct UmSparseHessOut {
  double f = 0.0;
  std::vector<double> g_psi;
  std::vector<double> H_nz;
  int n_colors = 0;
  int verified = 0;
  int used_cpr = 0;
};
UmSparseHessOut core_um_sparse_hess(void* h, void* p_, void* psi_, const int* sparse_i, const int* sparse_j,
                                    int M_nz, int fixed, int verify, int threads);
CviBatchOut core_cvi_batch(const std::vector<void*>& hs, const double* p_data, int P,
                           const double* mu_perm, const int* col_ptr, const int* row_idx, const double* L_val,
                           const int* perm, const int* inv_perm, const double* Z, int q, int S,
                           int want_H, int rflag, const int* sparse_i, const int* sparse_j, int M_nz, int threads);

// t_betainc() and t_gammainc() give NaN where their series or continued fraction did not converge: say so. Called at
// the end of every entry point, since the operators also run inside tapes and the unit marginal engine. The message
// is copied to a buffer first: with options(warn = 2) Rf_warning() does not return.
static void lumos_special_warn() {
  char buf[400];
  {
    std::string w = core_special_take_warning();
    if (w.empty()) return;
    std::snprintf(buf, sizeof(buf), "%s", w.c_str());
  }
  Rf_warning("lumos: %s", buf);
}

// C++ exceptions become R errors after the C++ frames have unwound.
#define LUMOS_BEGIN \
  std::string err;  \
  try {
#define LUMOS_END                                   \
  }                                                 \
  catch (const std::exception& e) {                 \
    err = e.what();                                 \
  }                                                 \
  catch (...) {                                     \
    err = "unknown C++ exception";                  \
  }                                                 \
  if (!err.empty()) {                               \
    size_t cut = err.find("\nException raised");    \
    if (cut != std::string::npos) err.resize(cut);  \
    Rf_error("lumos: %s", err.c_str());             \
  }                                                 \
  lumos_special_warn();

static void* raw(SEXP x, std::vector<XPtrTorchTensor>& keep) {
  keep.emplace_back(x);
  return keep.back().get();
}

extern "C" {

SEXP lumos_fwad_enter() {
  double v = 0;
  LUMOS_BEGIN v = (double)core_fwad_enter(); LUMOS_END
  return Rf_ScalarReal(v);
}
SEXP lumos_fwad_exit(SEXP level) {
  LUMOS_BEGIN core_fwad_exit((int64_t)Rf_asReal(level)); LUMOS_END
  return R_NilValue;
}
SEXP lumos_fwd_grad_enabled() {
  int v = 0;
  LUMOS_BEGIN v = core_fwd_grad_enabled(); LUMOS_END
  return Rf_ScalarLogical(v);
}
SEXP lumos_set_fwd_grad_enabled(SEXP on) {
  LUMOS_BEGIN core_set_fwd_grad_enabled(Rf_asLogical(on)); LUMOS_END
  return R_NilValue;
}
SEXP lumos_push(SEXP type, SEXP batch, SEXP randomness) {
  int64_t lv = 0;
  LUMOS_BEGIN lv = core_push(Rf_asInteger(type), (int64_t)Rf_asInteger(batch), Rf_asInteger(randomness)); LUMOS_END
  return Rf_ScalarInteger((int)lv);
}
SEXP lumos_pop() {
  LUMOS_BEGIN core_pop(); LUMOS_END
  return R_NilValue;
}
SEXP lumos_depth() {
  int n = 0;
  LUMOS_BEGIN n = core_depth(); LUMOS_END
  return Rf_ScalarInteger(n);
}
// index counted from 1, never read in R (lumos_special.cpp); dim counted from 0 here
SEXP lumos_index_select(SEXP x, SEXP dim, SEXP idx) {
  void* r = nullptr;
  LUMOS_BEGIN std::vector<XPtrTorchTensor> k;
  r = core_index_select(raw(x, k), (int64_t)Rf_asInteger(dim), raw(idx, k)); LUMOS_END
  return XPtrTorchTensor(r);
}
SEXP lumos_gather(SEXP x, SEXP dim, SEXP idx) {
  void* r = nullptr;
  LUMOS_BEGIN std::vector<XPtrTorchTensor> k;
  r = core_gather(raw(x, k), (int64_t)Rf_asInteger(dim), raw(idx, k)); LUMOS_END
  return XPtrTorchTensor(r);
}
SEXP lumos_betainc(SEXP a, SEXP b, SEXP x, SEXP upper) {
  void* r = nullptr;
  LUMOS_BEGIN std::vector<XPtrTorchTensor> k; r = core_betainc(raw(a, k), raw(b, k), raw(x, k), Rf_asLogical(upper) == 1); LUMOS_END
  return XPtrTorchTensor(r);
}
SEXP lumos_gammainc(SEXP a, SEXP x, SEXP upper) {
  void* r = nullptr;
  LUMOS_BEGIN std::vector<XPtrTorchTensor> k; r = core_gammainc(raw(a, k), raw(x, k), Rf_asLogical(upper) == 1); LUMOS_END
  return XPtrTorchTensor(r);
}
SEXP lumos_wrap(SEXP x, SEXP level) {
  void* r = nullptr;
  LUMOS_BEGIN std::vector<XPtrTorchTensor> k; r = core_wrap(raw(x, k), (int64_t)Rf_asInteger(level)); LUMOS_END
  return XPtrTorchTensor(r);
}
SEXP lumos_unwrap(SEXP x, SEXP level) {
  void* r = nullptr;
  LUMOS_BEGIN std::vector<XPtrTorchTensor> k; r = core_unwrap(raw(x, k), (int64_t)Rf_asInteger(level)); LUMOS_END
  return XPtrTorchTensor(r);
}
SEXP lumos_make_dual(SEXP primal, SEXP tangent, SEXP fwad_level) {
  void* r = nullptr;
  LUMOS_BEGIN std::vector<XPtrTorchTensor> k;
  r = core_make_dual(raw(primal, k), raw(tangent, k), (int64_t)Rf_asInteger(fwad_level)); LUMOS_END
  return XPtrTorchTensor(r);
}
SEXP lumos_unpack_dual(SEXP dual, SEXP fwad_level) {
  std::vector<void*> res;
  LUMOS_BEGIN std::vector<XPtrTorchTensor> k;
  res = core_unpack_dual(raw(dual, k), (int64_t)Rf_asInteger(fwad_level)); LUMOS_END
  SEXP out = PROTECT(Rf_allocVector(VECSXP, 2));
  SET_VECTOR_ELT(out, 0, XPtrTorchTensor(res[0]));
  SET_VECTOR_ELT(out, 1, XPtrTorchTensor(res[1]));
  UNPROTECT(1);
  return out;
}
// outputs, inputs: lists of tensors; grad_outputs: list (NULL entries allowed) or NULL
SEXP lumos_autograd_grad(SEXP outputs, SEXP inputs, SEXP grad_outputs, SEXP retain_graph, SEXP create_graph) {
  if (TYPEOF(outputs) != VECSXP) Rf_error("lumos: `outputs` must be a list of tensors");
  if (TYPEOF(inputs) != VECSXP) Rf_error("lumos: `inputs` must be a list of tensors");
  if (!Rf_isNull(grad_outputs) && TYPEOF(grad_outputs) != VECSXP) {
    Rf_error("lumos: `grad_outputs` must be NULL or a list of tensors");
  }
  std::vector<void*> res;
  LUMOS_BEGIN
  std::vector<XPtrTorchTensor> k;
  std::vector<void*> o, i, g;
  for (R_xlen_t j = 0; j < Rf_xlength(outputs); ++j) o.push_back(raw(VECTOR_ELT(outputs, j), k));
  for (R_xlen_t j = 0; j < Rf_xlength(inputs); ++j) i.push_back(raw(VECTOR_ELT(inputs, j), k));
  if (!Rf_isNull(grad_outputs)) {
    for (R_xlen_t j = 0; j < Rf_xlength(grad_outputs); ++j) {
      SEXP e = VECTOR_ELT(grad_outputs, j);
      g.push_back(Rf_isNull(e) ? nullptr : raw(e, k));
    }
  }
  res = core_grad(o, i, g, Rf_asLogical(retain_graph), Rf_asLogical(create_graph));
  LUMOS_END
  SEXP out = PROTECT(Rf_allocVector(VECSXP, res.size()));
  for (size_t j = 0; j < res.size(); ++j) SET_VECTOR_ELT(out, j, XPtrTorchTensor(res[j]));
  UNPROTECT(1);
  return out;
}
SEXP lumos_add_batch_dim(SEXP x, SEXP bdim, SEXP level) {
  void* r = nullptr;
  LUMOS_BEGIN std::vector<XPtrTorchTensor> k;
  r = core_add_batch_dim(raw(x, k), (int64_t)Rf_asInteger(bdim), (int64_t)Rf_asInteger(level)); LUMOS_END
  return XPtrTorchTensor(r);
}
SEXP lumos_remove_batch_dim(SEXP x, SEXP level, SEXP batch_size, SEXP out_dim) {
  void* r = nullptr;
  LUMOS_BEGIN std::vector<XPtrTorchTensor> k;
  r = core_remove_batch_dim(raw(x, k), (int64_t)Rf_asInteger(level), (int64_t)Rf_asInteger(batch_size),
                            (int64_t)Rf_asInteger(out_dim)); LUMOS_END
  return XPtrTorchTensor(r);
}
// ---- tape: record once, replay from C++ (lumos_tape.cpp) ----
static void tape_finalizer(SEXP x) {
  void* h = R_ExternalPtrAddr(x);
  if (h) {
    core_tape_free(h);
    R_ClearExternalPtr(x);
  }
}
// handle of a unit marginal: NULL after saveRDS / readRDS (an error instead of a crash)
static void* um_ptr(SEXP x) {
  if (TYPEOF(x) != EXTPTRSXP || !R_ExternalPtrAddr(x))
    Rf_error("lumos: the unit marginal is not live (saved with saveRDS()? use lumos_save() and lumos_load())");
  return R_ExternalPtrAddr(x);
}
// 0 for an external pointer that was written to a file and read back (or anything that is not one)
SEXP lumos_ptr_live(SEXP x) {
  return Rf_ScalarLogical(TYPEOF(x) == EXTPTRSXP && R_ExternalPtrAddr(x) != nullptr);
}
// the address as text: the same R object gives the same key while it is alive
SEXP lumos_ptr_key(SEXP x) {
  char buf[40];
  std::snprintf(buf, sizeof(buf), "%p", TYPEOF(x) == EXTPTRSXP ? R_ExternalPtrAddr(x) : nullptr);
  return Rf_mkString(buf);
}
static void* tape_ptr(SEXP x) {
  if (TYPEOF(x) != EXTPTRSXP || !R_ExternalPtrAddr(x)) Rf_error("lumos: not a live tape");
  return R_ExternalPtrAddr(x);
}
SEXP lumos_tape_begin(SEXP inputs) {
  if (TYPEOF(inputs) != VECSXP) Rf_error("lumos: `inputs` must be a list of tensors");
  void* h = nullptr;
  LUMOS_BEGIN
  std::vector<XPtrTorchTensor> k;
  std::vector<void*> in;
  for (R_xlen_t j = 0; j < Rf_xlength(inputs); ++j) in.push_back(raw(VECTOR_ELT(inputs, j), k));
  h = core_tape_begin(in);
  LUMOS_END
  SEXP x = PROTECT(R_MakeExternalPtr(h, Rf_install("lumos_tape"), R_NilValue));
  R_RegisterCFinalizerEx(x, tape_finalizer, TRUE);
  UNPROTECT(1);
  return x;
}
// outputs: a list of tensors, or NULL to abandon. Returns "" or the reason the tape cannot be replayed.
SEXP lumos_tape_end(SEXP tape, SEXP outputs) {
  void* h = tape_ptr(tape);
  if (!Rf_isNull(outputs) && (TYPEOF(outputs) != VECSXP || Rf_xlength(outputs) == 0)) {
    Rf_error("lumos: `outputs` must be NULL or a non-empty list of tensors");
  }
  std::string why;
  LUMOS_BEGIN
  std::vector<XPtrTorchTensor> k;
  std::vector<void*> o;
  if (!Rf_isNull(outputs)) {
    for (R_xlen_t j = 0; j < Rf_xlength(outputs); ++j) o.push_back(raw(VECTOR_ELT(outputs, j), k));
  }
  why = core_tape_end(h, o);
  LUMOS_END
  return Rf_mkString(why.c_str());
}
// guard TRUE: returns NULL, without running, when the replay has not been compared with the function at the shapes
// and dtypes of these inputs (see core_tape_run)
SEXP lumos_tape_run(SEXP tape, SEXP inputs, SEXP guard) {
  void* h = tape_ptr(tape);
  if (TYPEOF(inputs) != VECSXP) Rf_error("lumos: `inputs` must be a list of tensors");
  std::vector<void*> res;
  bool unseen = false;
  const bool g = Rf_asLogical(guard) == TRUE;
  LUMOS_BEGIN
  std::vector<XPtrTorchTensor> k;
  std::vector<void*> in;
  for (R_xlen_t j = 0; j < Rf_xlength(inputs); ++j) in.push_back(raw(VECTOR_ELT(inputs, j), k));
  res = core_tape_run(h, in, g, &unseen);
  LUMOS_END
  if (unseen) return R_NilValue;
  SEXP out = PROTECT(Rf_allocVector(VECSXP, res.size()));
  for (size_t j = 0; j < res.size(); ++j) SET_VECTOR_ELT(out, j, XPtrTorchTensor(res[j]));
  UNPROTECT(1);
  return out;
}
// TRUE when the number of libtorch intra-op threads can be changed and changed back (lumos_um.cpp)
SEXP lumos_threads_settable() {
  int v = 0;
  LUMOS_BEGIN
  v = core_threads_settable();
  LUMOS_END
  return Rf_ScalarLogical(v);
}
// the limit on the steps of the continued fractions of t_betainc() and t_gammainc(); n > 0 sets it (tests only)
SEXP lumos_special_max_steps(SEXP n) { return Rf_ScalarInteger(core_special_max_steps(Rf_asInteger(n))); }
// mark FALSE: has the replay been compared with the function at the shapes of these inputs? mark TRUE: it has now.
SEXP lumos_tape_seen(SEXP tape, SEXP inputs, SEXP mark) {
  void* h = tape_ptr(tape);
  if (TYPEOF(inputs) != VECSXP) Rf_error("lumos: `inputs` must be a list of tensors");
  bool v = false;
  LUMOS_BEGIN
  std::vector<XPtrTorchTensor> k;
  std::vector<void*> in;
  for (R_xlen_t j = 0; j < Rf_xlength(inputs); ++j) in.push_back(raw(VECTOR_ELT(inputs, j), k));
  v = core_tape_seen(h, in, Rf_asLogical(mark) == TRUE);
  LUMOS_END
  return Rf_ScalarLogical(v);
}
SEXP lumos_tape_is_dyn(SEXP x) {
  int v = -1;
  LUMOS_BEGIN std::vector<XPtrTorchTensor> k; v = core_tape_is_dyn(raw(x, k)); LUMOS_END
  return Rf_ScalarInteger(v);
}
SEXP lumos_tape_info(SEXP tape) {
  void* h = tape_ptr(tape);
  std::vector<double> v;
  std::vector<std::string> ops;
  LUMOS_BEGIN v = core_tape_info(h); ops = core_tape_ops(h); LUMOS_END
  SEXP out = PROTECT(Rf_allocVector(VECSXP, 2));
  SEXP num = PROTECT(Rf_allocVector(REALSXP, v.size()));
  for (size_t j = 0; j < v.size(); ++j) REAL(num)[j] = v[j];
  SEXP nm = PROTECT(Rf_allocVector(STRSXP, ops.size()));
  for (size_t j = 0; j < ops.size(); ++j) SET_STRING_ELT(nm, j, Rf_mkChar(ops[j].c_str()));
  SET_VECTOR_ELT(out, 0, num);
  SET_VECTOR_ELT(out, 1, nm);
  UNPROTECT(3);
  return out;
}

SEXP lumos_tape_scope_info(SEXP tape, SEXP hoist_mask) {
  void* h = tape_ptr(tape);
  std::vector<double> v;
  LUMOS_BEGIN v = core_tape_scope_info(h, Rf_asInteger(hoist_mask)); LUMOS_END
  SEXP num = PROTECT(Rf_allocVector(REALSXP, v.size()));
  for (size_t j = 0; j < v.size(); ++j) REAL(num)[j] = v[j];
  UNPROTECT(1);
  return num;
}

// Called once by R/zzz.R after the library is loaded and before any other entry point is used: checks that lumos
// and the libtorch and lantern that are loaded agree (lumos_shim.cpp), then registers lumos's operators. Returns ""
// or what is wrong; then the engine is not used.
SEXP lumos_engine_init() {
  std::string why;
  try {
    why = core_self_check();
    if (why.empty()) why = core_special_register();
  } catch (const std::exception& e) {
    why = e.what();
  } catch (...) {
    why = "unknown C++ exception";
  }
  return Rf_mkString(why.c_str());
}

static void um_fin(SEXP x) {
  if (void* h = R_ExternalPtrAddr(x)) core_um_free(h);
  R_ClearExternalPtr(x);
}
// extra: tape or NULL; one, all: per chunk, a list of tapes (one per component; all may hold NULL); nodes, logw: lists of tensors. The tapes are protected by the result.
SEXP lumos_um_new(SEXP extra, SEXP one, SEXP all, SEXP nodes, SEXP logw) {
  void* h = nullptr;
  LUMOS_BEGIN
  std::vector<XPtrTorchTensor> k;
  std::vector<std::vector<void*>> o, a;
  std::vector<void*> n, w;
  for (R_xlen_t j = 0; j < Rf_xlength(one); ++j) {
    SEXP oj = VECTOR_ELT(one, j), aj = VECTOR_ELT(all, j);
    o.emplace_back();
    a.emplace_back();
    for (R_xlen_t c = 0; c < Rf_xlength(oj); ++c) {
      o.back().push_back(R_ExternalPtrAddr(VECTOR_ELT(oj, c)));
      a.back().push_back(Rf_isNull(VECTOR_ELT(aj, c)) ? nullptr : R_ExternalPtrAddr(VECTOR_ELT(aj, c)));
    }
    n.push_back(raw(VECTOR_ELT(nodes, j), k));
    w.push_back(raw(VECTOR_ELT(logw, j), k));
  }
  h = core_um_new(Rf_isNull(extra) ? nullptr : R_ExternalPtrAddr(extra), o, a, n, w);
  LUMOS_END
  SEXP prot = PROTECT(Rf_list3(extra, one, all));
  SEXP out = PROTECT(R_MakeExternalPtr(h, R_NilValue, prot));
  R_RegisterCFinalizerEx(out, um_fin, TRUE);
  UNPROTECT(2);
  return out;
}
// one tape for all chunks, data as inputs (core_um_new_data). The tapes are protected by the result; the data tensors are held by the chunks.
SEXP lumos_um_new_data(SEXP extra, SEXP tape, SEXP data, SEXP n_unit, SEXP chunk, SEXP z, SEXP logw, SEXP wm, SEXP shift, SEXP shift_scale, SEXP n_class) {
  void* h = nullptr;
  LUMOS_BEGIN
  std::vector<XPtrTorchTensor> k;
  std::vector<void*> d;
  for (R_xlen_t j = 0; j < Rf_xlength(data); ++j) d.push_back(raw(VECTOR_ELT(data, j), k));
  void *zr = raw(z, k), *wr = raw(logw, k), *mr = Rf_isNull(wm) ? nullptr : raw(wm, k), *sr = Rf_isNull(shift) ? nullptr : raw(shift, k);
  // tape: one external pointer, or a list of them (one per latent class)
  std::vector<void*> tp;
  if (TYPEOF(tape) == VECSXP) {
    for (R_xlen_t j = 0; j < Rf_xlength(tape); ++j) tp.push_back(R_ExternalPtrAddr(VECTOR_ELT(tape, j)));
  } else {
    tp.push_back(R_ExternalPtrAddr(tape));
  }
  if (tp.empty()) throw std::runtime_error("unit marginal: no tape");
  h = core_um_new_data(Rf_isNull(extra) ? nullptr : R_ExternalPtrAddr(extra), tp, d,
                       (int64_t)Rf_asReal(n_unit), (int64_t)Rf_asReal(chunk), zr, wr, mr, sr, Rf_asReal(shift_scale),
                       (int64_t)Rf_asReal(n_class));
  LUMOS_END
  SEXP prot = PROTECT(Rf_list2(extra, tape));
  SEXP out = PROTECT(R_MakeExternalPtr(h, R_NilValue, prot));
  R_RegisterCFinalizerEx(out, um_fin, TRUE);
  UNPROTECT(2);
  return out;
}
// a marginal sharing the tapes and data of h, with its own mode cache (core_um_clone). The result protects h, which
// protects the tapes; the data are held by the chunks.
SEXP lumos_um_clone(SEXP h) {
  void* c = nullptr;
  LUMOS_BEGIN
  void* src = R_ExternalPtrAddr(h);
  if (!src) throw std::runtime_error("unit marginal: the handle to clone was freed");
  c = core_um_clone(src);
  LUMOS_END
  SEXP out = PROTECT(R_MakeExternalPtr(c, R_NilValue, h));
  R_RegisterCFinalizerEx(out, um_fin, TRUE);
  UNPROTECT(1);
  return out;
}
SEXP lumos_um_learned(SEXP h, SEXP p, SEXP m, SEXP s, SEXP with_grad, SEXP threads) {
  void* hp = um_ptr(h);
  std::vector<void*> res;
  LUMOS_BEGIN
  std::vector<XPtrTorchTensor> k;
  void *pr = raw(p, k), *mr = raw(m, k), *sr = raw(s, k);
  res = core_um_learned(hp, pr, mr, sr, Rf_asInteger(with_grad), Rf_asInteger(threads));
  LUMOS_END
  SEXP out = PROTECT(Rf_allocVector(VECSXP, res.size()));
  for (size_t j = 0; j < res.size(); ++j) SET_VECTOR_ELT(out, j, XPtrTorchTensor(res[j]));
  UNPROTECT(1);
  return out;
}
SEXP lumos_um_eval(SEXP h, SEXP mode, SEXP p, SEXP psi, SEXP m, SEXP threads) {
  void* hp = um_ptr(h);
  std::vector<void*> res;
  LUMOS_BEGIN
  std::vector<XPtrTorchTensor> k;
  void *pr = raw(p, k), *ur = raw(psi, k), *mr = Rf_isNull(m) ? nullptr : raw(m, k);
  res = core_um_eval(hp, Rf_asInteger(mode), pr, ur, mr, Rf_asInteger(threads));
  LUMOS_END
  for (const auto& msg : core_um_take_msgs()) REprintf("%s", msg.c_str());
  SEXP out = PROTECT(Rf_allocVector(VECSXP, res.size()));
  for (size_t j = 0; j < res.size(); ++j) SET_VECTOR_ELT(out, j, XPtrTorchTensor(res[j]));
  UNPROTECT(1);
  return out;
}
SEXP lumos_um_eval_batch(SEXP handles, SEXP mode, SEXP p_list, SEXP psi_list, SEXP m_list, SEXP threads) {
  R_xlen_t C = Rf_xlength(handles);
  if (Rf_xlength(p_list) != C || Rf_xlength(psi_list) != C) {
    Rf_error("lumos: lumos_um_eval_batch requires equal-length handles, p_list, and psi_list");
  }
  int has_m = !Rf_isNull(m_list);
  if (has_m && Rf_xlength(m_list) != C) {
    Rf_error("lumos: lumos_um_eval_batch requires m_list of length %lld", (long long)C);
  }
  for (R_xlen_t c = 0; c < C; ++c) um_ptr(VECTOR_ELT(handles, c));
  std::vector<std::vector<void*>> res;
  LUMOS_BEGIN
  std::vector<XPtrTorchTensor> k;
  k.reserve((size_t)C * 3);
  std::vector<void*> hs, ps, psis, ms;
  hs.reserve((size_t)C);
  ps.reserve((size_t)C);
  psis.reserve((size_t)C);
  ms.reserve((size_t)C);
  for (R_xlen_t c = 0; c < C; ++c) {
    hs.push_back(R_ExternalPtrAddr(VECTOR_ELT(handles, c)));
    ps.push_back(raw(VECTOR_ELT(p_list, c), k));
    psis.push_back(raw(VECTOR_ELT(psi_list, c), k));
    if (has_m) {
      SEXP mc = VECTOR_ELT(m_list, c);
      ms.push_back(Rf_isNull(mc) ? nullptr : raw(mc, k));
    } else {
      ms.push_back(nullptr);
    }
  }
  res = core_um_eval_batch(hs, Rf_asInteger(mode), ps, psis, ms, Rf_asInteger(threads));
  LUMOS_END
  for (const auto& msg : core_um_take_msgs()) REprintf("%s", msg.c_str());
  SEXP out = PROTECT(Rf_allocVector(VECSXP, C));
  for (R_xlen_t c = 0; c < C; ++c) {
    if (res[c].empty()) {
      SET_VECTOR_ELT(out, c, R_NilValue);
    } else {
      SEXP item = PROTECT(Rf_allocVector(VECSXP, res[c].size()));
      for (size_t j = 0; j < res[c].size(); ++j) SET_VECTOR_ELT(item, j, XPtrTorchTensor(res[c][j]));
      SET_VECTOR_ELT(out, c, item);
      UNPROTECT(1);
    }
  }
  UNPROTECT(1);
  return out;
}

SEXP lumos_um_rows_why(SEXP h, SEXP ip) {
  void* hp = um_ptr(h);
  std::vector<std::string> res;
  LUMOS_BEGIN
  res = core_um_rows_why(hp, Rf_asInteger(ip));
  LUMOS_END
  SEXP out = PROTECT(Rf_allocVector(STRSXP, res.size()));
  for (size_t j = 0; j < res.size(); ++j) SET_STRING_ELT(out, j, Rf_mkChar(res[j].c_str()));
  UNPROTECT(1);
  return out;
}

SEXP lumos_cvi_tri_fwd(SEXP col_ptr, SEXP row_idx, SEXP L_val, SEXP Z) {
  SEXP dim = Rf_getAttrib(Z, R_DimSymbol);
  if (Rf_length(dim) != 2) Rf_error("lumos: Z must be a q x S matrix");
  int q = INTEGER(dim)[0], S = INTEGER(dim)[1];
  if (Rf_length(col_ptr) != q + 1) Rf_error("lumos: col_ptr must have length q + 1");
  SEXP out = PROTECT(Rf_allocMatrix(REALSXP, q, S));
  core_cvi_tri_fwd(INTEGER(col_ptr), INTEGER(row_idx), REAL(L_val), REAL(Z), REAL(out), q, S);
  UNPROTECT(1);
  return out;
}

SEXP lumos_cvi_tri_bwd(SEXP col_ptr, SEXP row_idx, SEXP L_val, SEXP delta, SEXP G_psi) {
  SEXP dim = Rf_getAttrib(delta, R_DimSymbol);
  if (Rf_length(dim) != 2) Rf_error("lumos: delta must be a q x S matrix");
  int q = INTEGER(dim)[0], S = INTEGER(dim)[1];
  int nnz = Rf_length(L_val);
  SEXP out = PROTECT(Rf_allocVector(REALSXP, nnz));
  core_cvi_tri_bwd(INTEGER(col_ptr), INTEGER(row_idx), REAL(L_val), REAL(delta), REAL(G_psi), REAL(out), q, S, nnz);
  UNPROTECT(1);
  return out;
}

SEXP lumos_cvi_batch(SEXP handles, SEXP p_sexp, SEXP mu_perm_sexp, SEXP col_ptr, SEXP row_idx, SEXP L_val,
                     SEXP perm_sexp, SEXP inv_perm_sexp, SEXP Z_sexp, SEXP want_H_sexp, SEXP rflag_sexp,
                     SEXP sparse_i_sexp, SEXP sparse_j_sexp, SEXP threads_sexp) {
  R_xlen_t S = Rf_xlength(handles);
  SEXP zdim = Rf_getAttrib(Z_sexp, R_DimSymbol);
  if (Rf_length(zdim) != 2 || INTEGER(zdim)[1] != (int)S) {
    Rf_error("lumos: Z must be a q x S matrix matching length(handles)");
  }
  int q = INTEGER(zdim)[0];
  int P = Rf_length(p_sexp);
  if (Rf_length(mu_perm_sexp) != q || Rf_length(perm_sexp) != q || Rf_length(inv_perm_sexp) != q) {
    Rf_error("lumos: mu_perm, perm, inv_perm must have length q");
  }
  for (R_xlen_t s = 0; s < S; ++s) um_ptr(VECTOR_ELT(handles, s));
  std::vector<void*> hs;
  hs.reserve((size_t)S);
  for (R_xlen_t s = 0; s < S; ++s) hs.push_back(R_ExternalPtrAddr(VECTOR_ELT(handles, s)));
  int want_H = Rf_asInteger(want_H_sexp);
  int rflag = Rf_asInteger(rflag_sexp);
  int M_nz = Rf_isNull(sparse_i_sexp) ? 0 : Rf_length(sparse_i_sexp);
  const int* si = M_nz > 0 ? INTEGER(sparse_i_sexp) : nullptr;
  const int* sj = M_nz > 0 ? INTEGER(sparse_j_sexp) : nullptr;
  CviBatchOut res;
  LUMOS_BEGIN
  res = core_cvi_batch(hs, REAL(p_sexp), P, REAL(mu_perm_sexp),
                       INTEGER(col_ptr), INTEGER(row_idx), REAL(L_val),
                       INTEGER(perm_sexp), INTEGER(inv_perm_sexp), REAL(Z_sexp), q, (int)S,
                       want_H, rflag, si, sj, M_nz, Rf_asInteger(threads_sexp));
  LUMOS_END
  for (const auto& msg : core_um_take_msgs()) REprintf("%s", msg.c_str());
  if (res.n_ok != (int)S) {
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 1));
    SET_VECTOR_ELT(out, 0, Rf_ScalarInteger(res.n_ok));
    UNPROTECT(1);
    return out;
  }
  if (want_H == 0) {
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 3));
    SET_VECTOR_ELT(out, 0, Rf_ScalarReal(res.f_mean));
    SEXP gp = PROTECT(Rf_allocVector(REALSXP, P));
    if (P > 0) std::copy(res.gp_mean.begin(), res.gp_mean.end(), REAL(gp));
    SET_VECTOR_ELT(out, 1, gp);
    SEXP gmu = PROTECT(Rf_allocVector(REALSXP, q));
    std::copy(res.gmu_mean.begin(), res.gmu_mean.end(), REAL(gmu));
    SET_VECTOR_ELT(out, 2, gmu);
    UNPROTECT(3);
    return out;
  } else {
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(out, 0, Rf_ScalarReal(res.f_mean));
    SEXP H;
    if (M_nz > 0) {
      H = PROTECT(Rf_allocVector(REALSXP, M_nz));
      std::copy(res.H_mean.begin(), res.H_mean.end(), REAL(H));
    } else {
      H = PROTECT(Rf_allocMatrix(REALSXP, q, q));
      std::copy(res.H_mean.begin(), res.H_mean.end(), REAL(H));
    }
    SET_VECTOR_ELT(out, 1, H);
    UNPROTECT(2);
    return out;
  }
}

SEXP lumos_um_sparse_hess(SEXP handle, SEXP p_sexp, SEXP psi_sexp, SEXP sparse_i_sexp, SEXP sparse_j_sexp,
                          SEXP fixed_sexp, SEXP verify_sexp, SEXP threads_sexp) {
  void* h = um_ptr(handle);
  int M_nz = Rf_length(sparse_i_sexp);
  if (Rf_length(sparse_j_sexp) != M_nz) Rf_error("lumos: sparse_i and sparse_j must have equal length");
  UmSparseHessOut res;
  LUMOS_BEGIN
  std::vector<XPtrTorchTensor> k;
  res = core_um_sparse_hess(h, raw(p_sexp, k), raw(psi_sexp, k), INTEGER(sparse_i_sexp), INTEGER(sparse_j_sexp),
                            M_nz, Rf_asInteger(fixed_sexp), Rf_asInteger(verify_sexp), Rf_asInteger(threads_sexp));
  LUMOS_END
  for (const auto& msg : core_um_take_msgs()) REprintf("%s", msg.c_str());
  SEXP out = PROTECT(Rf_allocVector(VECSXP, 6));
  SET_VECTOR_ELT(out, 0, Rf_ScalarReal(res.f));
  SEXP g = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)res.g_psi.size()));
  std::copy(res.g_psi.begin(), res.g_psi.end(), REAL(g));
  SET_VECTOR_ELT(out, 1, g);
  SEXP hnz = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)res.H_nz.size()));
  std::copy(res.H_nz.begin(), res.H_nz.end(), REAL(hnz));
  SET_VECTOR_ELT(out, 2, hnz);
  SET_VECTOR_ELT(out, 3, Rf_ScalarInteger(res.n_colors));
  SET_VECTOR_ELT(out, 4, Rf_ScalarLogical(res.verified != 0));
  SET_VECTOR_ELT(out, 5, Rf_ScalarLogical(res.used_cpr != 0));
  UNPROTECT(3);
  return out;
}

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
    {"lumos_engine_init", (DL_FUNC)&lumos_engine_init, 0},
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
    {"lumos_index_select", (DL_FUNC)&lumos_index_select, 3},
    {"lumos_gather", (DL_FUNC)&lumos_gather, 3},
    {"lumos_betainc", (DL_FUNC)&lumos_betainc, 4},
    {"lumos_gammainc", (DL_FUNC)&lumos_gammainc, 3},
    {NULL, NULL, 0}};

void R_init_lumos_engine(DllInfo* dll) {
  R_registerRoutines(dll, NULL, call_methods, NULL, NULL);
  R_useDynamicSymbols(dll, FALSE);
}

// join the worker threads before the library is unloaded, so that none runs code that is gone, and take lumos's
// operators out of libtorch's dispatcher
void R_unload_lumos_engine(DllInfo*) {
  core_pool_shutdown();
  core_special_unregister();
}
}
