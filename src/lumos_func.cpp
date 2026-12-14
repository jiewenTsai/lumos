// lumos entry points for R (.Call). Converts R torch tensors to lantern raw
// pointers and calls the libtorch side in lumos_core.cpp.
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
  }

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
SEXP lumos_torch_build() {
#ifdef LUMOS_TORCH_BUILD
  return Rf_mkString(LUMOS_TORCH_BUILD);
#else
  return Rf_mkString("");
#endif
}

static const R_CallMethodDef call_methods[] = {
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
    {NULL, NULL, 0}};

void R_init_lumos(DllInfo* dll) {
  R_registerRoutines(dll, NULL, call_methods, NULL, NULL);
  R_useDynamicSymbols(dll, FALSE);
}
}
