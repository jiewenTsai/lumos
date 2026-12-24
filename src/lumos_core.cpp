// lumos core (compiled against libtorch): functorch levels and autograd on the
// calling thread. Tensors cross from R as lantern raw pointers (void*).
//
// R torch binds the libtorch primitives but not the level management that
// torch.func provides in Python. functorch keeps its level stack in
// thread-local state, so autograd::grad must run on the calling thread: R
// torch's autograd_grad() does not, and nested transforms lose their graph.
//
// The functorch and forward-mode internals are in lumos_shim.cpp; here they
// only get the raw-pointer signatures that lumos_func.cpp calls.

#include "lumos_shim.h"

#include <torch/csrc/autograd/autograd.h>

#include <vector>

namespace shim = lumos_shim;

int64_t core_fwad_enter() { return shim::fwad_enter(); }
void core_fwad_exit(int64_t idx) { shim::fwad_exit(idx); }

bool core_fwd_grad_enabled() { return shim::fwd_grad_enabled(); }
void core_set_fwd_grad_enabled(bool on) { shim::set_fwd_grad_enabled(on); }

// type: 1 = vmap, 2 = grad, 3 = jvp; randomness: 0 error, 1 same, 2 different
int64_t core_push(int type, int64_t batch, int randomness) { return shim::push_level(type, batch, randomness); }
void core_pop() { shim::pop_level(); }
int core_depth() { return shim::depth(); }

void* core_make_dual(void* primal, void* tangent, int64_t fwad_level) {
  return shim::raw(at::_make_dual(shim::tensor(primal), shim::tensor(tangent), fwad_level));
}

std::vector<void*> core_unpack_dual(void* dual, int64_t fwad_level) {
  auto u = at::_unpack_dual(shim::tensor(dual), fwad_level);
  const at::Tensor& primal = std::get<0>(u);
  const at::Tensor& tangent = std::get<1>(u);
  return {shim::raw(primal), shim::raw(tangent.defined() ? tangent : at::zeros_like(primal))};
}

void* core_wrap(void* t, int64_t level) { return shim::raw(shim::wrap(shim::tensor(t), level)); }
void* core_unwrap(void* t, int64_t level) { return shim::raw(shim::unwrap(shim::tensor(t), level)); }

std::vector<void*> core_grad(const std::vector<void*>& outs, const std::vector<void*>& ins,
                             const std::vector<void*>& gos, bool retain_graph, bool create_graph) {
  std::vector<at::Tensor> o, i, g;
  for (auto p : outs) o.push_back(shim::tensor(p));
  for (auto p : ins) i.push_back(shim::tensor(p));
  for (auto p : gos) g.push_back(p ? shim::tensor(p) : at::Tensor());
  bool any_go = false;
  for (auto& t : g) any_go = any_go || t.defined();
  if (!any_go) g.clear();

  // Filter out constant outputs (requires_grad == false) so constant functions return zeros cleanly.
  std::vector<at::Tensor> o_req, g_req;
  for (size_t k = 0; k < o.size(); ++k) {
    if (o[k].requires_grad()) {
      o_req.push_back(o[k]);
      if (!g.empty()) g_req.push_back(k < g.size() ? g[k] : at::Tensor());
    }
  }
  std::vector<void*> res;
  if (o_req.empty()) {
    for (size_t k = 0; k < i.size(); ++k) res.push_back(shim::raw(at::zeros_like(i[k])));
    return res;
  }
  auto r = torch::autograd::grad(o_req, i, g_req, retain_graph, create_graph, /*allow_unused=*/true);
  for (size_t k = 0; k < r.size(); ++k) res.push_back(shim::raw(r[k].defined() ? r[k] : at::zeros_like(i[k])));
  return res;
}

// ---- functorch batch dimensions ----
void* core_add_batch_dim(void* t, int64_t bdim, int64_t level) {
  return shim::raw(shim::add_batch_dim(shim::tensor(t), bdim, level));
}

void* core_remove_batch_dim(void* t, int64_t level, int64_t batch_size, int64_t out_dim) {
  return shim::raw(shim::remove_batch_dim(shim::tensor(t), level, batch_size, out_dim));
}

// "" when lumos and the loaded libtorch and lantern agree on what lumos_shim.h lists; else what does not
std::string core_self_check() { return shim::self_check(); }
