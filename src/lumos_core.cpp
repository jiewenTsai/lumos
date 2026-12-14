// lumos core (compiled against libtorch): functorch levels and autograd on the
// calling thread. Tensors cross from R as lantern raw pointers (void*).
//
// R torch binds the libtorch primitives but not the level management that
// torch.func provides in Python. functorch keeps its level stack in
// thread-local state, so autograd::grad must run on the calling thread: R
// torch's autograd_grad() does not, and nested transforms lose their graph.

#include <ATen/functorch/DynamicLayer.h>
#include <ATen/functorch/TensorWrapper.h>
#include <c10/core/AutogradState.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/forward_grad.h>
#include <torch/torch.h>

#include <vector>

namespace from_raw {
at::Tensor& Tensor(void* x);
}
namespace make_raw {
void* Tensor(const at::Tensor& x);
}

using namespace at::functorch;

int64_t core_fwad_enter() { return (int64_t)torch::autograd::ForwardADLevel::get_next_idx(); }
void core_fwad_exit(int64_t idx) { torch::autograd::ForwardADLevel::release_idx((uint64_t)idx); }

bool core_fwd_grad_enabled() { return c10::AutogradState::get_tls_state().get_fw_grad_mode(); }
void core_set_fwd_grad_enabled(bool on) { c10::AutogradState::get_tls_state().set_fw_grad_mode(on); }

// type: 1 = vmap, 2 = grad, 3 = jvp; randomness: 0 error, 1 same, 2 different
int64_t core_push(int type, int64_t batch, int randomness) {
  if (type == 1) {
    auto rt = randomness == 1 ? RandomnessType::Same
                              : (randomness == 2 ? RandomnessType::Different : RandomnessType::Error);
    return initAndPushDynamicLayer(TransformType::Vmap, c10::SymInt(batch), rt);
  }
  if (type == 2) {
    return initAndPushDynamicLayer(TransformType::Grad, std::nullopt, std::nullopt, c10::GradMode::is_enabled());
  }
  return initAndPushDynamicLayer(TransformType::Jvp, std::nullopt, std::nullopt, std::nullopt,
                                 core_fwd_grad_enabled());
}
void core_pop() {
  if (!getDynamicLayerStack().empty()) popDynamicLayerAndDeleteMetadata();
}
int core_depth() { return (int)getDynamicLayerStack().size(); }

void* core_make_dual(void* primal, void* tangent, int64_t fwad_level) {
  return make_raw::Tensor(at::_make_dual(from_raw::Tensor(primal), from_raw::Tensor(tangent), fwad_level));
}

std::vector<void*> core_unpack_dual(void* dual, int64_t fwad_level) {
  auto u = at::_unpack_dual(from_raw::Tensor(dual), fwad_level);
  const at::Tensor& primal = std::get<0>(u);
  const at::Tensor& tangent = std::get<1>(u);
  return {make_raw::Tensor(primal), make_raw::Tensor(tangent.defined() ? tangent : at::zeros_like(primal))};
}

void* core_wrap(void* t, int64_t level) {
  at::Tensor& x = from_raw::Tensor(t);
  auto* w = maybeGetTensorWrapper(x);
  if (w && w->level().has_value() && w->level().value() >= level) return make_raw::Tensor(x);  // made inside the level
  return make_raw::Tensor(makeTensorWrapper(x, level));
}

void* core_unwrap(void* t, int64_t level) {
  at::Tensor& x = from_raw::Tensor(t);
  auto* w = maybeGetTensorWrapper(x);
  if (w && w->level().has_value() && w->level().value() == level) return make_raw::Tensor(w->value());
  return make_raw::Tensor(x);
}

std::vector<void*> core_grad(const std::vector<void*>& outs, const std::vector<void*>& ins,
                             const std::vector<void*>& gos, bool retain_graph, bool create_graph) {
  std::vector<at::Tensor> o, i, g;
  for (auto p : outs) o.push_back(from_raw::Tensor(p));
  for (auto p : ins) i.push_back(from_raw::Tensor(p));
  for (auto p : gos) g.push_back(p ? from_raw::Tensor(p) : at::Tensor());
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
    for (size_t k = 0; k < i.size(); ++k) res.push_back(make_raw::Tensor(at::zeros_like(i[k])));
    return res;
  }
  auto r = torch::autograd::grad(o_req, i, g_req, retain_graph, create_graph, /*allow_unused=*/true);
  for (size_t k = 0; k < r.size(); ++k) res.push_back(make_raw::Tensor(r[k].defined() ? r[k] : at::zeros_like(i[k])));
  return res;
}

// ---- functorch batch dimensions ----
// R torch's torch__add_batch_dim() makes a legacy vmap BatchedTensor, which does
// not compose with functorch transforms; these make functorch ones, as
// torch._C._functorch._add_batch_dim / _remove_batch_dim do.
#include <ATen/functorch/BatchedTensorImpl.h>

void* core_add_batch_dim(void* t, int64_t bdim, int64_t level) {
  at::Tensor& self = from_raw::Tensor(t);
  int64_t d = c10::maybe_wrap_dim(bdim, self.dim());
  return make_raw::Tensor(addBatchDim(self, d, level));
}

void* core_remove_batch_dim(void* t, int64_t level, int64_t batch_size, int64_t out_dim) {
  at::Tensor& self = from_raw::Tensor(t);
  auto* b = maybeGetBatchedImpl(self);
  if (!b || b->level() < level) {
    // not batched at this level: the result does not vary along the batch
    int64_t d = c10::maybe_wrap_dim(out_dim, self.dim() + 1);
    std::vector<int64_t> sz(self.sizes().begin(), self.sizes().end());
    sz.insert(sz.begin() + d, batch_size);
    return make_raw::Tensor(self.unsqueeze(d).expand(sz));
  }
  TORCH_CHECK(b->level() == level, "lumos: batched tensor from an inner vmap level escaped");
  int64_t d = c10::maybe_wrap_dim(out_dim, b->value().dim());
  return make_raw::Tensor(at::movedim(b->value(), b->bdim(), d));
}
