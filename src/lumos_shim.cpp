// lumos shim (compiled against libtorch): see lumos_shim.h for what is gathered here and why.
#include "lumos_shim.h"

#include <ATen/functorch/BatchedTensorImpl.h>
#include <ATen/functorch/DynamicLayer.h>
#include <ATen/functorch/PlumbingHelper.h>
#include <ATen/functorch/TensorWrapper.h>
#include <c10/core/AutogradState.h>
#include <c10/core/GradMode.h>
#include <torch/csrc/autograd/forward_grad.h>
#include <torch/csrc/autograd/function.h>
#include <torch/csrc/autograd/functions/utils.h>
#include <torch/csrc/autograd/saved_variable.h>

#include <cmath>
#include <mutex>
#include <stdexcept>
#include <tuple>

// The two functions of liblantern that turn lantern's raw pointer into a tensor and back. lantern.h does not declare
// them (its C interface has no such pair); they are C++ functions of the library, found here by their mangled names.
namespace from_raw {
at::Tensor& Tensor(void* x);
}
namespace make_raw {
void* Tensor(const at::Tensor& x);
}

namespace lumos_shim {

// ---- 1. lantern ----
at::Tensor& tensor(void* p) { return from_raw::Tensor(p); }
void* raw(const at::Tensor& x) { return make_raw::Tensor(x); }

// ---- 2. functorch levels ----
using namespace at::functorch;

int64_t push_level(int type, int64_t batch, int randomness) {
  if (type == 1) {
    auto rt = randomness == 1 ? RandomnessType::Same
                              : (randomness == 2 ? RandomnessType::Different : RandomnessType::Error);
    return initAndPushDynamicLayer(TransformType::Vmap, c10::SymInt(batch), rt);
  }
  if (type == 2) {
    return initAndPushDynamicLayer(TransformType::Grad, std::nullopt, std::nullopt, c10::GradMode::is_enabled());
  }
  return initAndPushDynamicLayer(TransformType::Jvp, std::nullopt, std::nullopt, std::nullopt, fwd_grad_enabled());
}
void pop_level() {
  if (!getDynamicLayerStack().empty()) popDynamicLayerAndDeleteMetadata();
}
int depth() { return (int)getDynamicLayerStack().size(); }

at::Tensor wrap(const at::Tensor& x, int64_t level) {
  auto* w = maybeGetTensorWrapper(x);
  if (w && w->level().has_value() && w->level().value() >= level) return x;  // made inside the level
  return makeTensorWrapper(x, level);
}
at::Tensor unwrap(const at::Tensor& x, int64_t level) {
  auto* w = maybeGetTensorWrapper(x);
  if (w && w->level().has_value() && w->level().value() == level) return w->value();
  return x;
}

// R torch's torch__add_batch_dim() makes a legacy vmap BatchedTensor, which does not compose with functorch
// transforms; these make functorch ones, as torch._C._functorch._add_batch_dim / _remove_batch_dim do.
at::Tensor add_batch_dim(const at::Tensor& x, int64_t bdim, int64_t level) {
  return addBatchDim(x, c10::maybe_wrap_dim(bdim, x.dim()), level);
}
at::Tensor remove_batch_dim(const at::Tensor& x, int64_t level, int64_t batch_size, int64_t out_dim) {
  auto* b = maybeGetBatchedImpl(x);
  if (!b || b->level() < level) {
    // not batched at this level: the result does not vary along the batch
    int64_t d = c10::maybe_wrap_dim(out_dim, x.dim() + 1);
    std::vector<int64_t> sz(x.sizes().begin(), x.sizes().end());
    sz.insert(sz.begin() + d, batch_size);
    return x.unsqueeze(d).expand(sz);
  }
  TORCH_CHECK(b->level() == level, "lumos: batched tensor from an inner vmap level escaped");
  int64_t d = c10::maybe_wrap_dim(out_dim, b->value().dim());
  return at::movedim(b->value(), b->bdim(), d);
}

const char* current_transform() {
  auto layer = maybeCurrentDynamicLayer();
  if (!layer.has_value()) return "";
  switch (layer->key()) {
    case TransformType::Vmap: return "vmap";
    case TransformType::Grad: return "grad";
    case TransformType::Jvp: return "jvp";
    default: return "transform";
  }
}

// ---- 3. forward mode ----
int64_t fwad_enter() { return (int64_t)torch::autograd::ForwardADLevel::get_next_idx(); }
void fwad_exit(int64_t level) { torch::autograd::ForwardADLevel::release_idx((uint64_t)level); }
bool fwd_grad_enabled() { return c10::AutogradState::get_tls_state().get_fw_grad_mode(); }
void set_fwd_grad_enabled(bool on) { c10::AutogradState::get_tls_state().set_fw_grad_mode(on); }

// ---- 4. an operator with hand-written derivatives ----
namespace {
// The node of the backward graph, as the nodes that libtorch generates for its own operators: it keeps the inputs
// as SavedVariables (so that a graph does not keep itself alive) and frees them with the graph.
struct ShimNode : public torch::autograd::Node {
  Derivative d;
  std::vector<torch::autograd::SavedVariable> saved;

  torch::autograd::variable_list apply(torch::autograd::variable_list&& grads) override {
    std::lock_guard<std::mutex> lock(mutex_);
    torch::autograd::variable_list out(saved.size());
    if (grads.empty() || !grads[0].defined()) return out;
    std::vector<at::Tensor> in;
    in.reserve(saved.size());
    for (auto& s : saved) in.push_back(s.unpack());
    std::vector<bool> need(saved.size());
    for (size_t i = 0; i < saved.size(); ++i) need[i] = task_should_compute_output(i);
    std::vector<at::Tensor> r = d.backward(in, grads[0], need);
    for (size_t i = 0; i < out.size() && i < r.size(); ++i) out[i] = r[i];
    return out;
  }
  void release_variables() override {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& s : saved) s.reset_data();
  }
  std::string name() const override { return d.name + "Backward"; }
};
}  // namespace

c10::DispatchKeySet below_autograd(c10::DispatchKeySet ks) { return ks & c10::after_autograd_keyset; }

at::Tensor differentiable(Derivative d, const std::vector<at::Tensor>& inputs, const std::function<at::Tensor()>& below) {
  bool req = false, fw = false;
  for (const at::Tensor& t : inputs) {
    if (!t.defined()) continue;
    req = req || t.requires_grad();
    // the level is 0 as in libtorch's generated code: functorch nests forward mode with its own wrappers
    fw = fw || t._fw_grad(/*level=*/0).defined();
  }
  req = req && c10::GradMode::is_enabled();
  std::shared_ptr<ShimNode> node;
  if (req) {
    node = std::shared_ptr<ShimNode>(new ShimNode(), torch::autograd::deleteNode);
    node->set_next_edges(torch::autograd::collect_next_edges(inputs));
    node->saved.reserve(inputs.size());
    for (const at::Tensor& t : inputs) node->saved.emplace_back(t, /*is_output=*/false);
    node->d = d;
  }
  at::Tensor out = below();
  if (node) torch::autograd::set_history(out, node);
  if (fw) {
    std::vector<at::Tensor> primal, tangent;
    for (const at::Tensor& t : inputs) {
      tangent.push_back(t.defined() ? at::Tensor(t._fw_grad(0)) : at::Tensor());
      // the formula must see the primals: a tangent computed from a dual would itself carry a tangent
      primal.push_back(t.defined() ? t._fw_primal(0) : t);
    }
    at::Tensor tan = d.forward(primal, tangent);
    if (tan.defined()) {
      if (tan.scalar_type() != out.scalar_type()) tan = tan.to(out.scalar_type());
      if (tan.sizes() != out.sizes()) tan = tan.expand(out.sizes());
      out._set_fw_grad(tan, /*level=*/0, /*is_inplace_op=*/false);
    }
  }
  return out;
}

at::Tensor batched_elementwise(const std::vector<at::Tensor>& inputs, int64_t lead,
                               const std::function<at::Tensor(const std::vector<at::Tensor>&)>& call) {
  // as the plumbing that libtorch generates around its batching rules
  c10::impl::ExcludeDispatchKeyGuard guard(c10::DispatchKey::FuncTorchBatched);
  auto layer = maybeCurrentDynamicLayer();
  TORCH_CHECK(layer.has_value(), "lumos: a batched tensor reached an operator outside lumos_vmap()");
  const int64_t level = layer->layerId();
  const size_t n = inputs.size();
  std::vector<at::Tensor> v(n);
  std::vector<std::optional<int64_t>> bdim(n);
  bool any = false;
  int64_t rank = 0;
  for (size_t i = 0; i < n; ++i) {
    std::tie(v[i], bdim[i]) = unwrapTensorAtLevel(inputs[i], level);
    any = any || bdim[i].has_value();
    rank = std::max<int64_t>(rank, v[i].dim() - (bdim[i].has_value() ? 1 : 0));
  }
  if (!any) return call(inputs);
  // the batch dimension first, then ones up to the largest rank: the elements then line up when the operator
  // broadcasts, and a tensor that is not batched broadcasts along the batch
  for (size_t i = 0; i < n; ++i) {
    if (!bdim[i].has_value()) continue;
    v[i] = at::movedim(v[i], *bdim[i], 0);
    while (v[i].dim() - 1 < rank) v[i] = v[i].unsqueeze(1);
  }
  return makeBatched(call(v), lead, level);
}

// ---- 5. the operator observer ----
namespace {
thread_local OpCallback tl_start = nullptr, tl_end = nullptr;

std::unique_ptr<at::ObserverContext> rf_start(const at::RecordFunction& fn) {
  if (tl_start) {
    OpEvent e;
    e.fn = &fn;
    e.inputs = fn.inputs();
    tl_start(e);
  }
  return nullptr;
}
void rf_end(const at::RecordFunction& fn, at::ObserverContext*) {
  if (tl_end) {
    OpEvent e;
    e.fn = &fn;
    e.outputs = &fn.outputs();
    tl_end(e);
  }
}
}  // namespace

const char* OpEvent::name() const { return static_cast<const at::RecordFunction*>(fn)->name(); }
std::optional<c10::OperatorName> OpEvent::op() const {
  return static_cast<const at::RecordFunction*>(fn)->operator_name();
}

uint64_t observe_begin(OpCallback on_start, OpCallback on_end) {
  if (tl_start || tl_end) throw std::runtime_error("an operator observer is already active on this thread");
  tl_start = on_start;
  tl_end = on_end;
  return at::addThreadLocalCallback(at::RecordFunctionCallback(&rf_start, &rf_end)
                                        .needsInputs(true)
                                        .needsOutputs(true)
                                        .scopes({at::RecordScope::FUNCTION}));
}
void observe_end(uint64_t handle) {
  at::removeCallback(handle);
  tl_start = nullptr;
  tl_end = nullptr;
}

// ---- self check ----
namespace {
struct Note {
  std::string file;
  std::size_t rf, ti, iv;
};
std::vector<Note>& notes() {
  static std::vector<Note> v;  // made on first use: the notes are registered by static initializers
  return v;
}

// what the observer saw of one aten::add, for self_check()
struct Probe {
  int starts = 0, ends = 0, depth = 0;
  bool name_ok = false, op_ok = false, in_ok = false, out_ok = false;
  const void* in0 = nullptr;
  const void* in1 = nullptr;
  const void* out = nullptr;
};
thread_local Probe* tl_probe = nullptr;
void probe_start(const OpEvent& e) {
  Probe* p = tl_probe;
  if (!p || p->depth++ > 0) return;
  ++p->starts;
  p->name_ok = std::string(e.name()) == "aten::add";
  auto op = e.op();
  p->op_ok = op.has_value() && op->name == "aten::add" && op->overload_name == "Tensor";
  p->in_ok = e.inputs.size() == 3 && e.inputs[0].isTensor() && e.inputs[1].isTensor() && e.inputs[2].isScalar();
  if (p->in_ok) {
    p->in0 = e.inputs[0].toTensor().unsafeGetTensorImpl();
    p->in1 = e.inputs[1].toTensor().unsafeGetTensorImpl();
  }
}
void probe_end(const OpEvent& e) {
  Probe* p = tl_probe;
  if (!p || --p->depth > 0) return;
  ++p->ends;
  p->out_ok = e.outputs && e.outputs->size() == 1 && (*e.outputs)[0].isTensor();
  if (p->out_ok) p->out = (*e.outputs)[0].toTensor().unsafeGetTensorImpl();
}

double item(const at::Tensor& x) { return x.item<double>(); }
}  // namespace

LayoutNote::LayoutNote(const char* file, std::size_t rf, std::size_t ti, std::size_t iv) {
  notes().push_back({file ? file : "", rf, ti, iv});
}

std::string self_check() {
  // (a) every file of lumos sees the same layout as this one
  const std::size_t rf = sizeof(at::RecordFunction), ti = sizeof(c10::TensorImpl), iv = sizeof(c10::IValue);
  for (const Note& n : notes()) {
    if (n.rf != rf || n.ti != ti || n.iv != iv) {
      return "the files of lumos were compiled with different layouts of libtorch objects (" + n.file +
             ": RecordFunction " + std::to_string(n.rf) + ", TensorImpl " + std::to_string(n.ti) + ", IValue " +
             std::to_string(n.iv) + " bytes; lumos_shim.cpp: " + std::to_string(rf) + ", " + std::to_string(ti) +
             ", " + std::to_string(iv) + ")";
    }
  }
  if (depth() != 0) return "";  // inside a transform: nothing more can be checked without disturbing it
  try {
    at::Tensor x = at::full({2}, 1.5, at::TensorOptions().dtype(at::kDouble));
    at::Tensor y = at::full({2}, 2.0, at::TensorOptions().dtype(at::kDouble));

    // (b) lantern's raw pointer is a heap at::Tensor
    {
      void* p = raw(x);
      at::Tensor& back = tensor(p);
      const bool same = static_cast<void*>(&back) == p && back.unsafeGetTensorImpl() == x.unsafeGetTensorImpl();
      if (!same) return "lantern's raw tensor pointer is not what lumos expects (from_raw / make_raw)";
      delete &back;
    }

    // (c) the observer reads the arguments and the result of an operator where libtorch put them
    {
      Probe pr;
      tl_probe = &pr;
      at::Tensor z;
      uint64_t h = observe_begin(&probe_start, &probe_end);
      try {
        z = at::add(x, y);
      } catch (...) {
        observe_end(h);
        tl_probe = nullptr;
        throw;
      }
      observe_end(h);
      tl_probe = nullptr;
      const bool ok = pr.starts == 1 && pr.ends == 1 && pr.name_ok && pr.op_ok && pr.in_ok && pr.out_ok &&
                      pr.in0 == x.unsafeGetTensorImpl() && pr.in1 == y.unsafeGetTensorImpl() &&
                      pr.out == z.unsafeGetTensorImpl() && item(z[0]) == 3.5;
      if (!ok) {
        return "the operator observer does not see the arguments of an operator where libtorch puts them "
               "(at::RecordFunction has another layout: was lumos compiled without NDEBUG, or against other headers?)";
      }
    }

    // (d) functorch levels: wrappers, batched tensors, the stack
    {
      const int64_t lv = push_level(2, 0, 0);
      std::string bad;
      try {
        at::Tensor w = wrap(x, lv);
        auto* tw = maybeGetTensorWrapper(w);
        if (!tw || !tw->level().has_value() || tw->level().value() != lv || depth() != 1 ||
            unwrap(w, lv).unsafeGetTensorImpl() != x.unsafeGetTensorImpl() || std::string(current_transform()) != "grad") {
          bad = "a grad level does not wrap and unwrap a tensor as lumos expects";
        }
      } catch (...) {
        pop_level();
        throw;
      }
      pop_level();
      if (bad.empty() && depth() != 0) bad = "the functorch level stack is not empty after a level was closed";
      if (!bad.empty()) return bad;

      const int64_t lb = push_level(1, 2, 0);
      try {
        at::Tensor b = add_batch_dim(x, 0, lb);
        auto* bi = maybeGetBatchedImpl(b);
        at::Tensor s = at::mul(b, 2.0);  // through libtorch's own batching rule
        at::Tensor r = remove_batch_dim(s, lb, 2, 0);
        if (!bi || bi->level() != lb || bi->bdim() != 0 || b.dim() != 0 || r.dim() != 1 || r.size(0) != 2 ||
            item(r[1]) != 3.0) {
          bad = "a vmap level does not batch a tensor as lumos expects";
        }
      } catch (...) {
        pop_level();
        throw;
      }
      pop_level();
      if (!bad.empty()) return bad;
    }

    // (e) forward mode: a dual tensor carries its tangent at level 0 of a new forward level
    {
      const bool prev = fwd_grad_enabled();
      set_fwd_grad_enabled(true);
      const int64_t fl = fwad_enter();
      std::string bad;
      try {
        at::Tensor d = at::_make_dual(x, y, fl);
        at::Tensor t = at::mul(d, 3.0)._fw_grad(fl);
        if (!t.defined() || item(t[0]) != 6.0 || d._fw_primal(fl)._fw_grad(fl).defined()) {
          bad = "a forward-mode level does not carry tangents as lumos expects";
        }
      } catch (...) {
        fwad_exit(fl);
        set_fwd_grad_enabled(prev);
        throw;
      }
      fwad_exit(fl);
      set_fwd_grad_enabled(prev);
      if (!bad.empty()) return bad;
    }
  } catch (const std::exception& e) {
    std::string w = e.what();
    size_t cut = w.find("\nException raised");
    if (cut != std::string::npos) w.resize(cut);
    return "the self check failed with an error from libtorch: " + w;
  } catch (...) {
    return "the self check failed with an unknown C++ exception";
  }
  return "";
}

}  // namespace lumos_shim
