// lumos shim: the one place where lumos uses what libtorch and lantern (the C++ library of R torch) do not offer as
// a public, stable interface. When a new torch breaks the build or the self check, this header and lumos_shim.cpp
// are the files to adapt; the other files of lumos use the public ATen / autograd interface and the functions below.
//
// What is behind this header (all of it measured with libtorch 2.7.1 as R torch 0.16.3 ships it, and nothing else):
//   1. lantern: from_raw::Tensor() and make_raw::Tensor(), two C++ functions of liblantern that are not part of
//      lantern's C interface. They are declared by hand in lumos_shim.cpp and linked by their mangled names.
//   2. functorch: the level stack (initAndPushDynamicLayer, popDynamicLayerAndDeleteMetadata, getDynamicLayerStack,
//      maybeCurrentDynamicLayer), tensor wrappers (makeTensorWrapper, maybeGetTensorWrapper) and batched tensors
//      (addBatchDim, maybeGetBatchedImpl, makeBatched, unwrapTensorAtLevel). In Python they sit behind
//      torch._C._functorch; libtorch exports them but does not document them.
//   3. forward-mode levels (torch::autograd::ForwardADLevel), the thread-local forward-grad switch
//      (c10::AutogradState) and the tangent accessors of a tensor (_fw_grad, _fw_primal, _set_fw_grad).
//   4. autograd as libtorch's generated code uses it: a Node with SavedVariables, collect_next_edges, set_history,
//      a redispatch below the autograd keys (c10::after_autograd_keyset). torch::autograd::Function<T>, the public
//      way, refuses to run inside functorch transforms, so lumos's own operators cannot use it.
//   5. at::RecordFunction as a tracer: a thread-local observer that sees the arguments and results of every
//      operator. Its inline accessors read the object directly, so the layout this file sees must be the layout
//      libtorch was built with (see NDEBUG below).
//
// NDEBUG. libtorch is a release build. at::RecordFunction has a member that exists only without NDEBUG, and every
// file that calls an operator through the dispatcher creates one on its stack (the dispatcher's call is an inline
// template). A file compiled without NDEBUG would therefore disagree with libtorch about that object. So this
// header defines NDEBUG, must come before any libtorch header, and records the size each file sees;
// lumos_shim::self_check() compares the sizes and then checks against libtorch itself that the observer reads the
// right arguments. A mismatch stops the engine from being used; it is not left to corrupt memory.
#ifndef LUMOS_SHIM_H_
#define LUMOS_SHIM_H_

#ifndef NDEBUG
#ifdef C10_MACROS_MACROS_H_
#error "lumos_shim.h must be included before any libtorch header (it defines NDEBUG to match libtorch's layout)"
#endif
#define NDEBUG
#endif

#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/record_function.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace lumos_shim {

// ---- 1. lantern: tensors cross from R as lantern's raw pointers ----
at::Tensor& tensor(void* raw);         // the tensor behind a raw pointer (not a copy)
void* raw(const at::Tensor& x);        // a new raw pointer, owned by the R object that will wrap it

// ---- 2. functorch levels ----
// type: 1 = vmap, 2 = grad, 3 = jvp; randomness: 0 error, 1 same, 2 different. Returns the level.
int64_t push_level(int type, int64_t batch, int randomness);
void pop_level();                      // nothing when no level is open
int depth();
at::Tensor wrap(const at::Tensor& x, int64_t level);     // x itself when it was made inside the level
at::Tensor unwrap(const at::Tensor& x, int64_t level);   // x itself when it is not a wrapper of the level
at::Tensor add_batch_dim(const at::Tensor& x, int64_t bdim, int64_t level);
// the batch dimension moved to out_dim; a tensor that is not batched at the level is expanded along it
at::Tensor remove_batch_dim(const at::Tensor& x, int64_t level, int64_t batch_size, int64_t out_dim);

// ---- 3. forward mode ----
int64_t fwad_enter();
void fwad_exit(int64_t level);
bool fwd_grad_enabled();
void set_fwd_grad_enabled(bool on);

// ---- 4. an operator with hand-written derivatives ----
// What the autograd kernel of an operator with one tensor result does, written once. `below` computes the value
// (the redispatch under the autograd keys, see below_autograd()). When an input requires grad, a node is attached
// that calls `backward`; when an input carries a tangent, `forward` gives the tangent of the result. Both are
// called with the inputs as the kernel got them (inside a transform: wrappers of that level), so the operators they
// call are differentiated and batched in turn, and both work inside lumos_grad(), lumos_jvp() and lumos_vmap().
struct Derivative {
  std::string name;  // of the node, e.g. "lumos::betainc"
  // inputs, gradient of the result, which inputs need one -> a gradient per input (undefined: none)
  std::function<std::vector<at::Tensor>(const std::vector<at::Tensor>& in, const at::Tensor& g,
                                        const std::vector<bool>& need)> backward;
  // primals, tangents (undefined: none) -> tangent of the result, in the shape of the result
  std::function<at::Tensor(const std::vector<at::Tensor>& primal, const std::vector<at::Tensor>& tangent)> forward;
};
at::Tensor differentiable(Derivative d, const std::vector<at::Tensor>& inputs, const std::function<at::Tensor()>& below);
// the keys an autograd kernel redispatches to: op.redispatch(below_autograd(ks), ...)
c10::DispatchKeySet below_autograd(c10::DispatchKeySet ks);

// Batching rule of an operator that works element by element on tensors that broadcast. For the kernel registered
// under the FuncTorchBatched key: `inputs` as the kernel got them, `call` the operator on plain tensors, `lead` the
// number of dimensions the operator puts in front of the broadcast shape (0, or 1 for a stacked result).
at::Tensor batched_elementwise(const std::vector<at::Tensor>& inputs, int64_t lead,
                               const std::function<at::Tensor(const std::vector<at::Tensor>&)>& call);
// the name of the transform at the top of the level stack ("vmap", "grad", "jvp"), "" outside transforms
const char* current_transform();

// ---- 5. the operator observer of the tape ----
struct OpEvent {
  c10::ArrayRef<const c10::IValue> inputs;               // at the start of the operator
  const std::vector<c10::IValue>* outputs = nullptr;     // at its end
  const char* name() const;                              // "aten::add"
  std::optional<c10::OperatorName> op() const;           // none: an operator without a schema
  const void* fn = nullptr;                              // the at::RecordFunction (read in lumos_shim.cpp only)
};
using OpCallback = void (*)(const OpEvent&);
// every operator this thread calls from now on (nested ones too), until observe_end()
uint64_t observe_begin(OpCallback on_start, OpCallback on_end);
void observe_end(uint64_t handle);

// ---- self check ----
// "" when lumos and the libtorch and lantern that are loaded agree on everything above; else what does not.
// Runs a few small operators; to be called on the R thread, outside any transform.
std::string self_check();

// The sizes a file sees; every file that includes this header registers them when the library is loaded.
struct LayoutNote {
  LayoutNote(const char* file, std::size_t record_function, std::size_t tensor_impl, std::size_t ivalue);
};

}  // namespace lumos_shim

namespace {
const ::lumos_shim::LayoutNote lumos_layout_note_{__FILE__, sizeof(at::RecordFunction), sizeof(c10::TensorImpl),
                                                  sizeof(c10::IValue)};
}

#endif  // LUMOS_SHIM_H_
