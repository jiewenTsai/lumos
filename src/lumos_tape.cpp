// lumos tape (compiled against libtorch): record the aten operators that one
// eager evaluation of an R function calls, then replay them from C++ through
// the dispatcher, so later evaluations make one call from R instead of one per
// operator.
//
// Recording uses a thread-local RecordFunction observer. Only top-level
// operators are kept (operators called inside another operator's kernel are
// part of that kernel). Tensors are tracked by TensorImpl: an input given to
// tape_begin, the output of an earlier operator, or else a constant. An
// operator that reads no input (directly or through earlier operators) is
// folded: only the values that input-dependent operators read are kept, copied
// when they are first read. Input-dependent operators whose results nothing
// uses are dropped. Replay calls each remaining operator boxed through the
// dispatcher under the grad mode of the caller (operators that ran under an
// inner no-grad block stay no-grad), so autograd records the same graph as an
// eager run (first and higher derivatives work as usual).
//
// Like any trace, the tape fixes the control flow of the recording run. As
// RTMB refuses `if` on an advector, the recording fails when the value of an
// input-dependent tensor goes back to R, since R code may branch on it:
// $item() is seen here (aten::item returns a number); as.numeric(), as_array()
// and the other R conversions call no operator, so lumos_tape() guards them on
// the R side with core_tape_is_dyn(). Values read from constants are safe and
// are folded. What cannot be seen at all is a size read in R (length(x),
// dim(x), x$shape): the tape keeps the number. lumos_tape() therefore compares
// the replay with the function at a second point, and again the first time it
// is replayed at input shapes it has not seen (core_tape_run(guard)).
//
// A tensor is recognised by its TensorImpl, and failing that by its storage
// and geometry. The second rule is needed because the factory wrappers that R
// torch calls (torch::zeros_like, ones_like, randn, ...; the unary minus of R
// torch is zeros_like(x) - x) hand back a shallow copy of the operator's
// result whenever something else still holds it, and the recorder does: the
// copy has a new TensorImpl on the same storage. Without the rule the copy was
// taken for a constant (its shape and values frozen) and the operator that
// made it was dropped as unused.

// libtorch is a release build: RecordFunction has debug-only members under
// !NDEBUG, so this file must see the same layout.
#ifndef NDEBUG
#define NDEBUG
#endif
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/record_function.h>
#include <c10/core/GradMode.h>
#include <torch/torch.h>

#include <R_ext/Print.h>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace from_raw {
at::Tensor& Tensor(void* x);
}
namespace make_raw {
void* Tensor(const at::Tensor& x);
}

namespace {

enum ArgKind { A_TENSOR = 0, A_TENSOR_LIST = 1, A_OPT_TENSOR_LIST = 2, A_OTHER = 3 };

struct Arg {
  ArgKind kind = A_OTHER;
  std::vector<int> slots;  // slot ids; -1 for a None entry of an optional tensor list
  c10::IValue other;
  bool written = false;  // the schema says the operator writes into this argument (in place / out=)
};

struct Out {
  ArgKind kind = A_OTHER;  // A_TENSOR, A_TENSOR_LIST, or A_OTHER (not kept)
  std::vector<int> slots;
};

struct Op {
  c10::OperatorHandle handle;
  std::vector<Arg> args;
  std::vector<Out> outs;
  bool no_grad = false;  // grad mode was off for this operator while it was on when the recording began
  bool dyn = false;      // depends on an input (or is random): replayed; otherwise folded into constants
  bool live = true;
  explicit Op(c10::OperatorHandle h) : handle(std::move(h)) {}
};

// Which argument of each operator is cut (see TapeCut), worked out once per (parameter input, latent input)
struct CutPlan {
  std::vector<int> arg;   // per operator: index of the argument to expand/cut, or -1
  std::vector<int> kind;  // per operator: 0 = none, 1 = elementwise, 2 = matmul/mm/bmm
  std::string why;        // non-empty: the tape cannot be cut there (arg is then all -1)
};

// Partition of Tape::ops into outer-invariant prefix ops (depending only on inputs in hoist_mask + constants)
// and remaining suffix ops, worked out once per hoist_mask.
struct ScopePlan {
  int hoist_mask = 0;
  std::vector<size_t> pre_ops;
  std::vector<size_t> suf_ops;
  std::vector<int> bridge_slots;  // slots produced by pre_ops and read by suf_ops or out_slots
  bool suf_writes = false;        // any suf_op mutates a tensor in-place (clone bridge slots on replay)
};

struct Tape {
  std::mutex cut_mu;  // guards cut_plans and scope_plans (several threads replay one tape)
  std::map<std::pair<int, int>, std::shared_ptr<const CutPlan>> cut_plans;
  std::map<int, std::shared_ptr<const ScopePlan>> scope_plans;
  int n_inputs = 0;
  int n_slots = 0;
  // constants: static slots that replayed operators read, or static outputs (folded values)
  std::vector<std::pair<int, at::Tensor>> consts;
  std::vector<Op> ops;      // replayed operators only (after compile)
  int n_recorded = 0;       // operators recorded
  int n_folded = 0;         // static operators folded away
  int n_dead = 0;           // dynamic operators removed as unused
  std::vector<int> out_slots;
  std::vector<char> const_written;  // per const index: a replayed operator writes into it (clone before use)
  std::string error;  // non-empty: the recording cannot be replayed
  // input shapes and dtypes at which the replay has been compared with the function (the first is the recording).
  // Only read and written by core_tape_run / core_tape_seen, which R calls from one thread.
  std::vector<std::vector<std::vector<int64_t>>> seen;
  // recording state
  std::unordered_map<c10::TensorImpl*, int> slot_of;
  std::vector<at::Tensor> keep;  // keep[s] is the tensor of slot s; keeps TensorImpl addresses from being reused
  std::vector<at::Tensor> alias_keep;  // shallow copies recognised by storage: kept for the same reason
  std::unordered_map<const void*, std::vector<int>> slots_of_storage;  // per StorageImpl: the slots on it, oldest first
  std::vector<char> dyn;         // per slot
  std::vector<char> captured;    // per slot: already in consts
  std::unordered_set<const void*> written_storage;  // storages of static tensors that dynamic operators write into
  std::vector<Op> rec;           // all recorded operators
  int depth = 0;
  bool grad_at_begin = true;
};

thread_local Tape* g_rec = nullptr;
thread_local at::CallbackHandle g_handle = 0;

const void* storage_of(const at::Tensor& x) {
  return x.has_storage() ? static_cast<const void*>(x.storage().unsafeGetStorageImpl()) : nullptr;
}

int new_slot(Tape* t, const at::Tensor& x, bool dyn) {
  int s = t->n_slots++;
  t->slot_of[x.unsafeGetTensorImpl()] = s;
  t->keep.push_back(x);
  t->dyn.push_back(dyn ? 1 : 0);
  t->captured.push_back(0);
  if (const void* st = storage_of(x)) t->slots_of_storage[st].push_back(s);
  return s;
}

// the same elements of the same storage, read the same way
bool same_view(const at::Tensor& a, const at::Tensor& b) {
  return a.layout() == at::kStrided && b.layout() == at::kStrided && a.scalar_type() == b.scalar_type() &&
         a.storage_offset() == b.storage_offset() && a.sizes() == b.sizes() && a.strides() == b.strides();
}

int slot_for_input(Tape* t, const at::Tensor& x) {
  auto it = t->slot_of.find(x.unsafeGetTensorImpl());
  if (it != t->slot_of.end()) return it->second;
  // A TensorImpl the recorder has not seen. If it is a shallow copy of a tensor it has seen (same storage, same
  // geometry: see the note at the top), it is that tensor: take the newest slot on the storage with that geometry,
  // which holds the value after any in-place operator.
  if (const void* st = storage_of(x)) {
    auto f = t->slots_of_storage.find(st);
    if (f != t->slots_of_storage.end()) {
      bool any_dyn = false;
      for (auto r = f->second.rbegin(); r != f->second.rend(); ++r) {
        if (same_view(t->keep[*r], x)) {
          t->slot_of[x.unsafeGetTensorImpl()] = *r;
          t->alias_keep.push_back(x);
          return *r;
        }
        any_dyn = any_dyn || t->dyn[*r];
      }
      // shares memory with an input-dependent tensor, but no recorded operator made this view of it: as a constant
      // it would freeze values that depend on the inputs
      if (any_dyn && t->error.empty()) {
        t->error = "an operator read a view of an input-dependent tensor that no recorded operator made";
      }
    }
  }
  return new_slot(t, x, false);  // a constant: data or a tensor made outside the recorded operators
}

// Copy the current value of static slot s into the constants. Called when a dynamic operator first reads it
// (so the value is the one the eager run read: R torch fills some tensors with memcpy after creating them),
// and at the end for static outputs. A static tensor that requires grad keeps its identity.
void capture(Tape* t, int s) {
  if (s < 0 || t->dyn[s] || t->captured[s]) return;
  const at::Tensor& x = t->keep[s];
  const void* st = storage_of(x);
  if (st && t->written_storage.count(st)) {
    t->error = "a constant shares memory with a constant that an input-dependent operator writes into";
    return;
  }
  t->captured[s] = 1;
  t->consts.emplace_back(s, x.requires_grad() ? x : x.detach().clone(at::MemoryFormat::Preserve));
}

bool is_random(const std::string& nm) {
  static const char* pats[] = {"rand", "bernoulli", "normal", "multinomial", "poisson", "uniform",
                               "exponential", "cauchy", "geometric", "dropout", "binomial", "_sample",
                               "_standard_gamma"};  // not "gamma": lgamma, polygamma are deterministic
  for (const char* p : pats)
    if (nm.find(p) != std::string::npos) return true;
  return false;
}

Arg record_arg(Tape* t, const c10::IValue& v) {
  Arg a;
  if (v.isTensor() && v.toTensor().defined()) {
    a.kind = A_TENSOR;
    a.slots.push_back(slot_for_input(t, v.toTensor()));
  } else if (v.isTensorList()) {
    a.kind = A_TENSOR_LIST;
    for (const at::Tensor& x : v.toTensorList()) a.slots.push_back(slot_for_input(t, x));
  } else if (v.isOptionalTensorList()) {
    a.kind = A_OPT_TENSOR_LIST;
    for (const auto& e : v.toOptionalTensorList()) {
      std::optional<at::Tensor> x = e;
      a.slots.push_back(x.has_value() && x->defined() ? slot_for_input(t, *x) : -1);
    }
  } else {
    a.kind = A_OTHER;
    a.other = v;
  }
  return a;
}

std::unique_ptr<at::ObserverContext> on_start(const at::RecordFunction& fn) {
  Tape* t = g_rec;
  if (!t) return nullptr;
  int d = t->depth++;
  if (d > 0 || !t->error.empty()) return nullptr;
  auto name = fn.operator_name();
  if (!name.has_value()) {
    t->error = std::string("operator without a schema: ") + fn.name();
    return nullptr;
  }
  auto h = c10::Dispatcher::singleton().findSchema(*name);
  if (!h.has_value()) {
    t->error = std::string("operator not in the dispatcher: ") + fn.name();
    return nullptr;
  }
  Op op(*h);
  op.no_grad = t->grad_at_begin && !c10::GradMode::is_enabled();
  const auto& sargs = h->schema().arguments();
  size_t i = 0;
  for (const c10::IValue& v : fn.inputs()) {
    Arg a = record_arg(t, v);
    if (i < sargs.size() && sargs[i].alias_info() && sargs[i].alias_info()->isWrite()) a.written = true;
    op.args.push_back(std::move(a));
    ++i;
  }
  op.dyn = is_random(name->name);
  for (const Arg& a : op.args)
    for (int s : a.slots)
      if (s >= 0 && t->dyn[s]) op.dyn = true;
  if (op.dyn) {
    for (const Arg& a : op.args) {
      for (int s : a.slots) {
        if (s < 0 || t->dyn[s]) continue;
        capture(t, s);
        if (a.written) {
          const void* st = storage_of(t->keep[s]);
          if (st) {
            // A constant that was read earlier through another tensor on this storage is already in the constants
            // with the value before the write: the replay would not see the write through it (capture() refuses the
            // other order, a read after the write).
            for (int o : t->slots_of_storage[st]) {
              if (o != s && t->captured[o] && t->error.empty()) {
                t->error = "an input-dependent operator writes into a constant that shares memory with a constant "
                           "read earlier (" + c10::toString(*name) + "); clone() the constant before writing into it";
              }
            }
            t->written_storage.insert(st);
          }
        }
      }
    }
  }
  t->rec.push_back(std::move(op));
  return nullptr;
}

void on_end(const at::RecordFunction& fn, at::ObserverContext*) {
  Tape* t = g_rec;
  if (!t) return;
  int d = --t->depth;
  if (d > 0 || !t->error.empty() || t->rec.empty()) return;
  Op& op = t->rec.back();
  for (const c10::IValue& v : fn.outputs()) {
    Out o;
    if (v.isTensor() && v.toTensor().defined()) {
      o.kind = A_TENSOR;
      o.slots.push_back(new_slot(t, v.toTensor(), op.dyn));
    } else if (v.isTensorList()) {
      o.kind = A_TENSOR_LIST;
      for (const at::Tensor& x : v.toTensorList()) o.slots.push_back(new_slot(t, x, op.dyn));
    } else if (op.dyn && !v.isNone()) {
      // like RTMB refusing `if` on an advector: a value that depends on the inputs went back to R
      t->error = std::string("the value of an input-dependent tensor was read in R (") +
                 c10::toString(op.handle.operator_name()) +
                 "), so the control flow may depend on it; pass it as an input or keep it as a tensor";
    }
    op.outs.push_back(std::move(o));
  }
}

c10::IValue build_arg(const Arg& a, std::vector<at::Tensor>& slots) {
  switch (a.kind) {
    case A_TENSOR:
      return c10::IValue(slots[a.slots[0]]);
    case A_TENSOR_LIST: {
      c10::List<at::Tensor> l;
      l.reserve(a.slots.size());
      for (int s : a.slots) l.push_back(slots[s]);
      return c10::IValue(l);
    }
    case A_OPT_TENSOR_LIST: {
      c10::List<std::optional<at::Tensor>> l;
      l.reserve(a.slots.size());
      for (int s : a.slots) l.push_back(s < 0 ? std::optional<at::Tensor>() : std::optional<at::Tensor>(slots[s]));
      return c10::IValue(l);
    }
    default:
      return a.other;
  }
}

// After recording: static operators are folded (their outputs that replayed operators read are constants);
// dynamic operators whose outputs nothing uses are removed, except those that write in place.
void compile(Tape* t) {
  t->n_recorded = (int)t->rec.size();
  for (int s : t->out_slots) capture(t, s);
  if (!t->error.empty()) return;
  std::vector<char> live(t->n_slots, 0);
  for (int s : t->out_slots) live[s] = 1;
  for (auto it = t->rec.rbegin(); it != t->rec.rend(); ++it) {
    Op& op = *it;
    if (!op.dyn) {
      op.live = false;
      continue;
    }
    // a random operator is kept even when nothing uses its result: it moves the generator, and the replay must leave
    // the generator where the function leaves it
    bool any_write = is_random(op.handle.operator_name().name);
    for (const Arg& a : op.args) any_write = any_write || a.written;
    bool used = any_write;
    for (const Out& o : op.outs)
      for (int s : o.slots) used = used || live[s];
    op.live = used;
    if (used)
      for (const Arg& a : op.args)
        for (int s : a.slots)
          if (s >= 0) live[s] = 1;
  }
  std::unordered_map<int, size_t> const_idx;
  for (size_t k = 0; k < t->consts.size(); ++k) const_idx[t->consts[k].first] = k;
  t->const_written.assign(t->consts.size(), 0);
  for (Op& op : t->rec) {
    if (!op.dyn) {
      ++t->n_folded;
      continue;
    }
    if (!op.live) {
      ++t->n_dead;
      continue;
    }
    for (const Arg& a : op.args) {
      if (!a.written) continue;
      for (int s : a.slots) {
        auto f = const_idx.find(s);
        if (f != const_idx.end()) t->const_written[f->second] = 1;
      }
    }
    t->ops.push_back(std::move(op));
  }
  t->rec.clear();
}

// The sizes and dtype of each input, as kept in Tape::seen.
std::vector<std::vector<int64_t>> shape_sig(const std::vector<at::Tensor>& in) {
  std::vector<std::vector<int64_t>> sg;
  sg.reserve(in.size());
  for (const at::Tensor& x : in) {
    std::vector<int64_t> one(x.sizes().begin(), x.sizes().end());
    one.push_back(-1 - (int64_t)x.scalar_type());
    sg.push_back(std::move(one));
  }
  return sg;
}
// the same test without building the signature (every guarded replay makes it)
bool shape_seen(const Tape* t, const std::vector<at::Tensor>& in) {
  for (const auto& k : t->seen) {
    if (k.size() != in.size()) continue;
    bool same = true;
    for (size_t i = 0; i < in.size() && same; ++i) {
      const auto sz = in[i].sizes();
      const auto& one = k[i];
      same = one.size() == sz.size() + 1 && one.back() == -1 - (int64_t)in[i].scalar_type();
      for (size_t j = 0; j < sz.size() && same; ++j) same = one[j] == sz[j];
    }
    if (same) return true;
  }
  return false;
}
}  // namespace

void* core_tape_begin(const std::vector<void*>& inputs) {
  if (g_rec) throw std::runtime_error("a tape is already recording on this thread");
  auto* t = new Tape();
  t->n_inputs = (int)inputs.size();
  for (void* p : inputs) new_slot(t, from_raw::Tensor(p), true);
  {
    std::vector<at::Tensor> in;
    for (void* p : inputs) in.push_back(from_raw::Tensor(p));
    t->seen.push_back(shape_sig(in));
  }
  t->grad_at_begin = c10::GradMode::is_enabled();
  g_rec = t;
  g_handle = at::addThreadLocalCallback(at::RecordFunctionCallback(&on_start, &on_end)
                                            .needsInputs(true)
                                            .needsOutputs(true)
                                            .scopes({at::RecordScope::FUNCTION}));
  return t;
}

// Stops recording. outputs empty: abandon (the R function failed).
// Returns "" when the tape can be replayed, else the reason it cannot.
std::string core_tape_end(void* h, const std::vector<void*>& outputs) {
  auto* t = static_cast<Tape*>(h);
  if (g_rec == t) {
    at::removeCallback(g_handle);
    g_rec = nullptr;
  }
  if (outputs.empty()) {
    if (t->error.empty()) t->error = "recording abandoned";
  } else if (t->error.empty()) {
    for (void* p : outputs) {
      at::Tensor& y = from_raw::Tensor(p);
      auto it = t->slot_of.find(y.unsafeGetTensorImpl());
      if (it == t->slot_of.end()) {
        t->error = "an output was not made by a recorded operator";
        break;
      }
      t->out_slots.push_back(it->second);
    }
  }
  if (t->error.empty() && t->depth != 0) t->error = "unbalanced operator nesting";
  if (t->error.empty()) compile(t);
  t->slot_of.clear();
  t->keep.clear();
  t->keep.shrink_to_fit();
  t->alias_keep.clear();
  t->alias_keep.shrink_to_fit();
  t->slots_of_storage.clear();
  t->rec.clear();
  t->written_storage.clear();
  return t->error;
}

// Replay on tensors. The tape is only read, so several threads may replay it at once.
// cut (optional): the arguments that depend on input i_par but not on input i_lat, where an operator combines them with
// something that depends on i_lat, are expanded to the shape of that operator's result first. pre gets the tensors as
// they were, wide the expanded ones (part of the graph), so the caller can differentiate the result per element.
// Only for elementwise operators with two tensors; otherwise why says what stopped it and wide stays empty.
struct TapeCut {
  int i_par = 1, i_lat = 2;
  std::vector<at::Tensor> pre, wide;
  std::string why;
};
struct TapeHoist {
  int hoist_mask = 0;
  std::shared_ptr<const void> plan;
  std::vector<at::Tensor> bridge;
};
std::vector<at::Tensor> tape_replay_hoisted(void* h, const std::vector<at::Tensor>& inputs, const TapeHoist* hoist, TapeCut* cut);
std::vector<at::Tensor> tape_replay_cut(void* h, const std::vector<at::Tensor>& inputs, TapeCut* cut) {
  return tape_replay_hoisted(h, inputs, nullptr, cut);
}
std::vector<at::Tensor> tape_replay(void* h, const std::vector<at::Tensor>& inputs) {
  return tape_replay_hoisted(h, inputs, nullptr, nullptr);
}
static std::shared_ptr<const ScopePlan> scope_plan(Tape* t, int hoist_mask) {
  std::lock_guard<std::mutex> lk(t->cut_mu);
  auto& at_key = t->scope_plans[hoist_mask];
  if (at_key) return at_key;
  auto pl = std::make_shared<ScopePlan>();
  pl->hoist_mask = hoist_mask;
  std::vector<int> dep(t->n_slots, 0);
  for (int i = 0; i < t->n_inputs; ++i) dep[i] = i < 30 ? (1 << i) : (1 << 30);
  std::vector<char> by_pre(t->n_slots, 0);
  for (size_t k = 0; k < t->ops.size(); ++k) {
    const Op& op = t->ops[k];
    int all = is_random(op.handle.operator_name().name) ? (1 << 30) : 0;
    for (const Arg& a : op.args) {
      for (int sl : a.slots) {
        if (sl >= 0) {
          all |= dep[sl];
          if (a.written && sl < t->n_inputs) all |= (1 << 30);
        }
      }
    }
    bool pre = (all & ~hoist_mask) == 0;
    if (pre) {
      pl->pre_ops.push_back(k);
      for (const Out& o : op.outs)
        for (int sl : o.slots)
          if (sl >= 0) by_pre[sl] = 1;
    } else {
      pl->suf_ops.push_back(k);
      for (const Arg& a : op.args)
        if (a.written) pl->suf_writes = true;
    }
    for (const Arg& a : op.args)
      if (a.written)
        for (int sl : a.slots)
          if (sl >= 0) dep[sl] |= all;
    for (const Out& o : op.outs)
      for (int sl : o.slots)
        if (sl >= 0) dep[sl] |= all;
  }
  if (!pl->pre_ops.empty()) {
    std::vector<char> used_suf(t->n_slots, 0);
    for (int s : t->out_slots)
      if (s >= 0) used_suf[s] = 1;
    for (size_t k : pl->suf_ops) {
      for (const Arg& a : t->ops[k].args)
        for (int sl : a.slots)
          if (sl >= 0) used_suf[sl] = 1;
    }
    for (int s = 0; s < t->n_slots; ++s)
      if (by_pre[s] && used_suf[s]) pl->bridge_slots.push_back(s);
  }
  at_key = pl;
  return pl;
}
TapeHoist tape_eval_pre(void* h, int hoist_mask, const std::vector<at::Tensor>& hoist_inputs) {
  TapeHoist out;
  if (!h || hoist_mask == 0) return out;
  auto* t = static_cast<Tape*>(h);
  if (!t->error.empty()) throw std::runtime_error("tape cannot be replayed: " + t->error);
  auto pl = scope_plan(t, hoist_mask);
  out.hoist_mask = hoist_mask;
  out.plan = pl;
  if (pl->pre_ops.empty()) return out;
  std::vector<at::Tensor> slots(t->n_slots);
  for (int i = 0; i < t->n_inputs && i < (int)hoist_inputs.size(); ++i)
    if (i < 30 && (hoist_mask & (1 << i))) slots[i] = hoist_inputs[i];
  for (size_t k = 0; k < t->consts.size(); ++k) {
    const auto& c = t->consts[k];
    slots[c.first] = t->const_written[k] ? c.second.clone(at::MemoryFormat::Preserve) : c.second;
  }
  torch::jit::Stack stack;
  for (size_t op_idx : pl->pre_ops) {
    const Op& op = t->ops[op_idx];
    stack.clear();
    stack.reserve(op.args.size());
    for (const Arg& a : op.args) stack.push_back(build_arg(a, slots));
    try {
      if (op.no_grad) {
        c10::NoGradGuard ng;
        op.handle.callBoxed(&stack);
      } else {
        op.handle.callBoxed(&stack);
      }
    } catch (const std::exception& e) {
      std::string msg = e.what();
      size_t pos = msg.find("\nException raised");
      if (pos != std::string::npos) msg.resize(pos);
      throw std::runtime_error(msg + " [tape pre operator " + std::to_string(op_idx + 1) + ": " +
                               c10::toString(op.handle.operator_name()) + "]");
    }
    size_t n = std::min(stack.size(), op.outs.size());
    for (size_t k = 0; k < n; ++k) {
      const Out& o = op.outs[k];
      if (o.kind == A_TENSOR) {
        slots[o.slots[0]] = stack[k].toTensor();
      } else if (o.kind == A_TENSOR_LIST) {
        auto l = stack[k].toTensorList();
        for (size_t j = 0; j < o.slots.size() && j < l.size(); ++j) slots[o.slots[j]] = l.get(j);
      }
    }
  }
  out.bridge.reserve(pl->bridge_slots.size());
  for (int s : pl->bridge_slots) out.bridge.push_back(slots[s]);
  return out;
}
std::vector<double> core_tape_scope_info(void* h, int hoist_mask) {
  auto* t = static_cast<Tape*>(h);
  auto pl = scope_plan(t, hoist_mask);
  return {(double)pl->pre_ops.size(), (double)pl->suf_ops.size(), (double)pl->bridge_slots.size()};
}
static std::shared_ptr<const CutPlan> cut_plan(Tape* t, int i_par, int i_lat) {
  std::lock_guard<std::mutex> lk(t->cut_mu);
  auto& at_key = t->cut_plans[{i_par, i_lat}];
  if (at_key) return at_key;
  auto pl = std::make_shared<CutPlan>();
  pl->arg.assign(t->ops.size(), -1);
  pl->kind.assign(t->ops.size(), 0);
  std::vector<int> dep(t->n_slots, 0);
  for (int i = 0; i < t->n_inputs && i < 30; ++i) dep[i] = 1 << i;
  const int P = 1 << i_par, U = 1 << i_lat;
  for (size_t k = 0; k < t->ops.size() && pl->why.empty(); ++k) {
    const Op& op = t->ops[k];
    int all = 0, n_site = 0, cut_arg = -1;
    for (const Arg& a : op.args)
      for (int sl : a.slots)
        if (sl >= 0) all |= dep[sl];
    if (all & U)
      for (size_t j = 0; j < op.args.size(); ++j)
        for (int sl : op.args[j].slots)
          if (sl >= 0 && (dep[sl] & P) && !(dep[sl] & U)) {
            ++n_site;
            cut_arg = (int)j;
          }
    if (n_site > 0) {
      std::string nm = c10::toString(op.handle.operator_name());
      bool base_ok = n_site == 1 && cut_arg < 2 && op.args.size() >= 2 && op.args[0].kind == A_TENSOR &&
                     op.args[1].kind == A_TENSOR && !op.args[0].written && !op.args[1].written;
      bool is_ew = base_ok &&
                   (nm == "aten::sub.Tensor" || nm == "aten::add.Tensor" || nm == "aten::mul.Tensor" || nm == "aten::div.Tensor");
      bool is_mm = base_ok && op.args.size() == 2 && op.outs.size() == 1 && op.outs[0].kind == A_TENSOR &&
                   (nm == "aten::matmul" || nm == "aten::mm" || nm == "aten::bmm");
      if (!is_ew && !is_mm) {
        pl->why = "operator " + nm + " is not an elementwise or matmul operator of two tensors";
      } else {
        pl->arg[k] = cut_arg;
        pl->kind[k] = is_ew ? 1 : 2;
      }
    }
    for (const Arg& a : op.args)
      if (a.written)
        for (int sl : a.slots)
          if (sl >= 0) dep[sl] |= all;
    for (const Out& o : op.outs)
      for (int sl : o.slots) dep[sl] |= all;
  }
  if (!pl->why.empty()) {
    pl->arg.assign(t->ops.size(), -1);
    pl->kind.assign(t->ops.size(), 0);
  }
  at_key = pl;
  return pl;
}
std::vector<at::Tensor> tape_replay_hoisted(void* h, const std::vector<at::Tensor>& inputs, const TapeHoist* hoist, TapeCut* cut) {
  auto* t = static_cast<Tape*>(h);
  if (!t->error.empty()) throw std::runtime_error("tape cannot be replayed: " + t->error);
  if ((int)inputs.size() != t->n_inputs) throw std::runtime_error("tape: wrong number of inputs");
  std::shared_ptr<const CutPlan> plan;
  if (cut) {
    plan = cut_plan(t, cut->i_par, cut->i_lat);
    cut->why = plan->why;
  }
  std::shared_ptr<const ScopePlan> spl;
  if (hoist && hoist->plan) {
    spl = std::static_pointer_cast<const ScopePlan>(hoist->plan);
    if (spl->pre_ops.empty()) spl.reset();
  }
  std::vector<at::Tensor> slots(t->n_slots);
  for (int i = 0; i < t->n_inputs; ++i) slots[i] = inputs[i];
  for (size_t k = 0; k < t->consts.size(); ++k) {
    const auto& c = t->consts[k];
    // a constant that a replayed operator writes into gets a fresh copy, so replays do not see each other
    slots[c.first] = t->const_written[k] ? c.second.clone(at::MemoryFormat::Preserve) : c.second;
  }
  if (spl) {
    for (size_t j = 0; j < spl->bridge_slots.size(); ++j) {
      int s = spl->bridge_slots[j];
      slots[s] = spl->suf_writes ? hoist->bridge[j].clone(at::MemoryFormat::Preserve) : hoist->bridge[j];
    }
  }
  torch::jit::Stack stack;
  const size_t n_run = spl ? spl->suf_ops.size() : t->ops.size();
  for (size_t run_i = 0; run_i < n_run; ++run_i) {
    const size_t op_idx = spl ? spl->suf_ops[run_i] : run_i;
    const Op& op = t->ops[op_idx];
    stack.clear();
    stack.reserve(op.args.size());
    const int cut_arg = plan ? plan->arg[op_idx] : -1;
    const int cut_kind = plan ? plan->kind[op_idx] : 0;
    if (cut_arg >= 0 && cut_kind == 2) {
      // Matrix product cut (aten::matmul / aten::mm / aten::bmm): expand the P-only factor per (unit, node, ...)
      // while keeping pre broadcast-compatible with wide so rows_setup can map wide back to pre.
      const at::Tensor& a0 = slots[op.args[cut_arg].slots[0]];
      const at::Tensor& b0 = slots[op.args[1 - cut_arg].slots[0]];
      auto run_mm_cut = [&]() -> at::Tensor {
        at::Tensor pre_v, w, out;
        if (cut_arg == 1) {
          // b0 @ a0
          if (b0.dim() >= 2 && a0.dim() >= 2) {
            auto b_batch = b0.sizes().slice(0, b0.dim() - 2);
            auto a_batch = a0.sizes().slice(0, a0.dim() - 2);
            auto out_batch = at::infer_size(a_batch, b_batch);
            std::vector<int64_t> wide_sz(out_batch.begin(), out_batch.end());
            wide_sz.push_back(b0.size(-2));
            wide_sz.push_back(b0.size(-1));
            wide_sz.push_back(a0.size(-1));
            pre_v = a0.unsqueeze(-3);
            w = pre_v.expand(wide_sz);
            out = at::matmul(b0.unsqueeze(-2), w).squeeze(-2);
          } else if (b0.dim() >= 1 && a0.dim() == 1) {
            pre_v = a0;
            w = pre_v.expand(b0.sizes());
            out = (b0 * w).sum(-1);
          } else {
            // b0.dim() == 1 && a0.dim() >= 2
            pre_v = a0;
            w = pre_v.expand(a0.sizes());
            out = at::matmul(b0, w);
          }
        } else {
          // cut_arg == 0: a0 @ b0
          if (a0.dim() >= 2 && b0.dim() >= 2) {
            auto a_batch = a0.sizes().slice(0, a0.dim() - 2);
            auto b_batch = b0.sizes().slice(0, b0.dim() - 2);
            auto out_batch = at::infer_size(a_batch, b_batch);
            std::vector<int64_t> wide_sz(out_batch.begin(), out_batch.end());
            wide_sz.push_back(b0.size(-1));
            wide_sz.push_back(a0.size(-2));
            wide_sz.push_back(a0.size(-1));
            pre_v = a0.unsqueeze(-3);
            w = pre_v.expand(wide_sz);
            out = at::matmul(w, b0.transpose(-2, -1).unsqueeze(-1)).squeeze(-1).transpose(-2, -1);
          } else if (a0.dim() == 1 && b0.dim() >= 2) {
            pre_v = a0.unsqueeze(-1);
            w = pre_v.expand(b0.sizes());
            out = (w * b0).sum(-2);
          } else if (a0.dim() >= 2 && b0.dim() == 1) {
            pre_v = a0;
            w = pre_v.expand(a0.sizes());
            out = at::matmul(w, b0);
          } else {
            // 1D @ 1D
            pre_v = a0;
            w = pre_v.expand(b0.sizes());
            out = (w * b0).sum(-1);
          }
        }
        cut->pre.push_back(pre_v);
        cut->wide.push_back(w);
        return out;
      };
      try {
        if (op.no_grad) {
          c10::NoGradGuard ng;
          slots[op.outs[0].slots[0]] = run_mm_cut();
        } else {
          slots[op.outs[0].slots[0]] = run_mm_cut();
        }
      } catch (const std::exception& e) {
        std::string msg = e.what();
        size_t pos = msg.find("\nException raised");
        if (pos != std::string::npos) msg.resize(pos);
        throw std::runtime_error(msg + " [tape operator " + std::to_string(op_idx + 1) + ": " +
                                 c10::toString(op.handle.operator_name()) + "]");
      }
      continue;
    }
    for (const Arg& a : op.args) stack.push_back(build_arg(a, slots));
    if (cut_arg >= 0) {
      const at::Tensor& a0 = slots[op.args[cut_arg].slots[0]];
      const at::Tensor& b0 = slots[op.args[1 - cut_arg].slots[0]];
      at::Tensor w = a0.expand(at::infer_size(a0.sizes(), b0.sizes()));
      cut->pre.push_back(a0);
      cut->wide.push_back(w);
      stack[cut_arg] = c10::IValue(w);
    }
    try {
      if (op.no_grad) {
        c10::NoGradGuard ng;
        op.handle.callBoxed(&stack);
      } else {
        op.handle.callBoxed(&stack);
      }
    } catch (const std::exception& e) {
      std::string msg = e.what();
      size_t cut = msg.find("\nException raised");
      if (cut != std::string::npos) msg.resize(cut);
      throw std::runtime_error(msg + " [tape operator " + std::to_string(&op - t->ops.data() + 1) + ": " +
                               c10::toString(op.handle.operator_name()) + "]");
    }
    size_t n = std::min(stack.size(), op.outs.size());
    for (size_t k = 0; k < n; ++k) {
      const Out& o = op.outs[k];
      if (o.kind == A_TENSOR) {
        slots[o.slots[0]] = stack[k].toTensor();
      } else if (o.kind == A_TENSOR_LIST) {
        auto l = stack[k].toTensorList();
        for (size_t j = 0; j < o.slots.size() && j < l.size(); ++j) slots[o.slots[j]] = l.get(j);
      }
    }
  }
  std::vector<at::Tensor> res;
  for (int s : t->out_slots) res.push_back(slots[s]);
  return res;
}

// Has the replay been compared with the function at the shapes and dtypes of these inputs? mark: now it has.
bool core_tape_seen(void* h, const std::vector<void*>& inputs, bool mark) {
  auto* t = static_cast<Tape*>(h);
  std::vector<at::Tensor> in;
  for (void* p : inputs) in.push_back(from_raw::Tensor(p));
  if (shape_seen(t, in)) return true;
  if (mark) t->seen.push_back(shape_sig(in));
  return false;
}

// guard: when the inputs have shapes or dtypes at which the replay has not been compared with the function, nothing is
// run and *unseen is set (lumos_tape() then makes the comparison; a size read in R during the recording is a number in
// the tape, and a replay at another size can be wrong without an error).
std::vector<void*> core_tape_run(void* h, const std::vector<void*>& inputs, bool guard, bool* unseen) {
  std::vector<at::Tensor> in;
  for (void* p : inputs) in.push_back(from_raw::Tensor(p));
  std::vector<void*> res;
  if (unseen) *unseen = false;
  if (guard) {
    if (!shape_seen(static_cast<Tape*>(h), in)) {
      if (unseen) *unseen = true;
      return res;
    }
  }
  for (const at::Tensor& y : tape_replay(h, in)) res.push_back(make_raw::Tensor(y));
  return res;
}

// While recording on this thread: 1 if x depends on the inputs, 0 if not, -1 if not recording.
int core_tape_is_dyn(void* x) {
  Tape* t = g_rec;
  if (!t) return -1;
  const at::Tensor& v = from_raw::Tensor(x);
  auto it = t->slot_of.find(v.unsafeGetTensorImpl());
  if (it != t->slot_of.end()) return t->dyn[it->second] ? 1 : 0;
  // not a tensor the recorder has seen: it still depends on the inputs when it shares memory with one that does
  // (a shallow copy, see slot_for_input)
  if (const void* st = storage_of(v)) {
    auto f = t->slots_of_storage.find(st);
    if (f != t->slots_of_storage.end())
      for (int s : f->second)
        if (t->dyn[s]) return 1;
  }
  return 0;
}

void core_tape_free(void* h) {
  auto* t = static_cast<Tape*>(h);
  // freed while still recording on this thread (should not happen after lumos_tape's on.exit): take the callback off
  // first, or it would read freed memory on every later op
  if (g_rec == t) {
    at::removeCallback(g_handle);
    g_rec = nullptr;
  }
  delete t;
}

std::vector<double> core_tape_info(void* h) {
  auto* t = static_cast<Tape*>(h);
  return {(double)t->ops.size(), (double)t->consts.size(), (double)t->n_slots, t->error.empty() ? 1.0 : 0.0,
          (double)t->n_recorded, (double)t->n_folded, (double)t->n_dead};
}

std::vector<std::string> core_tape_ops(void* h) {
  auto* t = static_cast<Tape*>(h);
  std::vector<std::string> r;
  std::vector<char> is_const(t->n_slots, 0);
  for (auto& c : t->consts) is_const[c.first] = 1;
  for (const Op& op : t->ops) {
    std::string d = c10::toString(op.handle.operator_name()) + " |";
    for (const Arg& a : op.args) {
      if (a.kind == A_OTHER) {
        d += " other";
      } else {
        d += a.kind == A_TENSOR ? " t" : " list";
        if (a.written) d += "!";
        for (int sl : a.slots)
          d += ":" + std::to_string(sl) + (sl >= 0 && is_const[sl] ? "c" : (sl >= 0 && sl < t->n_inputs ? "i" : ""));
      }
    }
    d += " ->";
    for (const Out& o : op.outs)
      for (int sl : o.slots) d += " " + std::to_string(sl);
    r.push_back(d);
  }
  return r;
}

// Where the tape first combines tensors that depend on input i_par but not on input i_lat with tensors that depend on
// i_lat. One line per such argument: operator number, operator name, argument number, slot. Used to see whether the
// log joint density can be differentiated row by row (per element of those tensors) instead of per parameter.
std::vector<int> tape_dep_mask(const void* h) {
  auto* t = static_cast<const Tape*>(h);
  std::vector<int> m(t->n_slots, 0);
  for (int i = 0; i < t->n_inputs && i < 30; ++i) m[i] = 1 << i;
  for (const Op& op : t->ops) {
    int all = 0;
    for (const Arg& a : op.args)
      for (int sl : a.slots)
        if (sl >= 0) all |= m[sl];
    for (const Arg& a : op.args)
      if (a.written)
        for (int sl : a.slots)
          if (sl >= 0) m[sl] |= all;
    for (const Out& o : op.outs)
      for (int sl : o.slots) m[sl] |= all;
  }
  return m;
}
std::vector<std::string> core_tape_frontier(void* h, int i_par, int i_lat) {
  auto* t = static_cast<Tape*>(h);
  std::vector<int> m = tape_dep_mask(h);
  // masks must be those before each operator runs, so walk again
  std::vector<int> cur(t->n_slots, 0);
  for (int i = 0; i < t->n_inputs && i < 30; ++i) cur[i] = 1 << i;
  std::vector<std::string> r;
  int P = 1 << i_par, U = 1 << i_lat;
  for (size_t k = 0; k < t->ops.size(); ++k) {
    const Op& op = t->ops[k];
    int all = 0;
    for (const Arg& a : op.args)
      for (int sl : a.slots)
        if (sl >= 0) all |= cur[sl];
    if (all & U)
      for (size_t j = 0; j < op.args.size(); ++j)
        for (int sl : op.args[j].slots)
          if (sl >= 0 && (cur[sl] & P) && !(cur[sl] & U))
            r.push_back(std::to_string(k + 1) + " " + c10::toString(op.handle.operator_name()) + " arg " +
                        std::to_string(j) + " slot " + std::to_string(sl) + (op.args[j].written ? " written" : "") +
                        (op.args[j].kind == A_TENSOR ? "" : " list"));
    for (const Arg& a : op.args)
      if (a.written)
        for (int sl : a.slots)
          if (sl >= 0) cur[sl] |= all;
    for (const Out& o : op.outs)
      for (int sl : o.slots) cur[sl] |= all;
  }
  return r;
}
