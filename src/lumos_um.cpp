// Unit marginal (compiled against libtorch). The caller records, per chunk of units, the log joint density of each
// unit at given latent values (lumos_tape). This file integrates the latent values out and differentiates the result:
//
//   u^    = argmax_u log p(y_i, u | p, psi)     Newton, without graph
//   u, L  = k more Newton steps with graph, and the Cholesky factor of minus the Hessian there
//   f     = - sum_i { logsumexp_q [ log p(y_i, u + L^-T z_q) + log w_q ] - log|L| }
//
// With several components (latent classes) per unit, each has its own log joint density, mode and nodes, and the
// integrals are added: f = - sum_i logsumexp_c { ... }.
//
// After k steps the first 2^k - 1 derivatives of (u, L) in (p, psi) are right: k = 0 for values, 1 for gradients,
// 2 for Hessians and for the derivative of a log determinant. Every derivative is libtorch autograd.
// The sum over units is split into chunks, each chunk's graph is freed when its derivatives are done, and the chunks
// run on several threads. Results are added in chunk order, so they do not depend on the number of threads.
// lantern's raw pointers and the NDEBUG that the layout of libtorch's objects needs: lumos_shim.h, which comes first
#include "lumos_shim.h"

#include <ATen/Parallel.h>
#include <torch/csrc/autograd/autograd.h>

#include <chrono>

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <limits>
#include <thread>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {
std::mutex g_um_log_mu;
std::vector<std::string> g_um_log_buf;
void um_log(const std::string& s) {
  std::lock_guard<std::mutex> lk(g_um_log_mu);
  g_um_log_buf.push_back(s);
}
}  // namespace

// measurement only (LUMOS_UM_TIME): wall time of each um_eval_vec call, and the solve_mode share summed over chunks
static bool um_time_on() {
  static bool on = std::getenv("LUMOS_UM_TIME") != nullptr;
  return on;
}
static double um_now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static std::atomic<long long> um_tsec[8];  // CPU microseconds summed over threads, by section
struct UmTick {
  int k;
  double t0;
  explicit UmTick(int k_) : k(k_), t0(um_time_on() ? um_now() : 0) {}
  void lap(int k2) {
    if (!um_time_on()) return;
    double t = um_now();
    um_tsec[k] += (long long)((t - t0) * 1e6);
    k = k2;
    t0 = t;
  }
  ~UmTick() { lap(k); }
};
std::vector<std::string> core_um_take_msgs() {
  std::lock_guard<std::mutex> lk(g_um_log_mu);
  std::vector<std::string> out;
  out.swap(g_um_log_buf);
  return out;
}
#include <mutex>
#include <stdexcept>
#include <string>
#include <functional>
#include <thread>
#include <vector>

std::vector<at::Tensor> tape_replay(void* h, const std::vector<at::Tensor>& inputs);
std::vector<std::string> core_tape_frontier(void* h, int i_par, int i_lat);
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
TapeHoist tape_eval_pre(void* h, int hoist_mask, const std::vector<at::Tensor>& hoist_inputs);
std::vector<at::Tensor> tape_replay_hoisted(void* h, const std::vector<at::Tensor>& inputs, const TapeHoist* hoist, TapeCut* cut);
std::vector<at::Tensor> tape_replay_cut(void* h, const std::vector<at::Tensor>& inputs, TapeCut* cut);
std::vector<std::string> core_tape_ops(void* h);

namespace {
using at::Tensor;
using Vec = std::vector<Tensor>;

static bool um_hoist_on() { return std::getenv("LUMOS_NO_HOIST") == nullptr; }

// Row indices of chunks that came out equal are kept once (they depend on the number of units of the chunk and, through
// which gradients are zero, possibly on the data: equal ones are found by comparing, not assumed)
struct RowsPool {
  std::mutex mu;
  std::atomic<int> outer{0};  // row by row Hessian in p: 0 not tried, 1 usable, -1 not usable
  std::string outer_why;      // first recorded reason why outer rows_hess fell back (guarded by mu)
  std::atomic<int> couple[2] = {{-1}, {-1}};  // per input (p, psi): elements of one cell couple (-1 not known, 0 no, 1 yes)
  std::vector<std::vector<Vec>> sets;
};
struct Comp {
  void *one, *all;   // tapes of (p, psi, u[q, n, d]) -> log joint [n, q] (or [q, n, C, d] -> [n, C, q] when n_class > 1)
  int64_t n_class = 1;  // > 1: single vectorized tape returning [n, n_class, q]
  Vec dat;           // further inputs of the tapes after (p, psi, u): this chunk's rows of the data (views), or none
  Tensor u;          // last mode [n, d] (or [n, C, d] when n_class > 1)
  Tensor p_at, psi_at;  // where u was solved
  // derivatives in psi row by row (rows_hess)
  int rows_state = 0;  // 0 not tried, 1 usable, -1 not usable
  // the same question for the coloured sparse Hessian (um_eval_sparse_hess_cpr), which holds the nodes fixed
  // without derive_rows: 0 not tried, 2 accurate, -1 not accurate
  int cpr_rows_state = 0;
  std::string rows_why;
  std::string outer_why;
  std::shared_ptr<RowsPool> pool;  // shared by the chunks of a marginal made with the data as inputs, or null
  // per cut tensor, before it is spread over the nodes: the place of every element [E], column of psi [R, m], d/dpsi [R, m]
  Vec rows_ridx, rows_pcol, rows_pjac;
  // p only: tensors whose shape differs from the main one. Their pairs are taken with one pass per parameter they carry
  std::vector<char> rows_odd;
  Vec rows_pJ;  // d/dp of an odd tensor before it is spread [R, K], undefined for the others
  // psi only: a cut tensor is a nonlinear elementwise function of psi (each element reads one element of psi, e.g. exp(la)[item]).
  // Its d/dpsi is then taken again at every call, in the graph, and the curvature sum dF/dh * h'' is added (exact, by AD)
  bool rows_nonlin = false;
  std::vector<char> rows_nonlin_b;  // per cut tensor: nonlinear in psi (only these get d/dpsi and h'' again at each call)
  std::vector<int64_t> rows_slots;  // per cut tensor: elements per unit and node (1 for the usual [n, Q] tensors)
  // Colours of the places of a tensor with several elements per cell (slots > 1): places of one colour never couple with
  // the same place of any tensor, so one backward pass per colour gives every pair (one per place before). Per cut tensor b:
  // the colour of each place [slots] (undefined: one pass per place), and per colour k and tensor d the place of b in colour
  // k that couples with each place of d, or -1 [slots of d], at k * B + d.
  Vec rows_scol;
  std::vector<int64_t> rows_ncol;
  std::vector<Vec> rows_partner;
  bool rows_red = false;  // all cut tensors spread the same way: the pair sums can be taken after summing over the nodes
  Vec rows_cell, rows_col, rows_jac;  // per cut tensor: unit * Q + node [E], column of psi [E, m] (K: none), d/dpsi [E, m]
};
struct Chunk {
  std::vector<Comp> comps;
  Tensor z, logw;  // [n, d, Q], [n or 1, Q]
  // Defined: z holds a point set in (0, 1), [1, d, Q], and every unit moves it by its own shift [n, d] (modulo 1). The
  // normal nodes of the chunk are made when the chunk is worked on and dropped after, so no node is kept per unit.
  Tensor shift;
  double shift_scale = 1.0;  // scale multiplier on standard normal nodes (> 1 widens proposal tails)
  int64_t start = 0, n = 0;  // units of this chunk (set by core_um_new_data)
  Tensor wm;       // undefined: one node set. [M]: Q = M * K nodes in M sets (set after set); the integral becomes
                   // sum_m wm[m] logsumexp_k (...), which is the ELBO with K = 1 and an importance-weighted objective otherwise
};
// Makes the nodes of a chunk with shifts for as long as it lives: z = s * qnorm(frac(base + shift)), and the weights
// logw - log (phi(z / s) / s^d).
struct ChunkNodes {
  Chunk& c;
  Tensor z0, w0;
  explicit ChunkNodes(Chunk& ch) : c(ch) {
    if (!c.shift.defined()) return;
    at::NoGradGuard ng;
    z0 = c.z;
    w0 = c.logw;
    Tensor u = (z0 + c.shift.unsqueeze(2)).frac().clamp(1e-12, 1 - 1e-12);
    Tensor z_std = (2 * u - 1).erfinv() * std::sqrt(2.0);
    double s = c.shift_scale;
    c.z = s == 1.0 ? z_std : z_std * s;
    c.logw = w0 + 0.5 * z_std.pow(2).sum(1) + 0.5 * z_std.size(1) * std::log(2 * M_PI) +
             (s == 1.0 ? 0.0 : z_std.size(1) * std::log(s));
  }
  ~ChunkNodes() {
    if (!c.shift.defined()) return;
    c.z = z0;
    c.logw = w0;
  }
};
struct Marginal {
  void* extra;  // tape of (p, psi) -> scalar added to f, or null
  std::vector<Chunk> chunks;
};

// inputs of a component's tape
Vec in3(const Comp& c, const Tensor& p, const Tensor& psi, const Tensor& u) {
  Vec v{p, psi, u};
  v.insert(v.end(), c.dat.begin(), c.dat.end());
  return v;
}

// Runs `work` on n threads (the calling thread is one of them) with libtorch intra-op threads set to 1 meanwhile,
// where libtorch lets that be done (ThreadCountGuard below).
//
// The other n - 1 threads come from a pool that lives as long as the library and sleeps on a condition variable
// between jobs. Making threads anew for every call cost about as much as the call itself when a sampler calls here
// every few milliseconds (TE343, TE344). A call made while the pool is busy (a nested call), or in a process forked
// after the pool was made, runs on fresh threads as before. `work` must not throw: the callers
// catch inside it; anything that escapes is rethrown here after every thread has finished.
struct Pool {
  std::mutex mu;
  std::condition_variable cv_job, cv_done;
  std::vector<std::thread> workers;
  std::function<void()>* job = nullptr;
  std::atomic<uint64_t> gen{0};
  int want = 0;                 // workers that take part in the current job
  std::atomic<int> left{0};     // workers of the current job not yet done
  std::exception_ptr err;
  bool stop = false;
  std::atomic<bool> busy{false};
  pid_t pid = 0;

  void loop(int id) {
    uint64_t seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(mu);
        cv_job.wait(lk, [&] { return stop || gen.load(std::memory_order_acquire) != seen; });
      }
      std::function<void()>* f;
      int w;
      {
        std::lock_guard<std::mutex> lk(mu);
        if (stop) return;
        seen = gen.load(std::memory_order_acquire);
        f = job;
        w = want;
      }
      if (id < w) {
        try {
          (*f)();
        } catch (...) {
          std::lock_guard<std::mutex> lk(mu);
          if (!err) err = std::current_exception();
        }
        if (left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          std::lock_guard<std::mutex> lk(mu);
          cv_done.notify_one();
        }
      }
    }
  }
  void grow(int n) {  // n workers at least
    while ((int)workers.size() < n) {
      int id = (int)workers.size();
      workers.emplace_back([this, id] { loop(id); });
    }
  }
  void shutdown() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
    }
    cv_job.notify_all();
    for (auto& t : workers)
      if (t.joinable()) t.join();
    workers.clear();
  }
};
Pool* g_pool = nullptr;
std::mutex g_pool_mu;

Pool* pool_get() {
  std::lock_guard<std::mutex> lk(g_pool_mu);
  if (g_pool && g_pool->pid != getpid()) g_pool = nullptr;  // forked child: the workers are not here; leave the copy
  if (!g_pool) {
    g_pool = new Pool();
    g_pool->pid = getpid();
  }
  return g_pool;
}

// Can the number of libtorch intra-op threads be changed and changed back?
// With the OpenMP backend (Linux, Windows) yes. With the native thread pool (the libtorch of R torch on macOS) the
// number is fixed by the first at::set_num_threads() call or the first parallel operator, whichever comes first:
// every later call with another number only prints "Cannot set number of intraop threads ..." to stderr (35 lines
// for one fit with threads = 4), and a call that does come first cannot be undone, which would leave the whole
// session on one thread. So with the native pool the number is never touched. The backend is read from
// at::get_parallel_info(), which sets nothing. An unknown backend is tried once, and the answer is kept.
int threads_settable() {
  static std::atomic<int> state{-1};
  int s = state.load(std::memory_order_acquire);
  if (s >= 0) return s;
  const std::string info = at::get_parallel_info();
  if (info.find("ATen parallel backend: OpenMP") != std::string::npos) {
    s = 1;
  } else if (info.find("ATen parallel backend: native thread pool") != std::string::npos) {
    s = 0;
  } else {
    const int prev = at::get_num_threads(), want = prev == 1 ? 2 : 1;
    at::set_num_threads(want);
    s = at::get_num_threads() == want ? 1 : 0;
    if (s) at::set_num_threads(prev);
  }
  state.store(s, std::memory_order_release);
  return s;
}

// libtorch intra-op threads set to 1 while lumos's own threads run, where that can be done (threads_settable()).
// Where it cannot (macOS), the operators inside the workers may still use the intra-op pool; the results do not
// depend on that, since they are added in chunk order.
struct ThreadCountGuard {
  int prev = 1;
  bool active = false;
  ThreadCountGuard() {
    if (!threads_settable()) return;
    prev = at::get_num_threads();
    if (prev == 1) return;
    at::set_num_threads(1);
    active = true;
  }
  ~ThreadCountGuard() {
    if (active) at::set_num_threads(prev);
  }
};

// fresh threads per call (nested calls)
template <class F>
void run_threads_fresh(int n, F& work) {
  std::vector<std::thread> pool;
  std::exception_ptr err;
  std::mutex mu;
  auto safe = [&] {
    try {
      work();
    } catch (...) {
      std::lock_guard<std::mutex> lk(mu);
      if (!err) err = std::current_exception();
    }
  };
  {
    ThreadCountGuard g;
    pool.reserve(n);
    try {
      for (int t = 0; t < n; ++t) pool.emplace_back(safe);
    } catch (...) {
      for (auto& t : pool) t.join();
      throw;
    }
    for (auto& t : pool) t.join();
  }
  if (err) std::rethrow_exception(err);
}
template <class F>
void run_threads(int n, F& work) {
  if (n <= 1) {
    work();
    return;
  }
  Pool* p = pool_get();
  bool expected = false;
  if (!p->busy.compare_exchange_strong(expected, true)) {
    run_threads_fresh(n, work);
    return;
  }
  struct Release {
    Pool* p;
    ~Release() { p->busy.store(false); }
  } rel{p};
  std::function<void()> f = [&work] { work(); };
  ThreadCountGuard g;
  {
    std::lock_guard<std::mutex> lk(p->mu);
    p->grow(n - 1);
    p->job = &f;
    p->want = n - 1;
    p->err = nullptr;
    p->left.store(n - 1, std::memory_order_release);
    p->gen.fetch_add(1, std::memory_order_acq_rel);
  }
  p->cv_job.notify_all();
  std::exception_ptr mine;
  try {
    work();
  } catch (...) {
    mine = std::current_exception();
  }
  {
    std::unique_lock<std::mutex> lk(p->mu);
    p->cv_done.wait(lk, [&] { return p->left.load(std::memory_order_acquire) == 0; });
    p->job = nullptr;
  }
  if (mine) std::rethrow_exception(mine);
  if (p->err) std::rethrow_exception(p->err);
}

Vec grad(const Tensor& y, const Vec& x, bool graph, bool retain) {
  if (!y.requires_grad()) {
    Vec r;
    for (auto& v : x) r.push_back(at::zeros_like(v));
    return r;
  }
  Vec r = torch::autograd::grad({y}, x, {}, retain, graph, true);
  for (size_t i = 0; i < r.size(); ++i)
    if (!r[i].defined()) r[i] = at::zeros_like(x[i]);
  return r;
}

struct GH {
  Tensor lp, g, H;
};
GH grad_hess(const Comp& c, const Tensor& p, const Tensor& psi, const Tensor& u, bool graph, const TapeHoist* hoist = nullptr) {
  GH r;
  Tensor lp_raw = tape_replay_hoisted(c.one, in3(c, p, psi, u.unsqueeze(0)), hoist, nullptr)[0];
  if (c.n_class == 1) {
    r.lp = lp_raw.squeeze(1);
    r.g = grad(r.lp.sum(), {u}, true, true)[0];
    Vec cols;
    for (int64_t j = 0; j < u.size(1); ++j) cols.push_back(grad(r.g.select(1, j).sum(), {u}, graph, graph || j + 1 < u.size(1))[0]);
    r.H = at::stack(cols, 2);
  } else {
    // u: [n, C, d], lp_raw: [n, C, 1] -> lp: [n, C], g: [n, C, d], H: [n, C, d, d]
    r.lp = lp_raw.squeeze(2);
    r.g = grad(r.lp.sum(), {u}, true, true)[0];
    Vec cols;
    int64_t d = u.size(2);
    for (int64_t j = 0; j < d; ++j) cols.push_back(grad(r.g.select(2, j).sum(), {u}, graph, graph || j + 1 < d)[0]);
    r.H = at::stack(cols, 3);
  }
  return r;
}

Tensor log_joint(const Comp& c, const Tensor& p, const Tensor& psi, const Tensor& u, const TapeHoist* hoist = nullptr) {
  at::NoGradGuard ng;
  Tensor lp_raw = tape_replay_hoisted(c.one, in3(c, p, psi, u.unsqueeze(0)), hoist, nullptr)[0];
  return c.n_class == 1 ? lp_raw.squeeze(1) : lp_raw.squeeze(2);
}

// tol: largest last step that ends the search. 1e-3 for integrals; a chunk without nodes returns the maximum itself and
// takes one Newton step less in the graph, so it asks for 1e-6
void solve_mode(Comp& c, const Tensor& p, const Tensor& psi, double tol, const TapeHoist* shared_hoist = nullptr) {
  if (c.p_at.defined() && at::equal(c.p_at, p) && at::equal(c.psi_at, psi)) return;
  TapeHoist local_hoist;
  const TapeHoist* hoist = shared_hoist;
  if (!hoist && um_hoist_on()) {
    at::NoGradGuard ng;
    local_hoist = tape_eval_pre(c.one, 3, {p.detach(), psi.detach()});
    hoist = &local_hoist;
  }
  const bool multi_c = c.n_class > 1;
  const int64_t n = c.u.size(0), C = c.n_class, d = multi_c ? c.u.size(2) : c.u.size(1), B = n * C;
  auto to_u = [&](const Tensor& uf) -> Tensor { return multi_c ? uf.view({n, C, d}) : uf; };
  auto flat_lp = [&](const Tensor& lp) -> Tensor { return multi_c ? lp.reshape({B}) : lp; };
  Tensor u = multi_c ? c.u.reshape({B, d}) : c.u;
  {  // per unit (and class): start from zero where the last mode is not finite or lower than zero (the rule of the R path),
     // so that a unit with two modes does not stay at the one an earlier evaluation happened to reach
    Tensor zero = at::zeros_like(u), lw = flat_lp(log_joint(c, p, psi, to_u(u), hoist));
    u = at::where(lw.isfinite().logical_not().logical_or(flat_lp(log_joint(c, p, psi, to_u(zero), hoist)) > lw).unsqueeze(1), zero, u);
  }
  int kicks = 0;
  for (int it = 0; it < 80; ++it) {
    Tensor ur = u.detach().clone().requires_grad_(true);
    GH s = grad_hess(c, p, psi, to_u(ur), false, hoist);
    at::NoGradGuard ng;
    Tensor A = -(multi_c ? s.H.reshape({B, d, d}) : s.H).detach();
    Tensor lp = flat_lp(s.lp).detach();
    Tensor g = (multi_c ? s.g.reshape({B, d}) : s.g).detach();
    auto ch = at::linalg_cholesky_ex(A);
    Tensor L = std::get<0>(ch);
    if (std::get<1>(ch).ne(0).any().item<bool>()) {  // not concave there: use |eigenvalues|
      auto e = at::linalg_eigh(0.5 * (A + A.mT()));
      const Tensor& V = std::get<1>(e);
      L = at::linalg_cholesky((V * std::get<0>(e).abs().clamp_min(1e-2).unsqueeze(-2)).matmul(V.mT()));
    }
    Tensor step = at::cholesky_solve(g.unsqueeze(2), L).squeeze(2);
    double big = step.abs().max().item<double>();
    if (!std::isfinite(big))  // NaN or Inf in the gradient or Hessian: no step can be taken (else 80 x 30 useless trials)
      throw std::runtime_error("unit marginal: the gradient or Hessian of the log joint density is not finite at a unit's mode");
    double dec = (g * step).sum(1).abs().max().item<double>();
    double dec_tol = 1e-8;
    if (big < 1e-3 && dec < 1e-4) {
      // Scale-invariant check: require both small step AND small Newton decrement g^T (-H)^{-1} g
      // so high-discrimination items (where f'''/f'' ~ a) converge accurately in curvature too.
      u = ur.detach() + step;
      if (big >= tol || dec >= dec_tol) continue;
      Tensor bad = std::get<1>(ch).ne(0);
      if (bad.any().item<bool>() && kicks < 3) {
        // stationary but not a maximum (u = 0 under a model that is symmetric in u): leave along the direction of
        // largest positive curvature, sign fixed so that the result does not depend on the eigen solver
        Tensor v = std::get<1>(at::linalg_eigh(0.5 * (A + A.mT()))).select(2, 0);
        v = v * v.gather(1, v.abs().argmax(1, true)).sign();
        Tensor base = flat_lp(log_joint(c, p, psi, to_u(u), hoist)), moved = at::zeros_like(bad);
        for (double h = 0.5; h > 1e-4; h *= 0.5) {
          Tensor tr = u + h * v;
          Tensor ok = bad.logical_and(moved.logical_not()).logical_and(flat_lp(log_joint(c, p, psi, to_u(tr), hoist)) > base);
          u = at::where(ok.unsqueeze(1), tr, u);
          moved = moved.logical_or(ok);
        }
        ++kicks;
        if (moved.any().item<bool>()) continue;
      }
      c.u = to_u(u);
      c.p_at = p.detach().clone();
      c.psi_at = psi.detach().clone();
      return;
    }
    step = step * (3.0 * std::pow(2.0, std::max(0, it - 4)) / step.norm(2, {1}, true).clamp_min(1e-12)).clamp_max(1.0);
    Tensor best = ur.detach(), at_ = at::ones({u.size(0), 1}, u.options()), done = at::zeros({u.size(0), 1}, u.options().dtype(at::kBool));
    for (int ls = 0; ls < 30; ++ls) {
      Tensor tr = ur.detach() + at_ * step;
      Tensor ok = (flat_lp(log_joint(c, p, psi, to_u(tr), hoist)) >= lp - 1e-8).unsqueeze(1).logical_and(done.logical_not());  // NaN: false
      best = at::where(ok, tr, best);
      done = done.logical_or(ok);
      if (done.all().item<bool>()) break;
      at_ = at_ * 0.5;
    }
    u = best;
  }
  throw std::runtime_error("unit marginal: no mode found in 80 Newton steps");
}

// log of the integral, per unit
Tensor log_integral(const Comp& c, const Tensor& z, const Tensor& logw, const Tensor& p, const Tensor& psi, int k,
                    const Tensor& wm = Tensor()) {
  // no nodes: the maximum over u, not the integral (for a lower bound, u holds the variational parameters). The function
  // is flat there (envelope theorem), so one step less is enough: none for gradients, one for Hessians
  bool max_only = z.size(2) == 0;
  if (max_only && k > 0) --k;
  TapeHoist h_one, h_all;
  const TapeHoist* p_one = nullptr;
  const TapeHoist* p_all = nullptr;
  if (um_hoist_on()) {
    h_one = tape_eval_pre(c.one, 3, {p, psi});
    p_one = &h_one;
    if (c.all) {
      if (c.all == c.one) {
        p_all = p_one;
      } else {
        h_all = tape_eval_pre(c.all, 3, {p, psi});
        p_all = &h_all;
      }
    }
  }
  const bool multi_c = c.n_class > 1;
  const int64_t n = c.u.size(0), C = c.n_class, d = multi_c ? c.u.size(2) : c.u.size(1), B = n * C;
  Tensor u = c.u.detach().clone().requires_grad_(true);
  for (int i = 0; i < k; ++i) {
    GH s = grad_hess(c, p, psi, u, true, p_one);
    if (!multi_c) {
      u = u - at::linalg_solve(s.H, s.g.unsqueeze(2)).squeeze(2);
    } else {
      u = u - at::linalg_solve(s.H.reshape({B, d, d}), s.g.reshape({B, d, 1})).view({n, C, d});
    }
  }
  if (max_only) {
    Tensor lp = tape_replay_hoisted(c.one, in3(c, p, psi, u.unsqueeze(0)), p_one, nullptr)[0];
    return !multi_c ? lp.squeeze(1) : at::logsumexp(lp.squeeze(2), {1});
  }
  Tensor H0 = grad_hess(c, p, psi, u, k > 0, p_one).H;
  auto ch = at::linalg_cholesky_ex(-(multi_c ? H0.reshape({B, d, d}) : H0));
  Tensor L = std::get<0>(ch);
  int64_t n_bad = std::get<1>(ch).ne(0).sum().item<int64_t>();
  if (n_bad > 0)
    throw std::runtime_error("unit marginal: for " + std::to_string(n_bad) + " of " + std::to_string(B) +
                             " units the point found is not a maximum of the log joint density (flat or with several modes)");
  if (k == 0) {
    u = u.detach();
    L = L.detach();
  }
  if (!multi_c) {
    Tensor x = u.unsqueeze(0) + at::linalg_solve_triangular(L.mT(), z, true).permute({2, 0, 1});
    Tensor lj;
    if (c.all) {
      lj = tape_replay_hoisted(c.all, in3(c, p, psi, x), p_all, nullptr)[0];
    } else {  // node by node
      Vec cols;
      for (int64_t q = 0; q < x.size(0); ++q) cols.push_back(tape_replay_hoisted(c.one, in3(c, p, psi, x.narrow(0, q, 1)), p_one, nullptr)[0]);
      lj = at::cat(cols, 1);
    }
    Tensor s = lj + logw;
    if (wm.defined()) {
      int64_t M = wm.size(0);
      s = (at::logsumexp(s.view({s.size(0), M, s.size(1) / M}), {2}) * wm).sum(1);
    } else {
      s = at::logsumexp(s, {1});
    }
    return s - L.diagonal(0, 1, 2).log().sum(1);
  }
  // Single vectorized tape over C latent classes: x [Q, n, C, d] -> lj [n, C, Q]
  const int64_t Q = z.size(2);
  Tensor z_b = (z.size(0) == 1 ? z.expand({n, d, Q}) : z).unsqueeze(1).expand({n, C, d, Q}).reshape({B, d, Q});
  Tensor x = u.unsqueeze(0) + at::linalg_solve_triangular(L.mT(), z_b, true).view({n, C, d, Q}).permute({3, 0, 1, 2});
  Tensor lj;
  if (c.all) {
    lj = tape_replay_hoisted(c.all, in3(c, p, psi, x), p_all, nullptr)[0];
  } else {
    Vec cols;
    for (int64_t q = 0; q < Q; ++q) cols.push_back(tape_replay_hoisted(c.one, in3(c, p, psi, x.narrow(0, q, 1)), p_one, nullptr)[0]);
    lj = at::cat(cols, 2);
  }
  Tensor s = lj + logw.unsqueeze(1);
  if (wm.defined()) {
    int64_t M = wm.size(0);
    s = (at::logsumexp(s.view({n, C, M, Q / M}), {3}) * wm.view({1, 1, M})).sum(2);
  } else {
    s = at::logsumexp(s, {2});
  }
  s = s - L.view({n, C, d, d}).diagonal(0, 2, 3).log().sum(2);
  return at::logsumexp(s, {1});
}

Tensor marginal(const Chunk& c, const Tensor& p, const Tensor& psi, int k) {
  Vec m;
  for (const Comp& q : c.comps) m.push_back(log_integral(q, c.z, c.logw, p, psi, k, c.wm));
  return -(m.size() == 1 ? m[0] : at::logsumexp(at::stack(m, 1), {1})).sum();
}

// The Hessian in psi of minus the sum of the log integrals, with the nodes held where they are, without one backward
// pass per element of psi. The log joint density at a node is a sum over rows, and a row reads few elements of psi:
//   per row: first and second derivatives in the tensors that carry psi into the row (tape_replay_cut), B + 1 passes
//   per unit and node: the gradient in psi, by adding the rows up through d(row tensor)/d(psi) (constant, sparse)
//   Hessian = - sum_units { E[curvature] + Cov[gradient] }, mean and covariance over the nodes with their weights
// Third derivatives need no formula: with graph = true the result stays in the graph and is differentiated once more.
// The first call checks the result against one pass per element; if they differ the chunk keeps the general way.
// The nodes: one more Newton step from the mode found, and the Cholesky factor there. With graph = true they stay in the
// graph (first derivatives in p and psi right), so that the derivative of the row-by-row Hessian follows the nodes: the
// Hessian itself is taken at fixed nodes, but its value depends on where they are.
Tensor fixed_nodes(const Comp& c, const Tensor& z, const Tensor& p, const Tensor& psi, bool graph) {
  Tensor u = c.u.detach().clone().requires_grad_(true);
  GH s = grad_hess(c, p, psi, u, graph);
  u = u - at::linalg_solve(s.H, s.g.unsqueeze(2)).squeeze(2);
  if (!graph) u = u.detach().requires_grad_(true);
  Tensor H = grad_hess(c, p, psi, u, graph).H;
  H = 0.5 * (H + H.mT());  // symmetric before the factor (rounding in the second derivatives)
  auto ch = at::linalg_cholesky_ex(-H);
  int64_t n_bad = std::get<1>(ch).ne(0).sum().item<int64_t>();
  if (n_bad > 0)
    throw std::runtime_error("unit marginal: for " + std::to_string(n_bad) + " of " + std::to_string(u.size(0)) +
                             " units the fixed nodes are not at a maximum of the log joint density (flat or with several modes)");
  const Tensor& L = std::get<0>(ch);
  Tensor x = u.unsqueeze(0) + at::linalg_solve_triangular(L.mT(), z, true).permute({2, 0, 1});
  return graph ? x : x.detach();
}
// Colours of the places of the tensors with several elements per cell (see Comp::rows_scol). Which places couple is read
// from one pass per place, summed over all cells: two places couple where the second derivative is not 0 in any cell.
// Places are coloured greedily so that no two places of one colour couple with the same place of any tensor. A wrong
// pattern (a coupling that is 0 at this point by chance) would show in the check against the Hessian taken element by
// element (derive_rows), which runs after this at the start and at a moved point.
void rows_colour_slots(Comp& c, const Tensor& lj, const TapeCut& cut, bool multi) {
  size_t B = cut.wide.size();
  c.rows_scol.assign(B, Tensor());
  c.rows_ncol.assign(B, 0);
  c.rows_partner.assign(B, Vec());
  if (!multi || std::getenv("LUMOS_UM_NO_SLOT_COLOUR")) return;
  auto slots = [&](size_t b) { return c.rows_slots.empty() ? (int64_t)1 : c.rows_slots[b]; };
  Vec gw = grad(lj.sum(), cut.wide, true, true);
  for (size_t b = 0; b < B; ++b) {
    int64_t mb = slots(b);
    if (c.rows_odd[b] || mb <= 1 || !gw[b].defined()) continue;
    // P[d]: [mb, md], place s of b couples with place e of d
    std::vector<Tensor> P(B);
    Tensor pos = at::arange(gw[b].numel(), lj.options().dtype(at::kLong)).remainder(mb).view_as(gw[b]);
    for (int64_t sl = 0; sl < mb; ++sl) {
      Vec hs = grad((gw[b] * pos.eq(sl).to(lj.dtype())).sum(), cut.wide, false, true);
      for (size_t d = 0; d < B; ++d) {
        if (c.rows_odd[d]) continue;
        int64_t md = slots(d);
        Tensor row = hs[d].defined() ? hs[d].detach().flatten().view({-1, md}).ne(0).any(0) : at::zeros({md}, at::kBool);
        P[d] = P[d].defined() ? at::cat({P[d], row.unsqueeze(0)}, 0) : row.unsqueeze(0);
      }
    }
    // greedy colouring: a place joins the first colour whose places couple with none of the places it couples with
    std::vector<int64_t> col(mb, -1);
    std::vector<std::vector<Tensor>> used;  // per colour, per d: places of d taken [md]
    for (int64_t sl = 0; sl < mb; ++sl) {
      int64_t k = 0;
      for (; k < (int64_t)used.size(); ++k) {
        bool clash = false;
        for (size_t d = 0; d < B && !clash; ++d)
          if (P[d].defined()) clash = (P[d][sl] & used[k][d]).any().item<bool>();
        if (!clash) break;
      }
      if (k == (int64_t)used.size()) {
        used.emplace_back(B);
        for (size_t d = 0; d < B; ++d)
          if (P[d].defined()) used[k][d] = at::zeros({P[d].size(1)}, at::kBool);
      }
      for (size_t d = 0; d < B; ++d)
        if (P[d].defined()) used[k][d] = used[k][d] | P[d][sl];
      col[sl] = k;
    }
    int64_t nk = (int64_t)used.size();
    if (nk >= mb) continue;  // no saving: one pass per place as before
    Vec partner(nk * B);
    for (int64_t k = 0; k < nk; ++k)
      for (size_t d = 0; d < B; ++d) {
        if (!P[d].defined()) continue;
        int64_t md = P[d].size(1);
        std::vector<int64_t> pe(md, -1);
        for (int64_t sl = 0; sl < mb; ++sl) {
          if (col[sl] != k) continue;
          auto rowv = P[d][sl].contiguous();
          const bool* rp = rowv.data_ptr<bool>();
          for (int64_t e = 0; e < md; ++e)
            if (rp[e]) pe[e] = sl;
        }
        partner[k * B + d] = at::tensor(pe, at::TensorOptions().dtype(at::kLong)).to(lj.device());
      }
    c.rows_scol[b] = at::tensor(col, at::TensorOptions().dtype(at::kLong)).to(lj.device());
    c.rows_ncol[b] = nk;
    if (std::getenv("LUMOS_UM_ROWS_INFO"))
      um_log("unit marginal rows: " + std::to_string(mb) + " places per cell in " + std::to_string(nk) + " colours\n");
    c.rows_partner[b] = partner;
  }
}
// ip: the input the derivatives are taken in. 1: psi (its tensors must be linear in psi, so the index is kept).
// 0: p (any smooth function of p; the index holds at p0 only and rows_hess adds the curvature of that function)
bool rows_setup(Comp& c, const Tensor& x, const Tensor& logw, const Tensor& p0, const Tensor& psi0, int ip = 1) {
  Tensor p = p0.detach().clone().requires_grad_(true), psi = psi0.detach().clone().requires_grad_(true);
  const Tensor& par = ip == 0 ? p : psi;
  TapeCut cut;
  cut.i_par = ip;
  Tensor lj = tape_replay_cut(c.all, in3(c, p, psi, x), &cut)[0];
  if (cut.wide.empty()) {
    c.rows_why = cut.why.empty() ? "psi does not enter the log joint density through a tensor of its own" : cut.why;
    return false;
  }
  int64_t n = lj.size(0), Q = lj.size(1), K = par.size(0);
  // the main shape: the one with the most elements. Tensors laid out [unit, node, ...] share the cell structure even
  // when their trailing slot counts differ (e.g. MIRT loadings [n, Q, D, J] beside intercepts [n, Q, J]); other shapes
  // are odd (p only).
  size_t main = 0;
  for (size_t b = 1; b < cut.wide.size(); ++b)
    if (cut.wide[b].numel() > cut.wide[main].numel()) main = b;
  auto is_nq = [&](const Tensor& t) { return t.dim() >= 2 && t.size(0) == n && t.size(1) == Q; };
  bool main_nq = is_nq(cut.wide[main]);
  c.rows_odd.assign(cut.wide.size(), 0);
  c.rows_pJ.assign(cut.wide.size(), Tensor());
  for (size_t b = 0; b < cut.wide.size(); ++b)
    if (cut.wide[b].sizes() != cut.wide[main].sizes() && !(main_nq && is_nq(cut.wide[b]))) {
      if (ip == 1) {
        c.rows_why = "the tensors that carry psi have different shapes";
        return false;
      }
      c.rows_odd[b] = 1;
    }
  Tensor wn = at::arange(1, n + 1, lj.options()).unsqueeze(1), wq = at::arange(1, Q + 1, lj.options()).unsqueeze(0);
  Vec g0 = grad(lj.sum(), cut.wide, false, true), g1 = grad((lj * wn).sum(), cut.wide, false, true),
      g2 = grad((lj * wq).sum(), cut.wide, false, true);
  c.rows_cell.clear();
  c.rows_col.clear();
  c.rows_jac.clear();
  c.rows_ridx.clear();
  c.rows_pcol.clear();
  c.rows_pjac.clear();
  c.rows_red = false;
  c.rows_nonlin = false;
  c.rows_nonlin_b.assign(cut.wide.size(), 0);
  // The same three derivatives at a moved point, for elements whose derivative is zero or rounding error at the start
  // (y - m * sigmoid(0) with y = m / 2 at an all-zero start). A ratio of two rounding errors can be a whole number, which
  // is no unit or node at all. The cells do not depend on p or psi, so any point serves. Taken only when it is needed.
  auto blank_of = [](const Tensor& a) { return a.numel() == 0 ? a.ne(a) : a.abs().le(1e-10 * a.abs().max()); };
  Vec m0, m1, m2;
  bool moved_tried = false;
  auto take_moved = [&]() {
    if (moved_tried) return;
    moved_tried = true;
    auto move = [](const Tensor& t) {
      return (t.detach() + 0.1 * at::sin(at::arange(1, t.size(0) + 1, t.options()) * 1.7 + 0.5)).requires_grad_(true);
    };
    try {
      TapeCut cut_m;
      cut_m.i_par = ip;
      Tensor lm = tape_replay_cut(c.all, in3(c, move(p), move(psi), x), &cut_m)[0];
      bool same = lm.sizes() == lj.sizes() && cut_m.wide.size() == cut.wide.size() && at::isfinite(lm).all().item<bool>();
      for (size_t b = 0; same && b < cut.wide.size(); ++b) same = cut_m.wide[b].sizes() == cut.wide[b].sizes();
      if (!same) return;
      m0 = grad(lm.sum(), cut_m.wide, false, true);
      m1 = grad((lm * wn).sum(), cut_m.wide, false, true);
      m2 = grad((lm * wq).sum(), cut_m.wide, false, true);
    } catch (const std::exception&) {
      m0.clear();  // the moved point lies outside the model: go on with what the start gives
    }
  };
  for (size_t b = 0; b < cut.wide.size(); ++b) {
    Tensor cell;
    for (int pt = 0; pt < 2; ++pt) {
      Tensor a0 = g0[b].flatten(), a1 = g1[b].flatten(), a2 = g2[b].flatten();
      if (pt == 1) {
        Tensor q0 = m0[b].flatten();
        Tensor use = at::logical_and(blank_of(a0), blank_of(q0).logical_not());
        a0 = at::where(use, q0, a0);
        a1 = at::where(use, m1[b].flatten(), a1);
        a2 = at::where(use, m2[b].flatten(), a2);
      }
      Tensor blank = blank_of(a0), ok = blank.logical_not(), den = at::where(ok, a0, at::ones_like(a0));
      Tensor un = a1 / den, nd = a2 / den;
      Tensor off = at::where(ok, (un - un.round()).abs() + (nd - nd.round()).abs(), at::zeros_like(a0));
      // A derivative that is tiny beside the others is what is left of a cancellation (y - sigmoid(eta) far in a tail), so
      // its two ratios carry no digits. Such an element is weak: it does not fail the test, and it is placed by its position below.
      Tensor bad = off.gt(1e-6), weak = at::logical_and(ok, a0.abs().le(1e-4 * a0.abs().max()));
      if (at::logical_and(bad, weak.logical_not()).any().item<bool>()) {
        c.rows_why = "an element of a tensor that carries psi enters more than one unit or node";
        return false;
      }
      Tensor known = at::logical_and(ok, bad.logical_not());
      int64_t n_ok = ok.sum().item<int64_t>(), n_known = known.sum().item<int64_t>();
      bool ok_weak = n_ok == 0 || n_known * 2 >= n_ok;
      cell = at::where(known, (un.round() - 1) * Q + (nd.round() - 1), at::zeros_like(a0)).to(at::kLong);
      bool placed = false;
      // An element with a zero derivative (a masked row) has no cell of its own, so the cells followed the data and no two chunks
      // could share them. When the tensor is laid out [unit, node, ...] and every other element sits in the cell of its place, take
      // the cell of the place for all elements: equal chunks then keep one copy (review M2).
      if (ok_weak) {
        const auto S = cut.wide[b].sizes();
        if (S.size() >= 2 && S[0] == n && S[1] == Q) {
          Tensor pos = at::arange(a0.numel(), cell.options()).div(a0.numel() / (n * Q), "floor");
          if (!at::logical_and(known, cell.ne(pos)).any().item<bool>()) {
            cell = pos;
            placed = true;
          }
        }
      }
      if (!placed && pt == 0 && blank.any().item<bool>()) {
        take_moved();
        if (!m0.empty()) continue;
      }
      // an exact zero at both points is a masked row; rounding error that has no place is not
      if (!placed && at::logical_or(bad, at::logical_and(blank, a0.ne(0))).any().item<bool>()) {
        c.rows_why = "an element with a very small derivative could not be placed in a unit and node";
        return false;
      }
      break;
    }
    // d(pre)/d(psi): must not depend on p or psi
    const Tensor& pre = cut.pre[b];
    int64_t R = pre.numel();
    Tensor w = at::zeros_like(pre).requires_grad_(true);
    Tensor gT = torch::autograd::grad({pre}, {par}, {w}, true, true, true)[0];
    if (!gT.defined()) {
      c.rows_why = "a tensor that carries psi has no derivative in psi";
      return false;
    }
    Tensor chk = torch::autograd::grad({pre.sum()}, {par}, {}, true, true, true)[0];
    bool nonlin_b = ip == 1 && chk.requires_grad();
    Vec cols;
    for (int64_t k = 0; k < K; ++k) cols.push_back(grad(gT.select(0, k), {w}, false, true)[0].flatten());
    Tensor J = at::stack(cols, 1).detach();  // [R, K]
    Tensor nz = J.ne(0);
    int64_t m = std::max<int64_t>(nz.sum(1).max().item<int64_t>(), 1);
    if (nonlin_b && m > 1) {
      c.rows_why = "a tensor that carries psi is not linear in psi, and one of its elements reads several elements of psi";
      return false;
    }
    if (nonlin_b) {
      c.rows_nonlin = true;
      c.rows_nonlin_b[b] = 1;
    }
    auto tk = nz.to(at::kDouble).topk(m, 1);
    Tensor col = std::get<1>(tk), has = std::get<0>(tk).gt(0);
    Tensor jv = at::where(has, J.gather(1, col), at::zeros_like(std::get<0>(tk)));
    col = at::where(has, col, at::full_like(col, K));
    Tensor ridx = at::arange(R, at::TensorOptions().dtype(at::kLong).device(pre.device())).reshape(pre.sizes()).expand(cut.wide[b].sizes()).reshape({-1});
    c.rows_cell.push_back(cell);
    c.rows_col.push_back(col.index_select(0, ridx));
    c.rows_jac.push_back(jv.index_select(0, ridx));
    c.rows_ridx.push_back(ridx);
    c.rows_pcol.push_back(col);
    c.rows_pjac.push_back(jv);
    if (c.rows_odd[b]) c.rows_pJ[b] = J;
  }
  // several elements per unit and node (a [n, Q, K] tensor: the K categories of one response). Their second derivatives
  // couple within a cell (softmax), so the pairs are taken per position in the cell (rows_hess). They must lie [unit, node, ...]
  c.rows_slots.assign(cut.wide.size(), 1);
  for (size_t b = 0; b < cut.wide.size(); ++b) {
    int64_t E = cut.wide[b].numel();
    if (c.rows_odd[b] || E <= n * Q) continue;
    // the layout is checked only if the elements of a cell turn out to couple (below)
    int64_t m = E % (n * Q) == 0 ? E / (n * Q) : -1;
    if (m > 0 && !at::equal(c.rows_cell[b], at::arange(E, c.rows_cell[b].options()).div(m, "floor"))) m = -1;
    c.rows_slots[b] = m;
  }
  bool multi = false;
  for (int64_t m : c.rows_slots) multi = multi || m != 1;
  // Do the elements of one cell couple (a softmax over categories), or is the second derivative diagonal in the place (one
  // bernoulli per item)? Only coupling needs one pass per place. One pass with fixed pseudo-random weights r tells:
  // without coupling, d/dw_d of sum_b r_b * g_b equals sum_b r_b * (d/dw_d of sum g_b). Kept in the pool once known.
  if (multi) {
    int known = c.pool ? c.pool->couple[ip].load() : -1;
    if (known < 0) {
      Vec gw = grad(lj.sum(), cut.wide, true, true);
      Tensor probe_y = at::zeros({}, lj.options());
      std::vector<Tensor> r(cut.wide.size());
      for (size_t b = 0; b < cut.wide.size(); ++b) {
        if (c.rows_odd[b]) continue;
        r[b] = (at::arange(1, gw[b].numel() + 1, lj.options()) * (12.9898 + 7.0 * b)).sin().view_as(gw[b]);
        probe_y = probe_y + (gw[b] * r[b]).sum();
      }
      Vec pr = grad(probe_y, cut.wide, false, true);
      std::vector<Tensor> expect(cut.wide.size());
      bool same_shape = true;
      for (size_t b = 0; b < cut.wide.size(); ++b) {
        if (c.rows_odd[b]) continue;
        Vec hb = grad(gw[b].sum(), cut.wide, false, true);
        for (size_t d = 0; d < cut.wide.size(); ++d) {
          if (c.rows_odd[d]) continue;
          if (hb[d].numel() != r[b].numel()) { same_shape = false; continue; }
          Tensor t = hb[d].flatten() * r[b].flatten();
          expect[d] = expect[d].defined() ? expect[d] + t : t;
        }
      }
      double diff = 0, sc = 0;
      for (size_t d = 0; d < cut.wide.size(); ++d) {
        if (c.rows_odd[d] || !expect[d].defined()) continue;
        diff = std::max(diff, (pr[d].flatten() - expect[d]).abs().max().item<double>());
        sc = std::max(sc, pr[d].abs().max().item<double>());
      }
      known = (!same_shape || diff > 1e-10 * (1 + sc)) ? 1 : 0;
      if (c.pool) c.pool->couple[ip] = known;
    }
    if (known == 0) {
      std::fill(c.rows_slots.begin(), c.rows_slots.end(), 1);
      multi = false;
    }
    for (int64_t m : c.rows_slots)
      if (m < 0) {
        c.rows_why = "the elements of one unit and node couple, and a tensor that carries them is not laid out [unit, node, ...]";
        return false;
      }
  }
  // with several elements per cell somewhere, the partner of an element is found by its place: every [n, Q] tensor must sit in the cell of its place too
  for (size_t b = 0; multi && b < cut.wide.size(); ++b)
    if (!c.rows_odd[b] && c.rows_slots[b] == 1 && !at::equal(c.rows_cell[b], at::arange(cut.wide[b].numel(), c.rows_cell[b].options()))) {
      c.rows_why = "a tensor with several elements per unit and node sits beside one that is not laid out [unit, node]";
      return false;
    }
  rows_colour_slots(c, lj, cut, multi);
  c.rows_red = std::getenv("LUMOS_UM_NO_RED") == nullptr;
  for (size_t b = 0; c.rows_red && b < c.rows_slots.size(); ++b)
    if (c.rows_slots[b] > 1) c.rows_red = false;
  for (size_t b = 0; c.rows_red && b < c.rows_ridx.size(); ++b)
    if (!c.rows_odd[b]) c.rows_red = c.rows_pcol[b].size(0) == c.rows_pcol[main].size(0) && at::equal(c.rows_ridx[b], c.rows_ridx[main]);
  return true;
}
// Objective over S [n, Q] = lj + logw for one node set (!wm.defined()) or M node sets weighted by wm [M]
// (K_set = Q / M: K_set == 1 is the ELBO linear weighted average; K_set > 1 is multi-set IWAE).
Tensor wm_objective(const Tensor& S, const Tensor& wm) {
  if (!wm.defined()) return -at::logsumexp(S, {1}).sum();
  int64_t M = wm.size(0), K_set = S.size(1) / M;
  if (K_set == 1) return -(S * wm.view({1, M})).sum();
  return -(at::logsumexp(S.view({S.size(0), M, K_set}), {2}) * wm.view({1, M})).sum();
}

Tensor rows_hess(const Comp& c, const Tensor& x, const Tensor& logw, const Tensor& p, const Tensor& psi, bool graph, int ip = 1,
                 const Tensor& wm = Tensor()) {
  UmTick tk(2);  // 2: replay with cut + first grad
  TapeCut cut;
  cut.i_par = ip;
  Tensor lj = tape_replay_cut(c.all, in3(c, p, psi, x), &cut)[0];
  if (cut.wide.size() != c.rows_cell.size()) throw std::runtime_error("unit marginal: the cut of the tape changed");
  int64_t n = lj.size(0), Q = lj.size(1), K = (ip == 0 ? p : psi).size(0), K1 = K + 1, B = (int64_t)cut.wide.size();
  Tensor S = lj + logw;
  bool has_wm = wm.defined();
  int64_t M_sets = has_wm ? wm.size(0) : 1;
  int64_t K_set = Q / M_sets;
  Tensor pi, pi3;
  if (!has_wm) {
    pi = (S - at::logsumexp(S, {1}, true)).exp();
  } else if (K_set == 1) {
    pi = wm.view({1, Q}).expand({n, Q});
  } else {
    Tensor S3 = S.view({n, M_sets, K_set});
    pi3 = (S3 - at::logsumexp(S3, {2}, true)).exp();
    pi = (pi3 * wm.view({1, M_sets, 1})).reshape({n, Q});
  }
  Vec g = grad(lj.sum(), cut.wide, true, true);
  // d/dpsi of the cut tensors: fixed when they are linear in psi. Nonlinear (rows_nonlin, one element of psi per element):
  // taken now with AD as J * 1 (double backward), in the graph when third derivatives are wanted, and h'' the same way again
  Vec jac_now = c.rows_jac, pjac_now = c.rows_pjac, h2_now(B);
  const Vec& jac = jac_now;
  const Vec& pjac = pjac_now;
  const Tensor& par_in = ip == 0 ? p : psi;
  tk.lap(3);  // 3: nonlinear d/dpsi and h''
  if (ip == 1 && c.rows_nonlin) {
    for (int64_t b = 0; b < B; ++b) {
      // a tensor linear in psi keeps its fixed d/dpsi (it may read several elements of psi: [R, m] with m > 1)
      if (b >= (int64_t)c.rows_nonlin_b.size() || !c.rows_nonlin_b[b]) continue;
      const Tensor& pre = cut.pre[b];
      if (!pre.requires_grad()) continue;
      Tensor w = at::zeros_like(pre).requires_grad_(true);
      Tensor u = torch::autograd::grad({pre}, {par_in}, {w}, true, true, true)[0];
      if (!u.defined() || !u.requires_grad()) continue;
      Tensor jv = torch::autograd::grad({u.sum()}, {w}, {}, true, true, true)[0];  // [pre], = sum_k dpre/dpsi_k
      Tensor u2 = jv.requires_grad() ? torch::autograd::grad({jv}, {par_in}, {w}, true, true, true)[0] : Tensor();
      Tensor h2 = u2.defined() && u2.requires_grad() ? torch::autograd::grad({u2.sum()}, {w}, {}, true, graph, true)[0] : Tensor();
      if (!graph) jv = jv.detach();
      Tensor jf = jv.flatten().unsqueeze(1);
      pjac_now[b] = jf;
      jac_now[b] = jf.index_select(0, c.rows_ridx[b]);
      h2_now[b] = h2.defined() ? h2.flatten() : at::zeros({pre.numel()}, lj.options());
    }
  }
  tk.lap(4);  // 4: second derivatives in the cut tensors, scatter
  auto odd = [&](int64_t b) { return !c.rows_odd.empty() && c.rows_odd[b]; };
  auto slots = [&](int64_t b) { return c.rows_slots.empty() ? (int64_t)1 : c.rows_slots[b]; };
  Tensor flat = at::zeros({n * Q * K1}, lj.options()), flat2 = at::zeros({K1 * K1}, lj.options()), pif = pi.flatten();
  for (int64_t b = 0; b < B; ++b) {
    Tensor gb = g[b].flatten();
    for (int64_t j = 0; j < c.rows_col[b].size(1); ++j)
      flat = flat.index_add(0, c.rows_cell[b] * K1 + c.rows_col[b].select(1, j), gb * jac[b].select(1, j));
    if (odd(b)) continue;
    // the pass for the whole of g[b] serves the pairs of one-element tensors, the reduced sums, and a one-element b
    bool need_hs = c.rows_red || slots(b) == 1;
    for (int64_t d = 0; d < B && !need_hs; ++d) need_hs = !odd(d) && slots(d) == 1;
    Vec hs = need_hs ? grad(g[b].sum(), cut.wide, graph, true) : Vec();
    Tensor pie = pif.index_select(0, c.rows_cell[b]);
    for (int64_t d = 0; d < B && need_hs; ++d) {
      if (odd(d)) continue;
      if (!c.rows_red && (slots(b) > 1 || slots(d) > 1)) continue;  // done below, per position in the cell
      Tensor wbd = hs[d].flatten() * (d == b ? pie : pif.index_select(0, c.rows_cell[d]));
      if (c.rows_red) {
        // the columns and the derivatives in psi do not change over the nodes: sum the weights over the nodes first
        Tensor wr = at::zeros({c.rows_pcol[b].size(0)}, lj.options()).index_add(0, c.rows_ridx[b], wbd);
        for (int64_t j = 0; j < c.rows_pcol[b].size(1); ++j)
          for (int64_t j2 = 0; j2 < c.rows_pcol[d].size(1); ++j2)
            flat2 = flat2.index_add(0, c.rows_pcol[b].select(1, j) * K1 + c.rows_pcol[d].select(1, j2),
                                    wr * pjac[b].select(1, j) * pjac[d].select(1, j2));
        continue;
      }
      for (int64_t j = 0; j < c.rows_col[b].size(1); ++j)
        for (int64_t j2 = 0; j2 < c.rows_col[d].size(1); ++j2)
          flat2 = flat2.index_add(0, c.rows_col[b].select(1, j) * K1 + c.rows_col[d].select(1, j2),
                                  wbd * jac[b].select(1, j) * jac[d].select(1, j2));
    }
    // b or d has several elements per cell: one pass per position s of b in the cell gives, for every element e of d, the
    // second derivative with the element of b at position s of the same cell (its partner), so cross terms go to the right pair
    bool any_multi = slots(b) > 1;
    for (int64_t d = 0; d < B && !any_multi; ++d) any_multi = !odd(d) && slots(d) > 1;
    if (!any_multi) continue;
    int64_t mb = slots(b);
    if (mb > 1 && b < (int64_t)c.rows_ncol.size() && c.rows_ncol[b] > 0) {
      // one pass per colour of places (rows_colour_slots): the partner of each element of d is the one place of b in
      // that colour that couples with its place, if any
      Tensor colour_of = c.rows_scol[b].index_select(0, at::arange(g[b].numel(), c.rows_scol[b].options()).remainder(mb));
      for (int64_t k = 0; k < c.rows_ncol[b]; ++k) {
        Tensor mask = colour_of.eq(k).to(lj.dtype()).view_as(g[b]);
        Vec hs2 = grad((g[b] * mask).sum(), cut.wide, graph, true);
        for (int64_t d = 0; d < B; ++d) {
          if (odd(d) || (slots(b) == 1 && slots(d) == 1)) continue;
          const Tensor& pe = c.rows_partner[b][k * B + d];
          if (!pe.defined() || !hs2[d].defined()) continue;
          int64_t md = slots(d);
          Tensor cd = c.rows_cell[d];
          Tensor sl_e = pe.index_select(0, at::arange(cd.size(0), pe.options()).remainder(md));
          Tensor valid = sl_e.ge(0);
          Tensor partner = cd * mb + sl_e.clamp_min(0);
          Tensor wbd = hs2[d].flatten() * pif.index_select(0, cd) * valid.to(lj.dtype());
          Tensor colb = c.rows_col[b].index_select(0, partner), jb = jac[b].index_select(0, partner);
          for (int64_t j = 0; j < colb.size(1); ++j)
            for (int64_t j2 = 0; j2 < c.rows_col[d].size(1); ++j2)
              flat2 = flat2.index_add(0, colb.select(1, j) * K1 + c.rows_col[d].select(1, j2), wbd * jb.select(1, j) * jac[d].select(1, j2));
        }
      }
      continue;
    }
    for (int64_t sl = 0; sl < mb; ++sl) {
      Tensor mask = at::arange(g[b].numel(), lj.options()).remainder(mb).eq(sl).to(lj.dtype()).view_as(g[b]);
      Vec hs2 = mb == 1 ? hs : grad((g[b] * mask).sum(), cut.wide, graph, true);
      for (int64_t d = 0; d < B; ++d) {
        if (odd(d) || (slots(b) == 1 && slots(d) == 1)) continue;
        Tensor cd = c.rows_cell[d];
        Tensor partner = cd * mb + sl;  // the element of b at position sl in the cell of each element of d
        Tensor wbd = hs2[d].flatten() * pif.index_select(0, cd);
        Tensor colb = c.rows_col[b].index_select(0, partner), jb = jac[b].index_select(0, partner);
        for (int64_t j = 0; j < colb.size(1); ++j)
          for (int64_t j2 = 0; j2 < c.rows_col[d].size(1); ++j2)
            flat2 = flat2.index_add(0, colb.select(1, j) * K1 + c.rows_col[d].select(1, j2), wbd * jb.select(1, j) * jac[d].select(1, j2));
      }
    }
  }
  tk.lap(5);  // 5: covariance and the rest
  Tensor cov;
  if (!has_wm) {
    Tensor G = flat.view({n, Q, K1}).narrow(2, 0, K), Gw = G * pi.unsqueeze(2), gbar = Gw.sum(1);
    cov = at::einsum("nqk,nql->kl", {Gw, G}) - gbar.t().mm(gbar);
  } else if (K_set == 1) {
    // ELBO (K = 1, M sets): linear weighted average over nodes has zero cross-node logsumexp covariance
    cov = at::zeros({K, K}, lj.options());
  } else {
    Tensor G4 = flat.view({n, M_sets, K_set, K1}).narrow(3, 0, K);
    Tensor Gw4 = G4 * pi.view({n, M_sets, K_set, 1});
    Tensor gbar3 = (G4 * pi3.unsqueeze(3)).sum(2);
    Tensor gbar_w = gbar3 * wm.view({1, M_sets, 1});
    cov = at::einsum("nmkp,nmkq->pq", {Gw4, G4}) - at::einsum("nmp,nmq->pq", {gbar_w, gbar3});
  }
  Tensor E = flat2.view({K1, K1}).narrow(0, 0, K).narrow(1, 0, K);
  // odd tensors: for every parameter one carries, one pass gives its pairs with all tensors (exact for any shapes)
  {
    Tensor Rm = at::zeros({K, K1}, lj.options()), Ro = at::zeros({K, K1}, lj.options());
    bool any = false;
    for (int64_t b = 0; b < B; ++b) {
      if (!odd(b)) continue;
      any = true;
      const Tensor& Jb = c.rows_pJ[b];
      Tensor used = Jb.ne(0).any(0);
      for (int64_t k = 0; k < K; ++k) {
        if (!used[k].item<bool>()) continue;
        Tensor wk = Jb.select(1, k).index_select(0, c.rows_ridx[b]).view_as(g[b]);
        Vec hs = grad((g[b] * wk).sum(), cut.wide, false, true);
        for (int64_t d = 0; d < B; ++d) {
          Tensor wd = hs[d].flatten() * pif.index_select(0, c.rows_cell[d]), row = at::zeros({K1}, lj.options());
          for (int64_t j2 = 0; j2 < c.rows_col[d].size(1); ++j2)
            row = row.index_add(0, c.rows_col[d].select(1, j2), wd * jac[d].select(1, j2));
          (odd(d) ? Ro : Rm).select(0, k).add_(row);
        }
      }
    }
    if (any) {
      Tensor rm = Rm.narrow(1, 0, K);
      E = E + rm + rm.t() + Ro.narrow(1, 0, K);
    }
  }
  if (ip == 0) {
    // the tensors that carry p are functions h(p): add sum_r dF/dh_r * d2h_r/dp2 (zero when h is linear). The graph from
    // p to h is small (no units, no nodes), so one pass per element of p costs little.
    Tensor F = wm_objective(S, wm);
    // dF/dh through the spread tensors, not straight from h: one h may be computed from another, and each must be held
    // fixed while the other moves
    Vec w = grad(F, cut.wide, false, true);
    Tensor s2 = at::zeros({}, lj.options());
    for (int64_t b = 0; b < B; ++b)
      s2 = s2 + (at::zeros({cut.pre[b].numel()}, lj.options()).index_add(0, c.rows_ridx[b], w[b].detach().flatten()) * cut.pre[b].flatten()).sum();
    Tensor g2 = grad(s2, {p}, true, true)[0], H2 = at::zeros({K, K}, lj.options());
    if (g2.requires_grad())
      for (int64_t j = 0; j < K; ++j) H2.select(0, j).copy_(grad(g2.select(0, j), {p}, false, true)[0]);
    return -(E + cov) + H2;
  }
  if (c.rows_nonlin) {
    // sum_r dF/dh_r * h''_r on the diagonal place of the one element of psi that h_r reads (F: minus the log marginal)
    Tensor F = wm_objective(S, wm);
    Vec w = grad(F, cut.wide, graph, true);
    Tensor flatd = at::zeros({K1}, lj.options());
    for (int64_t b = 0; b < B; ++b) {
      if (!h2_now[b].defined()) continue;
      Tensor wp = at::zeros({cut.pre[b].numel()}, lj.options()).index_add(0, c.rows_ridx[b], w[b].flatten());
      flatd = flatd.index_add(0, c.rows_pcol[b].select(1, 0), wp * h2_now[b]);
    }
    return -(E + cov) + at::diag(flatd.narrow(0, 0, K));
  }
  return -(E + cov);
}
// one backward pass per element of psi, nodes fixed: the reference for the check
Tensor fixed_hess(const Comp& c, const Tensor& x, const Tensor& logw, const Tensor& p, const Tensor& psi0, int ip = 1,
                  const Tensor& wm = Tensor()) {
  Tensor psi = (ip == 0 ? p : psi0).detach().clone().requires_grad_(true);
  Tensor y = wm_objective(tape_replay(c.all, ip == 0 ? in3(c, psi, psi0.detach(), x) : in3(c, p.detach(), psi, x))[0] + logw, wm);
  Tensor g = grad(y, {psi}, true, true)[0], H = at::zeros({psi.size(0), psi.size(0)}, psi.options());
  if (g.requires_grad())
    for (int64_t j = 0; j < psi.size(0); ++j) H.select(0, j).copy_(grad(g.select(0, j), {psi}, false, j + 1 < psi.size(0))[0]);
  return H;
}
// The same Hessian times the columns of V [K, k], one backward pass per column. Two symmetric matrices that agree on
// vectors with no special structure agree (a wrong element shows in the product), so this checks a Hessian at the cost of
// k passes instead of K.
Tensor fixed_hess_times(const Comp& c, const Tensor& x, const Tensor& logw, const Tensor& p, const Tensor& psi0, const Tensor& V,
                        const Tensor& wm = Tensor()) {
  Tensor psi = psi0.detach().clone().requires_grad_(true);
  Tensor y = wm_objective(tape_replay(c.all, in3(c, p.detach(), psi, x))[0] + logw, wm);
  Tensor g = grad(y, {psi}, true, true)[0], HV = at::zeros_like(V);
  if (g.requires_grad())
    for (int64_t j = 0; j < V.size(1); ++j) HV.select(1, j).copy_(grad((g * V.select(1, j)).sum(), {psi}, false, j + 1 < V.size(1))[0]);
  return HV;
}
// Fixed vectors for such a check: elements of size O(1) that follow no pattern of the parameters
Tensor probe_vectors(int64_t K, int64_t k, const at::TensorOptions& o) {
  Tensor i = at::arange(1, K + 1, o).unsqueeze(1), j = at::arange(1, k + 1, o).unsqueeze(0);
  Tensor f = at::sin(i * 12.9898 + j * 78.233) * 43758.5453;
  f = f - f.floor();  // in [0, 1)
  return (0.5 + f) * at::where((f * 1024).floor().remainder(2).eq(0), at::ones_like(f), -at::ones_like(f));
}
// modes 2 and 3 for one chunk, or an empty vector when the chunk cannot be done this way
Vec derive_rows(Chunk& ch, int mode, const Tensor& p0, const Tensor& psi0, const Tensor& M) {
  if (ch.comps.size() != 1 || ch.z.size(2) == 0) return {};
  if (ch.wm.defined() && (ch.wm.size(0) < 1 || ch.z.size(2) % ch.wm.size(0) != 0)) return {};
  Comp& c = ch.comps[0];
  if (c.n_class != 1) {
    if (c.rows_why.empty()) c.rows_why = "several latent classes require the general Hessian";
    return {};
  }
  if (c.rows_state < 0 || !c.all || psi0.size(0) == 0) return {};
  at::AutoGradMode on(true);
  UmTick tk(0);  // 0: fixed nodes
  Tensor x = fixed_nodes(c, ch.z, p0.detach(), psi0.detach(), false);
  tk.lap(7);
  if (c.rows_state == 0) {
    bool ok = rows_setup(c, x, ch.logw, p0, psi0);
    if (ok) {
      // checked at the start and at a fixed moved point: at the start psi is often 0, where exp(psi) and its derivatives
      // are all 1 and an error in the curvature term would not show
      Tensor mv = at::sin(at::arange(1, psi0.size(0) + 1, psi0.options()) * 1.7) * 0.4;
      for (int pt = 0; ok && pt < 2; ++pt) {
        Tensor psi_c = pt == 0 ? psi0.detach() : (psi0.detach() + mv);
        // the two Hessians are taken with the nodes held fixed, so they must agree at any nodes: keep x (a new mode at the
        // moved point could fail)
        Tensor psi = psi_c.clone().requires_grad_(true);
        Tensor Hs = rows_hess(c, x, ch.logw, p0.detach(), psi, false, 1, ch.wm).detach();
        double d, sc;
        if (Hs.size(0) <= 4) {
          Tensor Hr = fixed_hess(c, x, ch.logw, p0, psi_c, 1, ch.wm);
          d = (Hs - Hr).abs().max().item<double>(), sc = 1 + Hr.abs().max().item<double>();
        } else {
          Tensor V = probe_vectors(Hs.size(0), 3, Hs.options());
          Tensor HV = fixed_hess_times(c, x, ch.logw, p0, psi_c, V, ch.wm);
          d = std::max((Hs.matmul(V) - HV).abs().max().item<double>(), (Hs - Hs.mT()).abs().max().item<double>());
          sc = 1 + Hs.abs().max().item<double>();
        }
        if (!(d <= 1e-8 * sc)) {
          ok = false;
          c.rows_why = "the row by row Hessian differs from the one taken element by element (" + std::to_string(d / sc) +
                       (pt == 0 ? ", at the start)" : ", at a moved point)");
        }
      }
    }
    if (ok && c.pool) {
      std::lock_guard<std::mutex> lk(c.pool->mu);
      bool found = false;
      for (auto& st : c.pool->sets) {
        bool same = st[0].size() == c.rows_cell.size();
        for (size_t b = 0; same && b < st[0].size(); ++b)
          same = st[0][b].sizes() == c.rows_cell[b].sizes() && st[1][b].sizes() == c.rows_col[b].sizes() &&
                 at::equal(st[0][b], c.rows_cell[b]) && at::equal(st[1][b], c.rows_col[b]) && at::equal(st[2][b], c.rows_jac[b]);
        if (same) {
          c.rows_cell = st[0];
          c.rows_col = st[1];
          c.rows_jac = st[2];
          found = true;
          break;
        }
      }
      if (!found) c.pool->sets.push_back({c.rows_cell, c.rows_col, c.rows_jac});
    }
    c.rows_state = ok ? 1 : -1;
    if (std::getenv("LUMOS_UM_ROWS_INFO"))
      um_log(std::string("unit marginal rows: ") + (ok ? "in use" : c.rows_why) + "\n");
    if (!ok) return {};
  }
  bool third = mode == 3;
  Tensor p = p0.detach().clone().requires_grad_(third), psi = psi0.detach().clone().requires_grad_(true);
  tk.lap(1);  // 1: marginal forward
  Tensor y = marginal(ch, p, psi, 1);
  if (third) x = fixed_nodes(c, ch.z, p, psi, true);
  tk.lap(7);
  Tensor H = rows_hess(c, x, ch.logw, p, psi, third, 1, ch.wm);
  tk.lap(6);  // 6: final grads
  Vec out = !third ? Vec{y.detach(), grad(y, {psi}, false, false)[0], H.detach()} : grad(y + 0.5 * (M * H).sum(), {p, psi}, false, false);
  return out;
}

// Mode 7 for one chunk: the Hessian in p of minus the sum of the log integrals, row by row with the nodes held fixed
// (one more Newton step from the mode found, as fixed_nodes does). Empty when the chunk cannot be done this way.
// The first chunk to come here compares the result with one pass per element of p, on a few units.
Tensor hess_p_rows(Chunk& ch, const Tensor& p0, const Tensor& psi0) {
  auto note_why = [&](Comp& c0, const std::string& w) {
    if (w.empty()) return;
    c0.outer_why = w;
    if (c0.pool) {
      std::lock_guard<std::mutex> lk(c0.pool->mu);
      if (c0.pool->outer_why.empty()) c0.pool->outer_why = w;
    }
  };
  if (ch.comps.size() != 1) {
    if (!ch.comps.empty()) note_why(ch.comps[0], "several latent-class components require the general Hessian");
    return {};
  }
  Comp& c0 = ch.comps[0];
  if (c0.n_class != 1) {
    note_why(c0, "several latent classes require the general Hessian");
    return {};
  }
  if (ch.z.size(2) < 2) {
    note_why(c0, "fewer than 2 quadrature nodes require the general Hessian");
    return {};
  }
  if (ch.wm.defined() && (ch.wm.size(0) < 1 || ch.z.size(2) % ch.wm.size(0) != 0)) {
    note_why(c0, "node weights wm do not evenly divide the quadrature nodes");
    return {};
  }
  if (!c0.all || !c0.pool || c0.pool->outer.load() < 0 || p0.size(0) == 0) return {};
  at::AutoGradMode on(true);
  Tensor x = fixed_nodes(c0, ch.z, p0.detach(), psi0.detach(), false);
  Comp c = c0;  // the index is made for this call only: it holds at p0
  if (!rows_setup(c, x, ch.logw, p0, psi0, 0)) {
    note_why(c0, c.rows_why);
    if (std::getenv("LUMOS_UM_ROWS_INFO")) um_log("unit marginal rows in p: " + c.rows_why + "\n");
    return {};
  }
  if (c0.pool->outer.load() == 0) {
    std::lock_guard<std::mutex> lk(c0.pool->mu);
    if (c0.pool->outer.load() < 0) return {};
    if (c0.pool->outer.load() == 0) {
      int64_t m = std::min<int64_t>(x.size(1), 4);
      Comp s = c0;
      for (Tensor& t : s.dat) t = t.narrow(0, 0, m);
      Tensor xs = x.narrow(1, 0, m), lw = ch.logw.size(0) > 1 ? ch.logw.narrow(0, 0, m) : ch.logw;
      if (!rows_setup(s, xs, lw, p0, psi0, 0)) {
        // Sub-chunk setup failed (e.g. first 4 units all in flat tail): fall back for this chunk only without poisoning pool->outer
        c0.outer_why = "4-unit check skipped (" + s.rows_why + ")";
        if (c0.pool->outer_why.empty()) c0.pool->outer_why = c0.outer_why;
        if (std::getenv("LUMOS_UM_ROWS_INFO"))
          um_log("unit marginal rows in p: 4-unit check skipped (" + s.rows_why + ")\n");
        return {};
      }
      Tensor Hs = rows_hess(s, xs, lw, p0.detach().clone().requires_grad_(true), psi0.detach(), false, 0, ch.wm).detach();
      Tensor Hr = fixed_hess(s, xs, lw, p0, psi0, 0, ch.wm);
      double d = (Hs - Hr).abs().max().item<double>();
      double sc = 1 + Hr.abs().max().item<double>();
      bool ok = d <= 1e-8 * sc;
      if (std::getenv("LUMOS_UM_ROWS_INFO")) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "unit marginal rows in p: %s (%.3g)\n",
                      ok ? "in use" : "differs from the Hessian taken element by element", d / sc);
        um_log(buf);
      }
      if (!ok) {
        c0.pool->outer = -1;
        c0.outer_why = "the row by row Hessian in p differs from the element by element Hessian (" + std::to_string(d / sc) + ")";
        if (c0.pool->outer_why.empty()) c0.pool->outer_why = c0.outer_why;
        return {};
      }
      c0.pool->outer = 1;
    }
  }
  Tensor Hrows = rows_hess(c, x, ch.logw, p0.detach().clone().requires_grad_(true), psi0.detach(), false, 0, ch.wm).detach();
  if (std::getenv("LUMOS_UM_ROWS_FULLCHECK")) {
    Tensor Hr = fixed_hess(c, x, ch.logw, p0, psi0, 0, ch.wm);
    char buf[200];
    std::snprintf(buf, sizeof(buf), "full-chunk check: n %lld, max diff %.3g, scale %.3g\n", (long long)x.size(1), (Hrows - Hr).abs().max().item<double>(), Hr.abs().max().item<double>());
    um_log(buf);
  }
  return Hrows;
}

// mode 0: f. 1: f, df/dpsi. 2: f, df/dpsi, d2f/dpsi2. 3: d/d(p, psi) of f + 1/2 sum(M * d2f/dpsi2), M fixed.
// 4: d/dp of M'(df/dpsi). 5: df/dp. 6: d2f/dp2. 7 (core_um_eval): d2f/dp2 with the nodes held fixed, row by row.
// 8: f, df/dp. 13: f, df/dp, df/dpsi (single k = 1 pass, for CVI / joint outer+psi optimization).
template <class F>
Vec derive(F f, int mode, const Tensor& p0, const Tensor& psi0, const Tensor& M) {
  if (mode == 0) {
    at::NoGradGuard ng;
    return {f(p0, psi0, 0)};
  }
  at::AutoGradMode on(true);
  bool wp = mode >= 3, wu = mode < 5 || mode == 13;
  Tensor p = p0.detach().clone().requires_grad_(wp), psi = psi0.detach().clone().requires_grad_(wu);
  Tensor y = f(p, psi, mode == 1 || mode == 5 || mode == 8 || mode == 13 ? 1 : 2);
  if (mode == 5) return {grad(y, {p}, false, false)[0]};
  if (mode == 8) return {y.detach(), grad(y, {p}, false, false)[0]};
  if (mode == 13) {
    Vec g = grad(y, {p, psi}, false, false);
    return {y.detach(), g[0], g[1]};
  }
  if (mode == 6) {
    Tensor g = grad(y, {p}, true, true)[0], H = at::zeros({p.size(0), p.size(0)}, p.options());
    if (g.requires_grad())
      for (int64_t j = 0; j < p.size(0); ++j) H.select(0, j).copy_(grad(g.select(0, j), {p}, false, j + 1 < p.size(0))[0]);
    return {H};
  }
  if (mode == 1) return {y.detach(), grad(y, {psi}, false, false)[0]};
  Tensor g = grad(y, {psi}, true, true)[0];
  if (mode == 4) return {grad((M * g).sum(), {p}, false, false)[0]};
  int64_t K = psi.size(0);
  if (mode == 2) {
    Tensor H = at::zeros({K, K}, psi.options());
    if (g.requires_grad())
      for (int64_t j = 0; j < K; ++j) H.select(0, j).copy_(grad(g.select(0, j), {psi}, false, j + 1 < K)[0]);
    return {y.detach(), g.detach(), H};
  }
  Tensor s = y;
  if (g.requires_grad())
    for (int64_t j = 0; j < K; ++j) s = s + 0.5 * (M.select(0, j) * grad(g.select(0, j), {psi}, true, true)[0]).sum();
  return grad(s, {p, psi}, false, false);
}
}  // namespace

void* core_um_new(void* extra, const std::vector<std::vector<void*>>& one, const std::vector<std::vector<void*>>& all,
                  const std::vector<void*>& nodes, const std::vector<void*>& logw) {
  auto* m = new Marginal();
  m->extra = extra;
  int64_t offset = 0;  // the units of the chunks follow one another (unit_post and unit_sir place results by start)
  for (size_t i = 0; i < one.size(); ++i) {
    Chunk c;
    c.z = lumos_shim::tensor(nodes[i]).contiguous();
    c.logw = lumos_shim::tensor(logw[i]);
    c.start = offset;
    c.n = c.z.size(0);
    offset += c.n;
    for (size_t j = 0; j < one[i].size(); ++j) {
      Comp q;
      q.one = one[i][j];
      q.all = all[i][j];
      q.u = at::zeros({c.z.size(0), c.z.size(1)}, c.z.options());
      c.comps.push_back(std::move(q));
    }
    m->chunks.push_back(std::move(c));
  }
  return m;
}
// One tape for every chunk, with the data as inputs: tape of (p, psi, u[Q, n, d], data...) -> [n, Q], replayable at any
// n and Q. data: tensors whose first dimension is the unit. z: [1, d, Q], logw: [1, Q], the same for every unit.
// Nothing is kept per chunk but views of the data, the last modes and (with rows) the row index of the Hessian.
// tapes: one, or one per latent class (each including the log class probability): every class gets its own mode and
// nodes, and the classes are summed with logsumexp. All classes read the same data.
void* core_um_new_data(void* extra, const std::vector<void*>& tapes, const std::vector<void*>& data, int64_t n_unit,
                       int64_t chunk, void* z_, void* logw_, void* wm_, void* shift_, double shift_scale, int64_t n_class) {
  if (n_unit < 1) throw std::runtime_error("unit marginal: n_unit must be at least 1");
  if (chunk < 1) throw std::runtime_error("unit marginal: chunk must be at least 1");
  if (n_class < 1) throw std::runtime_error("unit marginal: n_class must be at least 1");
  if (n_class > 1 && tapes.size() > 1) throw std::runtime_error("unit marginal: n_class > 1 requires a single vectorized tape");
  if (!(shift_scale > 0.0) || !std::isfinite(shift_scale)) throw std::runtime_error("unit marginal: shift_scale must be finite and positive");
  auto* m = new Marginal();
  m->extra = extra;
  Tensor z = lumos_shim::tensor(z_).detach(), logw = lumos_shim::tensor(logw_).detach();
  auto pool = std::make_shared<RowsPool>();
  for (int64_t a = 0; a < n_unit; a += chunk) {
    int64_t n = std::min(chunk, n_unit - a);
    Chunk c;
    // z [1, d, Q] and logw [1, Q]: the same nodes for every unit. z [N, d, Q] and logw [N, Q]: each unit its own (views).
    c.z = z.size(0) == n_unit && n_unit > 1 ? z.narrow(0, a, n) : z;
    c.logw = logw.size(0) == n_unit && n_unit > 1 ? logw.narrow(0, a, n) : logw;
    c.start = a;
    c.n = n;
    if (wm_) c.wm = lumos_shim::tensor(wm_).detach();
    if (shift_) c.shift = lumos_shim::tensor(shift_).detach().narrow(0, a, n);
    c.shift_scale = shift_scale;
    for (void* tape : tapes) {
      Comp q;
      q.one = tape;
      q.all = tape;
      q.n_class = n_class;
      q.pool = pool;
      for (void* d : data) q.dat.push_back(lumos_shim::tensor(d).detach().narrow(0, a, n));
      q.u = n_class == 1 ? at::zeros({n, z.size(1)}, z.options()) : at::zeros({n, n_class, z.size(1)}, z.options());
      c.comps.push_back(std::move(q));
    }
    m->chunks.push_back(std::move(c));
  }
  return m;
}
void core_um_free(void* h) { delete static_cast<Marginal*>(h); }
// A second marginal over the same tapes and data: the tapes, the data views, the nodes and the shared row-index pool are
// read only and shared (Tensor handles and pointers are copied, not the storage); what an evaluation changes (each
// component's last modes u and where they were solved, the per-chunk node buffers swapped in by ChunkNodes, the row
// setup of each component) is the clone's own. Several chains can then evaluate at once without one recording per chain.
void* core_um_clone(void* h) {
  const auto* src = static_cast<const Marginal*>(h);
  auto* m = new Marginal(*src);
  for (auto& c : m->chunks)
    for (auto& q : c.comps) {
      if (q.u.defined()) q.u = q.u.detach().clone();
      if (q.p_at.defined()) q.p_at = q.p_at.detach().clone();
      if (q.psi_at.defined()) q.psi_at = q.psi_at.detach().clone();
    }
  return m;
}

// Learned embeddings: each unit's centre m [N, d] and scale s [N, d, d] (lower triangle, log scale on the diagonal) are
// parameters, nothing is solved. f = extra(p) - sum_i { sum_m wm logsumexp_k [ log p(y_i, m_i + A_i z) + log w ] + log|A_i| }.
// Returns f, and with grad: df/dp, df/dm, df/ds. For marginals made by core_um_new_data only.
// {f} or {f, df/dp, df/dm, df/ds} as tensors (core_um_learned() hands them to R)
Vec um_learned(Marginal* mg, const Tensor& p_in, const Tensor& m_in, const Tensor& s_in, int with_grad, int threads) {
  Tensor p0 = p_in.detach(), m0 = m_in.detach(), s0 = s_in.detach();
  Tensor none = at::zeros({0}, p0.options());
  int off = mg->extra ? 1 : 0, n = (int)mg->chunks.size() + off;
  std::vector<Vec> res(n);
  std::atomic<int> next{0};
  std::string err;
  std::mutex mu;
  auto work = [&]() {
    for (int i; (i = next++) < n;) {
      try {
        at::AutoGradMode on(with_grad != 0);
        Tensor p = p0.clone().requires_grad_(with_grad != 0);
        if (i < off) {
          Tensor y = tape_replay(mg->extra, {p, none})[0].sum();
          res[i] = {y.detach()};
          if (with_grad) res[i].push_back(grad(y, {p}, false, false)[0]);
        } else {
          Chunk& c = mg->chunks[i - off];
          ChunkNodes nodes_now(c);
          if (c.comps.size() != 1 || c.comps[0].n_class != 1) throw std::runtime_error("unit marginal: learned centres and scales do not take latent classes");
          const Comp& q = c.comps[0];
          Tensor m = m0.narrow(0, c.start, c.n).clone().requires_grad_(with_grad != 0);
          Tensor s = s0.narrow(0, c.start, c.n).clone().requires_grad_(with_grad != 0);
          Tensor dg = s.diagonal(0, 1, 2), A = s.tril(-1) + at::diag_embed(dg.exp());
          Tensor x = m.unsqueeze(0) + A.matmul(c.z).permute({2, 0, 1});
          Tensor v = tape_replay(q.all, in3(q, p, none, x))[0] + c.logw;
          if (c.wm.defined()) {
            int64_t M = c.wm.size(0);
            v = (at::logsumexp(v.view({v.size(0), M, v.size(1) / M}), {2}) * c.wm).sum(1);
          } else {
            v = at::logsumexp(v, {1});
          }
          Tensor y = -(v + dg.sum(1)).sum();
          res[i] = {y.detach()};
          if (with_grad) {
            Vec g = grad(y, {p, m, s}, false, false);
            res[i].insert(res[i].end(), g.begin(), g.end());
          }
        }
      } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lk(mu);
        if (err.empty()) err = e.what();
        next = n;
      } catch (...) {
        std::lock_guard<std::mutex> lk(mu);
        if (err.empty()) err = "unit marginal: unknown C++ exception";
        next = n;
      }
    }
  };
  threads = std::min(std::max(threads, 1), n);
  run_threads(threads, work);
  if (!err.empty()) throw std::runtime_error(err);
  at::NoGradGuard ng;
  Tensor f = res[0][0];
  for (int i = 1; i < n; ++i) f = f + res[i][0];
  Vec out{f};
  if (with_grad) {
    Tensor gp = res[0][1];
    Vec gm, gs;
    for (int i = 1; i < n; ++i) gp = gp + res[i][1];
    for (int i = off; i < n; ++i) {
      gm.push_back(res[i][2]);
      gs.push_back(res[i][3]);
    }
    out.push_back(gp);
    out.push_back(at::cat(gm, 0));
    out.push_back(at::cat(gs, 0));
  }
  return out;
}

// for lumos_func.cpp and the R side (lumos_local_threads())
int core_threads_settable() { return threads_settable(); }

std::vector<void*> core_um_learned(void* h, void* p_, void* m_, void* s_, int with_grad, int threads) {
  Vec r = um_learned(static_cast<Marginal*>(h), lumos_shim::tensor(p_), lumos_shim::tensor(m_), lumos_shim::tensor(s_), with_grad, threads);
  std::vector<void*> out;
  for (auto& t : r) out.push_back(lumos_shim::raw(t));
  return out;
}


static Vec um_eval_vec(Marginal* m, int mode_raw, const Tensor& p, const Tensor& psi, const Tensor& M, int threads) {
  double t_start = um_time_on() ? um_now() : 0;
  std::atomic<long long> t_mode_us{0};
  // 16 added to the mode: take the Hessian in psi row by row where a chunk allows it (derive_rows)
  // 32 added to the mode (rows = "fixed"): keep exact fixed-node rows_hess without comparing against moving-node general(2)
  bool rows_fixed = (mode_raw & 32) != 0;
  bool rows = (mode_raw & 16) != 0 || rows_fixed;
  int mode = mode_raw & 15;
  bool fixed_p = mode == 7;  // falls back to mode 6 chunk by chunk
  if (fixed_p) mode = 6;
  int off = m->extra ? 1 : 0, n = (int)m->chunks.size() + off;
  // When all chunks share one tape (core_um_new_data), hoist outer-invariant prefix ops (depending only on p, psi)
  // ONCE under NoGradGuard and reuse across every chunk and every Newton / line-search iteration in solve_mode().
  void* shared_tape = nullptr;
  if (um_hoist_on() && !m->chunks.empty() && m->chunks[0].comps.size() == 1) {
    shared_tape = m->chunks[0].comps[0].one;
    for (const Chunk& ch : m->chunks)
      if (ch.comps.size() != 1 || ch.comps[0].one != shared_tape) { shared_tape = nullptr; break; }
  }
  TapeHoist shared_ng;
  const TapeHoist* shared_ng_ptr = nullptr;
  if (shared_tape) {
    at::NoGradGuard ng;
    shared_ng = tape_eval_pre(shared_tape, 3, {p.detach(), psi.detach()});
    shared_ng_ptr = &shared_ng;
  }
  std::vector<Vec> res(n);
  std::atomic<int> next{0};
  std::string err;
  std::mutex mu;
  auto work = [&]() {
    for (int i; (i = next++) < n;) {
      try {
        if (i < off) {
          res[i] = derive([&](const Tensor& a, const Tensor& b, int) { return tape_replay(m->extra, {a, b})[0].sum(); }, mode, p, psi, M);
          if (fixed_p) res[i].push_back(at::zeros({2}, at::kDouble));
        } else {
          Chunk& c = m->chunks[i - off];
          ChunkNodes nodes_now(c);
          {
            double t0 = um_time_on() ? um_now() : 0;
            at::AutoGradMode on(true);
            for (Comp& q : c.comps) solve_mode(q, p, psi, 1e-6, shared_ng_ptr);
            if (um_time_on()) t_mode_us += (long long)((um_now() - t0) * 1e6);
          }
          auto general = [&](int md) {
            return derive([&](const Tensor& a, const Tensor& b, int k) {
              at::AutoGradMode on(true);
              return marginal(c, a, b, k);
            }, md, p, psi, M);
          };
          if ((mode == 2 || mode == 3) && rows) {
            // Holding the nodes fixed is an approximation that needs enough nodes (with one node it drops the whole
            // effect of the mode on the Hessian): the first time, compare with the general Hessian of this chunk.
            Comp& q0 = c.comps[0];
            if (c.comps.size() == 1 && q0.rows_state >= 0 && q0.rows_state < 2) {
              Vec a = derive_rows(c, 2, p, psi, M);
              if (!a.empty()) {
                if (rows_fixed) {
                  q0.rows_state = 2;
                  if (mode == 2) res[i] = a;
                } else {
                  Vec full = general(2);
                  const Tensor& Hg = full[2];
                  double d = (a[2] - Hg).abs().max().item<double>(), sc = 1 + Hg.abs().max().item<double>();
                  q0.rows_state = d <= 1e-3 * sc ? 2 : -1;
                  if (q0.rows_state < 0) q0.rows_why = "with the nodes held fixed the Hessian is off by " + std::to_string(d / sc);
                  if (std::getenv("LUMOS_UM_ROWS_INFO")) {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf), "unit marginal rows: %s (%.3g)\n",
                                  q0.rows_state > 0 ? "accurate" : q0.rows_why.c_str(), d / sc);
                    um_log(buf);
                  }
                  if (mode == 2) res[i] = q0.rows_state > 0 ? a : full;  // this mode is done: keep what was computed
                }
              }
            }
            if (res[i].empty()) res[i] = derive_rows(c, mode, p, psi, M);
          }
          bool used = false;
          if (fixed_p) {
            Tensor H = hess_p_rows(c, p, psi);
            if (H.defined()) {
              res[i] = {H};
              used = true;
            }
          }
          if (res[i].empty()) res[i] = general(mode);
          // mode 7 also returns [chunks that held the nodes fixed, chunks]
          if (fixed_p) res[i].push_back(at::stack({at::scalar_tensor(used ? 1.0 : 0.0, at::kDouble), at::scalar_tensor(1.0, at::kDouble)}));
          for (Tensor& t : res[i]) t = t.detach();
        }
      } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lk(mu);
        if (err.empty()) err = e.what();
        next = n;
      } catch (...) {
        std::lock_guard<std::mutex> lk(mu);
        if (err.empty()) err = "unit marginal: unknown C++ exception";
        next = n;
      }
    }
  };
  threads = std::min(std::max(threads, 1), n);
  run_threads(threads, work);
  if (!err.empty()) throw std::runtime_error(err);
  if (um_time_on()) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "[um_time] mode %d rows %d wall %.4f solve_mode_cpu %.4f sec %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",
                  mode_raw & 15, (int)rows, um_now() - t_start, t_mode_us.load() / 1e6, um_tsec[0].exchange(0) / 1e6,
                  um_tsec[1].exchange(0) / 1e6, um_tsec[2].exchange(0) / 1e6, um_tsec[3].exchange(0) / 1e6,
                  um_tsec[4].exchange(0) / 1e6, um_tsec[5].exchange(0) / 1e6, um_tsec[6].exchange(0) / 1e6);
    um_log(buf);
  }
  at::NoGradGuard ng;
  Vec tot = res[0];
  for (int i = 1; i < n; ++i)
    for (size_t j = 0; j < tot.size(); ++j) tot[j] = tot[j] + res[i][j];
  return tot;
}

// Per-chain damped Newton Laplace solve over psi inside C++ (avoids R lock-step barrier across chains).
// Returns {f_lap, s_hat, H} if !need_grad, or {f_lap, g_p, s_hat, H} if need_grad.
static Vec um_solve_psi_laplace(Marginal* m, int rows_flag, const Tensor& p, const Tensor& s0, int threads, bool need_grad) {
  at::NoGradGuard ng;
  int flag = rows_flag & 48;
  Tensor s = s0.detach().clone();
  Tensor none;
  int64_t q = s.numel();
  if (q == 0) throw std::runtime_error("unit marginal: laplace_psi requires a non-empty psi vector");
  auto all_finite = [](const Tensor& t) { return t.isfinite().all().item<bool>(); };
  Vec r = um_eval_vec(m, 2 | flag, p, s, none, threads);
  if (!all_finite(r[0]) || !all_finite(r[1]) || !all_finite(r[2])) {
    throw std::runtime_error("unit marginal: non-finite value, gradient, or Hessian at initial psi");
  }
  for (int it = 0; it < 50; ++it) {
    Tensor H = 0.5 * (r[2] + r[2].t());
    auto ch = at::linalg_cholesky_ex(H);
    Tensor step;
    if (std::get<1>(ch).item<int64_t>() == 0) {
      step = -at::cholesky_solve(r[1].unsqueeze(1), std::get<0>(ch)).squeeze(1);
    } else {
      auto eg = at::linalg_eigh(H);
      Tensor lam = std::get<0>(eg).abs().clamp_min(1e-6);
      Tensor V = std::get<1>(eg);
      step = -V.matmul(V.t().matmul(r[1].unsqueeze(1)) / lam.unsqueeze(1)).squeeze(1);
    }
    // the next step is already below the stopping size: stop here instead of evaluating (value, gradient, Hessian) at a
    // point that differs by less than 1e-8 (the check after the line search below would stop one evaluation later)
    if (step.abs().max().item<double>() < 1e-8) break;
    double f_old = r[0].item<double>();
    double al = 1.0;
    Vec rc;
    bool accepted = false;
    while (al >= 1e-6) {
      Tensor s_try = s + al * step;
      if (al == 1.0) {
        try {
          Vec cand = um_eval_vec(m, 2 | flag, p, s_try, none, threads);
          if (all_finite(cand[0]) && all_finite(cand[1]) && all_finite(cand[2]) &&
              cand[0].item<double>() <= f_old + 1e-10 * std::max(1.0, std::abs(f_old))) {
            rc = std::move(cand);
            accepted = true;
            break;
          }
        } catch (...) {
        }
      } else {
        try {
          Vec f_cand = um_eval_vec(m, 0 | flag, p, s_try, none, threads);
          if (all_finite(f_cand[0]) && f_cand[0].item<double>() <= f_old + 1e-10 * std::max(1.0, std::abs(f_old))) {
            Vec cand = um_eval_vec(m, 2 | flag, p, s_try, none, threads);
            if (all_finite(cand[0]) && all_finite(cand[1]) && all_finite(cand[2])) {
              rc = std::move(cand);
              accepted = true;
              break;
            }
          }
        } catch (...) {
        }
      }
      al *= 0.5;
    }
    if (!accepted) {
      throw std::runtime_error("unit marginal: inner solve for psi could not decrease the objective");
    }
    s = s + al * step;
    r = std::move(rc);
    if (step.abs().max().item<double>() * al < 1e-8) break;
  }
  double g_end = r[1].abs().max().item<double>();
  double h_sc = 1.0 + r[2].abs().max().item<double>();
  if (!std::isfinite(g_end) || g_end > 1e-4 * h_sc) {
    throw std::runtime_error("unit marginal: inner solve for psi did not converge in 50 steps");
  }
  Tensor H = 0.5 * (r[2] + r[2].t());
  auto ch = at::linalg_cholesky_ex(H);
  if (std::get<1>(ch).item<int64_t>() != 0) {
    throw std::runtime_error("unit marginal: the psi Hessian is not positive definite");
  }
  Tensor L = std::get<0>(ch);
  const double half_log_2pi = 0.5 * std::log(2.0 * std::acos(-1.0));
  Tensor f_lap = r[0] + L.diagonal().log().sum() - (double)q * half_log_2pi;
  if (!need_grad) {
    return {f_lap.detach(), s.detach(), H.detach()};
  }
  Tensor W = at::cholesky_inverse(L);
  Vec a = um_eval_vec(m, 3 | flag, p, s, W, threads);
  Tensor v = W.matmul(a[1]);
  Vec cr = um_eval_vec(m, 4 | flag, p, s, v, threads);
  return {f_lap.detach(), (a[0] - cr[0]).detach(), s.detach(), H.detach()};
}

// One-dimensional inverse-CDF draws (mode 14, "unit_draw"). The log density of a unit is known at the 25 points
// z = sinh(-3.84, -3.52, ..., 3.84) of the Laplace scale. Between two points it is interpolated by the cubic through the four
// nearest ones (exact for a normal) on 3 equal parts, each log-linear, and the CDF of that is inverted at the uniform
// number. The cubic is a line plus a weighted mean of the curvatures of the two neighbouring triples. Where these differ
// in sign or by more than a factor of 3 (a cliff), the smaller one limits it, so it cannot overshoot. A cell with a zero
// density at an end gets no mass. The R path (um_draw_grid() in um_draws.R) does the same steps.
constexpr int DRAW_G = 25, DRAW_P = 3;
static const double* draw_grid() {
  static const std::vector<double> z = [] {
    std::vector<double> v(DRAW_G);
    for (int j = 0; j < DRAW_G; ++j) v[j] = std::sinh(-3.84 + 0.32 * j);
    return v;
  }();
  return z.data();
}
static double draw_grid_inverse(const double* lf, double u) {
  constexpr int G = DRAW_G, P = DRAW_P;
  const double* z = draw_grid();
  const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
  double top = -inf;
  for (int j = 0; j < G; ++j)
    if (std::isfinite(lf[j])) top = std::max(top, lf[j]);
  if (!std::isfinite(top)) return nan;
  double v[G], D[G], dl[(G - 1) * P], m[(G - 1) * P], tot = 0;
  for (int j = 0; j < G; ++j) v[j] = std::isfinite(lf[j]) ? lf[j] - top : -inf;
  D[0] = D[G - 1] = nan;
  for (int j = 1; j < G - 1; ++j)
    D[j] = ((v[j + 1] - v[j]) / (z[j + 1] - z[j]) - (v[j] - v[j - 1]) / (z[j] - z[j - 1])) / (z[j + 1] - z[j - 1]);
  for (int j = 0; j < G - 1; ++j) {
    double* mj = m + j * P;
    if (!std::isfinite(v[j]) || !std::isfinite(v[j + 1]) || std::max(v[j], v[j + 1]) < -40) {
      for (int s = 0; s < P; ++s) mj[s] = dl[j * P + s] = 0;
      continue;
    }
    double a = D[j], b = D[j + 1], h = (z[j + 1] - z[j]) / P, cap = inf;
    if (j == 0) a = b;
    if (j == G - 2) b = a;
    if (!std::isfinite(a) || !std::isfinite(b) || a * b <= 0) a = b = 0;
    cap = 3 * std::min(std::fabs(a), std::fabs(b));
    double za = z[std::max(j - 1, 0)], zb = z[std::min(j + 2, G - 1)], l0 = v[j];
    for (int s = 1; s <= P; ++s) {
      double x = z[j] + h * s, l1 = v[j + 1];
      if (s < P) {
        double c = ((zb - x) * a + (x - za) * b) / (zb - za);
        c = std::min(std::max(c, -cap), cap);
        l1 = v[j] + (v[j + 1] - v[j]) * s / P + (x - z[j]) * (x - z[j + 1]) * c;
      }
      double e = l1 - l0;
      dl[j * P + s - 1] = e;
      mj[s - 1] = h * std::exp(l0) * (std::fabs(e) < 1e-8 ? 1 + 0.5 * e : std::expm1(e) / e);
      tot += mj[s - 1];
      l0 = l1;
    }
  }
  double r = u * tot;
  int at = -1;
  for (int i = 0; i < (G - 1) * P; ++i) {
    if (m[i] <= 0) continue;
    at = i;
    if (r <= m[i]) break;
    r -= m[i];
  }
  if (at < 0) return nan;
  double f = std::min(std::max(r / m[at], 0.0), 1.0), e = dl[at];
  double t = std::fabs(e) < 1e-8 ? f : std::log1p(f * std::expm1(e)) / e;
  int j = at / P;
  return z[j] + (z[j + 1] - z[j]) * (at % P + t) / P;
}

// Posterior mean and SD of every unit's latent values at (p, psi) (mode 11, "unit_post"). The nodes of the integral are
// placed at each unit's mode, x = u + L^-T z (L L^T = minus the Hessian there, as in log_integral), and weighted by
// softmax(log joint + log w). plugin (or a chunk without nodes): the mode and the SDs of (-H)^-1 (Laplace). Chunks run on
// several threads; the result is in unit order. One component and one node set only.
// Returns {mean [N, d], sd [N, d]}.
// U defined (mode 12, "unit_sir"): U [N] holds one uniform number per unit, and each unit draws one node with
// probability equal to its weight (sampling importance resampling: the first node whose cumulative weight reaches U).
// Returns {draw [N, d]}.
// cont (mode 14, "unit_draw"): a draw from the continuous posterior of every unit instead of one of its nodes. U [N]
// (d = 1): uniform numbers for the inverse CDF, see draw_grid_inverse(). U [N, K, d + 1]: K proposals z of a t
// distribution with 4 df around the mode (x = u + L^-T z) and the log of a uniform number; an independence Metropolis
// chain runs through them from the first one, and its last state is the draw. Returns {draw [N, d], accepted share [N] (1 for d = 1)}.
static Vec um_unit_post(Marginal* m, const Tensor& p, const Tensor& psi, bool plugin, const Tensor& U, int threads, bool cont = false) {
  bool sir = U.defined() && !cont;
  int64_t n_units = 0;
  for (auto& c : m->chunks) n_units += c.n;
  if (cont && (!U.defined() || (U.dim() != 1 && U.dim() != 3) || U.size(0) != n_units))
    throw std::runtime_error("unit marginal: unit_draw needs M as [N] or [N, K, d + 1]");
  int n = (int)m->chunks.size();
  std::vector<Vec> res(n);
  std::atomic<int> next{0};
  std::string err;
  std::mutex mu;
  auto work = [&]() {
    for (int i; (i = next++) < n;) {
      try {
        Chunk& c = m->chunks[i];
        if (c.comps.size() != 1 || c.comps[0].n_class != 1 || c.wm.defined())
          throw std::runtime_error("unit marginal: unit_post needs one component and one node set");
        std::unique_ptr<ChunkNodes> nodes_now(cont ? nullptr : new ChunkNodes(c));
        Comp& q = c.comps[0];
        Tensor H, ud;
        {
          at::AutoGradMode on(true);
          solve_mode(q, p, psi, 1e-6);
          Tensor u = q.u.detach().clone().requires_grad_(true);
          H = grad_hess(q, p, psi, u, false).H.detach();
          ud = u.detach();
        }
        at::NoGradGuard ng;
        auto ch = at::linalg_cholesky_ex(-0.5 * (H + H.mT()));
        int64_t n_bad = std::get<1>(ch).ne(0).sum().item<int64_t>();
        if (n_bad > 0)
          throw std::runtime_error("unit marginal: for " + std::to_string(n_bad) + " of " + std::to_string(ud.size(0)) +
                                   " units the point found is not a maximum of the log joint density");
        Tensor L = std::get<0>(ch);
        if (sir && c.z.size(2) == 0) throw std::runtime_error("unit marginal: unit_sir needs nodes");
        auto lj_at = [&](const Tensor& x) {
          if (q.all) return tape_replay(q.all, in3(q, p, psi, x))[0];
          Vec cols;
          for (int64_t k = 0; k < x.size(0); ++k) cols.push_back(tape_replay(q.one, in3(q, p, psi, x.narrow(0, k, 1)))[0]);
          return at::cat(cols, 1);
        };
        if (cont) {
          int64_t nu = ud.size(0), d = ud.size(1);
          Tensor acc = at::ones({nu}, ud.options());
          Tensor r = U.narrow(0, c.start, c.n);
          if (U.dim() == 1) {
            if (d != 1) throw std::runtime_error("unit marginal: unit_draw with M [N] needs one latent dimension");
            Tensor zg = at::from_blob(const_cast<double*>(draw_grid()), {DRAW_G, 1, 1}, at::kDouble).to(ud.options());
            Tensor scale = L.reciprocal().reshape({1, nu, 1});
            Tensor lj = lj_at(ud.unsqueeze(0) + zg * scale).to(at::kCPU, at::kDouble).contiguous();
            Tensor rc = r.to(at::kCPU, at::kDouble).contiguous(), out = at::empty({nu}, at::TensorOptions(at::kDouble));
            for (int64_t i = 0; i < nu; ++i)
              out.data_ptr<double>()[i] = draw_grid_inverse(lj.data_ptr<double>() + i * DRAW_G, rc.data_ptr<double>()[i]);
            res[i] = {ud + out.to(ud.options()).unsqueeze(1) * scale.squeeze(0), acc};
          } else {
            if (r.size(2) != d + 1) throw std::runtime_error("unit marginal: unit_draw needs M as [N, K, d + 1]");
            int64_t K = r.size(1);
            Tensor z = r.narrow(2, 0, d);  // [n, K, d]
            Tensor x = ud.unsqueeze(0) + at::linalg_solve_triangular(L.mT(), z.mT(), true).permute({2, 0, 1});
            Tensor lw = lj_at(x) + 0.5 * (4 + d) * (z.pow(2).sum(2) / 4).log1p();
            lw = lw.to(at::kCPU, at::kDouble).contiguous();
            Tensor lu = r.select(2, d).to(at::kCPU, at::kDouble).contiguous();
            Tensor at_k = at::zeros({nu}, at::kLong), ac = at::zeros({nu}, at::kDouble);
            for (int64_t i = 0; i < nu; ++i) {
              const double *w = lw.data_ptr<double>() + i * K, *l = lu.data_ptr<double>() + i * K;
              int64_t cur = 0, n_ac = 0;
              for (int64_t k = 1; k < K; ++k)
                if (std::isfinite(w[k]) && (!std::isfinite(w[cur]) || l[k] < w[k] - w[cur])) {
                  cur = k;
                  ++n_ac;
                }
              at_k.data_ptr<int64_t>()[i] = cur;
              ac.data_ptr<double>()[i] = K > 1 ? double(n_ac) / double(K - 1) : 1.0;
            }
            Tensor idx = at_k.to(ud.device()).view({nu, 1, 1}).expand({nu, 1, d});
            res[i] = {x.permute({1, 0, 2}).gather(1, idx).squeeze(1), ac.to(ud.options())};
          }
        } else if (!sir && (plugin || c.z.size(2) == 0)) {
          Tensor eye = at::eye(ud.size(1), ud.options()).expand_as(L);
          Tensor A = at::linalg_solve_triangular(L, eye, false).mT();  // L^-T
          res[i] = {ud, A.pow(2).sum(2).clamp_min(0).sqrt()};
        } else {
          Tensor x = ud.unsqueeze(0) + at::linalg_solve_triangular(L.mT(), c.z, true).permute({2, 0, 1});  // [Q, n, d]
          Tensor w = at::softmax(lj_at(x) + c.logw, 1);  // [n, Q]
          if (sir) {
            Tensor u_c = U.narrow(0, c.start, c.n).unsqueeze(1);
            Tensor k = (w.cumsum(1) < u_c).to(at::kLong).sum(1).clamp_max(x.size(0) - 1);  // [n]
            Tensor idx = k.view({k.size(0), 1, 1}).expand({k.size(0), 1, x.size(2)});
            res[i] = {x.permute({1, 0, 2}).gather(1, idx).squeeze(1)};
          } else {
            Tensor wt = w.t().unsqueeze(2);  // [Q, n, 1]
            Tensor mean = (wt * x).sum(0);
            res[i] = {mean, (wt * (x - mean.unsqueeze(0)).pow(2)).sum(0).sqrt()};  // centred: no cancellation
          }
        }
        for (Tensor& t : res[i]) t = t.detach();
      } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lk(mu);
        if (err.empty()) err = e.what();
        next = n;
      } catch (...) {
        std::lock_guard<std::mutex> lk(mu);
        if (err.empty()) err = "unit marginal: unknown C++ exception";
        next = n;
      }
    }
  };
  run_threads(std::min(std::max(threads, 1), std::max(n, 1)), work);
  if (!err.empty()) throw std::runtime_error(err);
  // unit order: by the first unit of each chunk
  std::vector<int> ord(n);
  for (int i = 0; i < n; ++i) ord[i] = i;
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return m->chunks[a].start < m->chunks[b].start; });
  Vec out;
  for (size_t j = 0; j < res[ord[0]].size(); ++j) {
    Vec parts;
    for (int i : ord) parts.push_back(res[i][j]);
    out.push_back(at::cat(parts, 0));
  }
  return out;
}

std::vector<void*> core_um_eval(void* h, int mode, void* p_, void* psi_, void* m_, int threads) {
  if (std::getenv("LUMOS_UM_CUTINFO")) {  // measurement only
    static std::atomic<int> once{0};
    if (once.fetch_add(1) == 0) {
      auto* mm = static_cast<Marginal*>(h);
      const Comp& c0 = mm->chunks[0].comps[0];
      void* tp = c0.all ? c0.all : c0.one;
      if (std::getenv("LUMOS_UM_CUTOPS")) for (auto& l : core_tape_ops(tp)) um_log("op: " + l + "\n");
      for (int ip = 0; ip < 2; ++ip)
        for (auto& l : core_tape_frontier(tp, ip, 2))
          um_log("frontier input " + std::to_string(ip) + ": " + l + "\n");
    }
  }
  auto* m = static_cast<Marginal*>(h);
  Tensor p = lumos_shim::tensor(p_).detach(), psi = lumos_shim::tensor(psi_).detach(), M;
  if (m_) M = lumos_shim::tensor(m_).detach();
  int base_mode = mode & 15;
  Vec tot = base_mode == 11 ? um_unit_post(m, p, psi, M.defined() && M.numel() > 0 && M.item<double>() > 0, Tensor(), threads)
    : base_mode == 12 ? um_unit_post(m, p, psi, false, M, threads)
    : base_mode == 14 ? um_unit_post(m, p, psi, false, M, threads, true)
    : (base_mode == 9 || base_mode == 10)
    ? um_solve_psi_laplace(m, mode & 48, p, psi, threads, base_mode == 9)
    : um_eval_vec(m, mode, p, psi, M, threads);
  std::vector<void*> out;
  for (auto& t : tot) out.push_back(lumos_shim::raw(t.detach()));
  return out;
}

// Evaluate C independent Marginal handles in parallel (one C++ thread per chain slice).
// Per-chain failures return an empty vector instead of aborting other chains.
std::vector<std::vector<void*>> core_um_eval_batch(const std::vector<void*>& hs, int mode,
                                                   const std::vector<void*>& ps, const std::vector<void*>& psis,
                                                   const std::vector<void*>& ms, int threads) {
  int C = (int)hs.size();
  std::vector<std::vector<void*>> out(C);
  if (C == 0) return out;
  int n_thr = std::min(std::max(threads, 1), C);
  std::atomic<int> next{0};
  auto work = [&]() {
    for (int c; (c = next++) < C;) {
      try {
        out[c] = core_um_eval(hs[c], mode, ps[c], psis[c], ms[c], 1);
      } catch (...) {
        out[c].clear();
      }
    }
  };
  run_threads(n_thr, work);
  return out;
}

std::vector<std::string> core_um_rows_why(void* h, int ip) {
  auto* m = static_cast<Marginal*>(h);
  std::vector<std::string> out;
  auto push_unique = [&](const std::string& s) {
    if (s.empty()) return;
    if (std::find(out.begin(), out.end(), s) == out.end()) out.push_back(s);
  };
  for (const Chunk& ch : m->chunks) {
    for (const Comp& c : ch.comps) {
      if (ip == 0) {
        if (c.pool) {
          std::lock_guard<std::mutex> lk(c.pool->mu);
          push_unique(c.pool->outer_why);
        }
        push_unique(c.outer_why);
      } else {
        push_unique(c.rows_why);
      }
    }
  }
  return out;
}

// Sparse lower-triangular CSC forward solve: L^T delta = Z (column-major q x S).
// Diagonal entry must be FIRST in each column: row_idx[col_ptr[j]] == j.
void core_cvi_tri_fwd(const int* col_ptr, const int* row_idx, const double* L_val,
                      const double* Z, double* delta, int q, int S) {
  for (int k = q - 1; k >= 0; --k) {
    int p0 = col_ptr[k], p1 = col_ptr[k + 1];
    double inv_d = 1.0 / L_val[p0];
    for (int s = 0; s < S; ++s) {
      double* dcol = delta + (size_t)s * q;
      double acc = Z[k + (size_t)s * q];
      for (int p = p0 + 1; p < p1; ++p) acc -= L_val[p] * dcol[row_idx[p]];
      dcol[k] = acc * inv_d;
    }
  }
}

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

// Distance-2 Curtis-Powell-Reid greedy column coloring on a symmetric sparsity graph (0-based sparse_i, sparse_j).
// Two distinct vertices j and k cannot share a color if they are adjacent OR share a common neighbor (so direct
// recovery H[i, j] = (H * V_c)[i] with c = color[j] has zero collision).
static void cpr_color_graph(int q, const int* sparse_i, const int* sparse_j, int M_nz,
                            std::vector<int>& color, int& n_colors) {
  std::vector<std::vector<int>> adj(q);
  for (int k = 0; k < M_nz; ++k) {
    int a = sparse_i[k], b = sparse_j[k];
    if (a < 0 || a >= q || b < 0 || b >= q || a == b) continue;
    adj[a].push_back(b);
    adj[b].push_back(a);
  }
  for (int i = 0; i < q; ++i) {
    auto& nb = adj[i];
    std::sort(nb.begin(), nb.end());
    nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
  }
  // Order vertices by descending degree (largest-first heuristic gives near-optimal coloring on rings/grids/stars)
  std::vector<int> ord(q);
  for (int i = 0; i < q; ++i) ord[i] = i;
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return adj[a].size() > adj[b].size(); });

  color.assign(q, -1);
  std::vector<int> mark(q + 1, -1);
  n_colors = 0;
  for (int idx = 0; idx < q; ++idx) {
    int u = ord[idx];
    for (int v : adj[u]) {
      if (color[v] >= 0) mark[color[v]] = idx;
      for (int w : adj[v]) {
        if (w != u && color[w] >= 0) mark[color[w]] = idx;
      }
    }
    int c = 0;
    while (c < q && mark[c] == idx) ++c;
    color[u] = c;
    if (c + 1 > n_colors) n_colors = c + 1;
  }
}

// Evaluate sparse psi Hessian of a d >= 1 Marginal handle using distance-2 CPR column-colored HVPs.
// Supports both fixed-node Hessian (fixed = true, matching derive_rows/fixed_hess) and exact moving-node Hessian
// (fixed = false, matching general(2)). When verify = true, checks 3 deterministic probe_vectors HVPs on the same
// forward graph and returns false if any entry outside (sparse_i, sparse_j) is non-zero.
// rows_mode says whether the nodes may be held fixed, with the meaning of the row flag of um_eval_vec:
// 0 never (exact moving-node Hessian), 1 only where it is accurate (flag 16), 2 always (flag 48, the caller asked).
// With 1, a chunk is checked the first time it is evaluated, as mode 2 does: the fixed-node and the exact
// products with the colour seeds are compared (each of their entries is one entry of the Hessian), and the chunk
// keeps the fixed nodes only if they agree to 1e-3 of the scale. Holding the nodes fixed drops the effect of the
// mode on the Hessian, which is not small away from the mode (where CVI evaluates its draws).
static bool um_eval_sparse_hess_cpr(Marginal* m, int rows_mode, const Tensor& p_in, const Tensor& psi_in,
                                    const int* sparse_i, const int* sparse_j, int M_nz,
                                    const std::vector<int>& color, int n_colors, bool verify, bool need_g, int threads,
                                    double& f_out, std::vector<double>& g_out, std::vector<double>& H_nz_out) {
  int64_t q = psi_in.size(0);
  if (q <= 0 || M_nz <= 0 || n_colors <= 0) return false;
  auto opts = psi_in.options();
  // Build color seed matrix V [n_colors, q] on target device
  std::vector<double> v_host((size_t)n_colors * q, 0.0);
  for (int j = 0; j < (int)q; ++j) v_host[(size_t)color[j] * q + j] = 1.0;
  Tensor V_mat = at::from_blob(v_host.data(), {n_colors, q}, at::kDouble).clone().to(opts.device());
  Tensor P_probe;
  int n_probe = verify ? 3 : 0;
  if (verify) P_probe = probe_vectors(q, n_probe, opts);  // [q, 3]

  int off = m->extra ? 1 : 0;
  int n_parts = (int)m->chunks.size() + off;

  // Hoist outer-invariant prefix ops for solve_mode() across chunks
  void* shared_tape = nullptr;
  if (um_hoist_on() && !m->chunks.empty() && m->chunks[0].comps.size() == 1) {
    shared_tape = m->chunks[0].comps[0].one;
    for (const Chunk& ch : m->chunks)
      if (ch.comps.size() != 1 || ch.comps[0].one != shared_tape) { shared_tape = nullptr; break; }
  }
  TapeHoist shared_ng;
  const TapeHoist* shared_ng_ptr = nullptr;
  if (shared_tape) {
    at::NoGradGuard ng;
    shared_ng = tape_eval_pre(shared_tape, 3, {p_in.detach(), psi_in.detach()});
    shared_ng_ptr = &shared_ng;
  }

  std::vector<double> f_part(n_parts, 0.0);
  std::vector<Tensor> g_part(n_parts), hv_part(n_parts), pr_part(n_parts);
  std::atomic<int> next{0};
  std::string err;
  std::mutex mu;

  auto work = [&]() {
    for (int i; (i = next++) < n_parts;) {
      try {
        at::AutoGradMode on(true);
        Tensor p = p_in.detach().clone();
        Tensor psi = psi_in.detach().clone().requires_grad_(true);
        Tensor y_h, g_h, g_ex;
        bool check_fixed = false;
        if (i < off) {
          y_h = tape_replay(m->extra, {p, psi})[0].sum();
          f_part[i] = y_h.item<double>();
          g_h = grad(y_h, {psi}, true, true)[0];
          if (need_g) g_part[i] = g_h.detach();
        } else {
          Chunk& c = m->chunks[i - off];
          ChunkNodes nodes_now(c);
          for (Comp& cmp : c.comps) solve_mode(cmp, p, psi_in.detach(), 1e-6, shared_ng_ptr);
          bool can_fixed = rows_mode != 0 && c.comps.size() == 1 && c.comps[0].n_class == 1 && c.z.size(2) > 0 && c.comps[0].all;
          // rows_state: what mode 2 found for this chunk (-1 not usable, 2 checked and accurate)
          bool use_fixed = can_fixed && (rows_mode == 2 || (c.comps[0].rows_state >= 0 && c.comps[0].cpr_rows_state >= 0));
          check_fixed = use_fixed && rows_mode == 1 && c.comps[0].rows_state != 2 && c.comps[0].cpr_rows_state != 2;
          if (use_fixed) {
            Comp& cmp = c.comps[0];
            // Exact scalar objective (including log|L|) and exact moving-node gradient when requested
            Tensor y_val = marginal(c, p, psi, need_g ? 1 : 0);
            f_part[i] = y_val.item<double>();
            if (need_g) g_part[i] = grad(y_val, {psi}, false, false)[0].detach();
            // Fixed-node Hessian graph (nodes x detached, matching derive_rows / fixed_hess)
            Tensor x = fixed_nodes(cmp, c.z, p, psi_in.detach(), false);
            Tensor S_lj = tape_replay(cmp.all, in3(cmp, p, psi, x))[0] + c.logw;
            y_h = wm_objective(S_lj, c.wm);
            g_h = grad(y_h, {psi}, true, true)[0];
            // the exact graph to compare with, built while the nodes of this chunk are in place
            if (check_fixed) g_ex = grad(marginal(c, p, psi, 2), {psi}, true, true)[0];
          } else {
            y_h = marginal(c, p, psi, 2);
            f_part[i] = y_h.item<double>();
            g_h = grad(y_h, {psi}, true, true)[0];
            if (need_g) g_part[i] = g_h.detach();
          }
        }
        auto seed_products = [&](const Tensor& g) {
          Tensor out = at::zeros({n_colors, q}, opts);
          if (!g.requires_grad()) return out;
          for (int col = 0; col < n_colors; ++col) {
            bool keep = (col + 1 < n_colors) || (n_probe > 0);
            Tensor hv = grad((g * V_mat.select(0, col)).sum(), {psi}, false, keep)[0];
            out.select(0, col).copy_(hv.detach());
          }
          return out;
        };
        Tensor HV = seed_products(g_h);
        if (check_fixed) {
          Chunk& c = m->chunks[i - off];
          Tensor HV_ex = seed_products(g_ex);
          double d = (HV - HV_ex).abs().max().item<double>(), sc = 1 + HV_ex.abs().max().item<double>();
          bool ok = d <= 1e-3 * sc;
          c.comps[0].cpr_rows_state = ok ? 2 : -1;
          if (std::getenv("LUMOS_UM_ROWS_INFO")) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "unit marginal coloured Hessian: nodes held fixed %s (%.3g)\n",
                          ok ? "accurate" : "not accurate, exact Hessian from here on", d / sc);
            um_log(buf);
          }
          if (!ok) {
            HV = HV_ex;
            g_h = g_ex;  // the probes below must come from the graph that gave HV
          }
        }
        hv_part[i] = HV;
        if (n_probe > 0) {
          Tensor PR = at::zeros({q, n_probe}, opts);
          if (g_h.requires_grad()) {
            for (int k = 0; k < n_probe; ++k) {
              Tensor hv = grad((g_h * P_probe.select(1, k)).sum(), {psi}, false, k + 1 < n_probe)[0];
              PR.select(1, k).copy_(hv.detach());
            }
          }
          pr_part[i] = PR;
        }
      } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lk(mu);
        if (err.empty()) err = e.what();
        next = n_parts;
      } catch (...) {
        std::lock_guard<std::mutex> lk(mu);
        if (err.empty()) err = "unit marginal sparse hess: unknown C++ exception";
        next = n_parts;
      }
    }
  };
  int n_thr = std::min(std::max(threads, 1), std::max(n_parts, 1));
  run_threads(n_thr, work);
  if (!err.empty()) throw std::runtime_error(err);

  at::NoGradGuard ng;
  f_out = 0.0;
  Tensor g_tot = need_g ? g_part[0] : Tensor();
  Tensor hv_tot = hv_part[0];
  Tensor pr_tot = n_probe > 0 ? pr_part[0] : Tensor();
  for (int i = 0; i < n_parts; ++i) f_out += f_part[i];
  for (int i = 1; i < n_parts; ++i) {
    if (need_g) g_tot = g_tot + g_part[i];
    hv_tot = hv_tot + hv_part[i];
    if (n_probe > 0) pr_tot = pr_tot + pr_part[i];
  }
  if (need_g) {
    Tensor g_cpu = g_tot.to(at::kCPU).contiguous();
    g_out.assign(g_cpu.data_ptr<double>(), g_cpu.data_ptr<double>() + q);
  }
  Tensor hv_cpu = hv_tot.to(at::kCPU).contiguous();

  const double* hvp = hv_cpu.data_ptr<double>();
  H_nz_out.assign(M_nz, 0.0);
  for (int k = 0; k < M_nz; ++k) {
    int a = sparse_i[k], b = sparse_j[k];
    double v_ab = hvp[(size_t)color[b] * q + a];
    double v_ba = hvp[(size_t)color[a] * q + b];
    H_nz_out[k] = 0.5 * (v_ab + v_ba);
  }

  if (verify) {
    Tensor P_cpu = P_probe.to(at::kCPU).contiguous();
    Tensor PR_cpu = pr_tot.to(at::kCPU).contiguous();
    const double* pp = P_cpu.data_ptr<double>();
    const double* prp = PR_cpu.data_ptr<double>();
    std::vector<double> sp_prod((size_t)q * n_probe, 0.0);
    for (int k = 0; k < M_nz; ++k) {
      int a = sparse_i[k], b = sparse_j[k];
      double val = H_nz_out[k];
      for (int c = 0; c < n_probe; ++c) {
        sp_prod[(size_t)a * n_probe + c] += val * pp[(size_t)b * n_probe + c];
        if (a != b) sp_prod[(size_t)b * n_probe + c] += val * pp[(size_t)a * n_probe + c];
      }
    }
    double max_diff = 0.0, max_ref = 0.0;
    for (size_t idx = 0; idx < (size_t)q * n_probe; ++idx) {
      max_diff = std::max(max_diff, std::abs(sp_prod[idx] - prp[idx]));
      max_ref = std::max(max_ref, std::abs(prp[idx]));
    }
    if (!std::isfinite(max_diff) || max_diff > 1e-6 * (1.0 + max_ref)) {
      return false;
    }
  }
  return true;
}

UmSparseHessOut core_um_sparse_hess(void* h, void* p_, void* psi_, const int* sparse_i, const int* sparse_j,
                                    int M_nz, int fixed, int verify, int threads) {
  auto* m = static_cast<Marginal*>(h);
  Tensor p = lumos_shim::tensor(p_).detach();
  Tensor psi = lumos_shim::tensor(psi_).detach();
  int q = (int)psi.numel();
  UmSparseHessOut out;
  if (q <= 0 || M_nz <= 0) return out;
  std::vector<int> color;
  int n_colors = 0;
  cpr_color_graph(q, sparse_i, sparse_j, M_nz, color, n_colors);
  out.n_colors = n_colors;
  bool ok = um_eval_sparse_hess_cpr(m, fixed != 0 ? 2 : 0, p, psi, sparse_i, sparse_j, M_nz, color, n_colors,
                                    verify != 0, /*need_g=*/true, threads, out.f, out.g_psi, out.H_nz);
  if (ok) {
    out.verified = 1;
    out.used_cpr = 1;
    return out;
  }
  // Safe fallback to full dense Hessian when sparsity pattern missed an interaction
  Tensor none;
  Vec r = um_eval_vec(m, 2 | (fixed ? 16 : 0), p, psi, none, threads);
  out.f = r[0].item<double>();
  Tensor g_c = r[1].to(at::kCPU).contiguous();
  Tensor H_c = r[2].to(at::kCPU).contiguous();
  out.g_psi.assign(g_c.data_ptr<double>(), g_c.data_ptr<double>() + q);
  out.H_nz.assign(M_nz, 0.0);
  const double* hp = H_c.data_ptr<double>();
  for (int k = 0; k < M_nz; ++k) {
    int a = sparse_i[k], b = sparse_j[k];
    out.H_nz[k] = 0.5 * (hp[(size_t)a * q + b] + hp[(size_t)b * q + a]);
  }
  out.verified = 0;
  out.used_cpr = 0;
  return out;
}

CviBatchOut core_cvi_batch(const std::vector<void*>& hs, const double* p_data, int P,
                           const double* mu_perm, const int* col_ptr, const int* row_idx, const double* L_val,
                           const int* perm, const int* inv_perm, const double* Z, int q, int S,
                           int want_H, int rflag, const int* sparse_i, const int* sparse_j, int M_nz, int threads) {
  CviBatchOut out;
  if (S <= 0 || (int)hs.size() != S || q <= 0) return out;
  auto* m0 = static_cast<Marginal*>(hs[0]);
  auto dev = m0->chunks.empty() ? at::kCPU : m0->chunks[0].z.device();
  Tensor p_base = at::from_blob(const_cast<double*>(p_data), {P}, at::kDouble).clone().to(dev);

  // Solve L^T delta = Z in C++ (O(nnz * S)) and unpermute into psi_draw[s]
  std::vector<double> delta((size_t)q * S, 0.0);
  core_cvi_tri_fwd(col_ptr, row_idx, L_val, Z, delta.data(), q, S);
  std::vector<std::vector<double>> psi_draws(S, std::vector<double>(q));
  for (int s = 0; s < S; ++s) {
    const double* dcol = delta.data() + (size_t)s * q;
    double* dst = psi_draws[s].data();
    for (int orig = 0; orig < q; ++orig) {
      int pk = inv_perm[orig];
      dst[orig] = mu_perm[pk] + dcol[pk];
    }
  }

  std::vector<double> f_slot(S, 0.0);
  std::vector<int> ok_slot(S, 0);
  std::vector<std::vector<double>> gp_slot, gpsi_slot, H_slot;
  if (want_H == 0) {
    gp_slot.assign(S, std::vector<double>(P, 0.0));
    gpsi_slot.assign(S, std::vector<double>(q, 0.0));
  } else {
    size_t hlen = M_nz > 0 ? (size_t)M_nz : (size_t)q * q;
    H_slot.assign(S, std::vector<double>(hlen, 0.0));
  }

  // Decide whether distance-2 CPR column-colored sparse HVP should be used for want_H != 0.
  // Verify on s = 0 with 3 deterministic probe vectors before fanning out across S workers.
  std::vector<int> cpr_color;
  int cpr_n_colors = 0;
  bool use_cpr = false;
  // the row flag of the engine: 48 hold the nodes fixed, 16 only where that is accurate, 0 never
  int cpr_rows = (rflag & 32) != 0 ? 2 : (rflag & 16) != 0 ? 1 : 0;
  int s_start = 0;
  // LUMOS_CVI_NO_CPR (measurement only): force the dense Hessian path, to time the two against each other.
  if (want_H != 0 && M_nz > 0 && q >= 8 && std::getenv("LUMOS_CVI_NO_CPR") == nullptr) {
    cpr_color_graph(q, sparse_i, sparse_j, M_nz, cpr_color, cpr_n_colors);
    // Few colours, or many fewer colours than elements. Whole fits on Apple M4 with 4 threads, random pairs of elements, dense
    // over coloured time: q 120 to 500 with 28 to 80 colours, all at most q / 4, gave 1.3 to 3.7; q 60 with 28 colours gave
    // 1.0 and with 54 colours 0.7; q 200 with 75 colours gave 0.9.
    if (cpr_n_colors > 0 && cpr_n_colors <= std::max(std::min(q / 2, 24), q / 4)) {
      try {
        auto* m_first = static_cast<Marginal*>(hs[0]);
        Tensor psi0 = at::from_blob(psi_draws[0].data(), {q}, at::kDouble).clone().to(dev);
        std::vector<double> g_tmp;
        bool ok0 = um_eval_sparse_hess_cpr(m_first, cpr_rows, p_base, psi0,
                                           sparse_i, sparse_j, M_nz, cpr_color, cpr_n_colors,
                                           /*verify=*/true, /*need_g=*/false, 1, f_slot[0], g_tmp, H_slot[0]);
        if (ok0) {
          ok_slot[0] = 1;
          use_cpr = true;
          s_start = 1;
        }
      } catch (...) {
        use_cpr = false;
      }
    }
  }

  int n_thr = std::min(std::max(threads, 1), std::max(S - s_start, 1));
  std::atomic<int> next{s_start};
  Tensor M_empty;
  auto work = [&]() {
    for (int s; (s = next++) < S;) {
      try {
        auto* m = static_cast<Marginal*>(hs[s]);
        Tensor psi_t = at::from_blob(psi_draws[s].data(), {q}, at::kDouble).clone().to(dev);
        if (want_H == 0) {
          Vec r = um_eval_vec(m, 13, p_base, psi_t, M_empty, 1);
          f_slot[s] = r[0].item<double>();
          Tensor gp_c = r[1].to(at::kCPU).contiguous();
          Tensor gu_c = r[2].to(at::kCPU).contiguous();
          if (P > 0) std::copy_n(gp_c.data_ptr<double>(), P, gp_slot[s].data());
          std::copy_n(gu_c.data_ptr<double>(), q, gpsi_slot[s].data());
        } else if (use_cpr) {
          std::vector<double> g_tmp;
          bool ok = um_eval_sparse_hess_cpr(m, cpr_rows, p_base, psi_t,
                                            sparse_i, sparse_j, M_nz, cpr_color, cpr_n_colors,
                                            /*verify=*/false, /*need_g=*/false, 1, f_slot[s], g_tmp, H_slot[s]);
          if (!ok) { ok_slot[s] = 0; continue; }
        } else {
          Vec r = um_eval_vec(m, 2 | rflag, p_base, psi_t, M_empty, 1);
          f_slot[s] = r[0].item<double>();
          Tensor H_c = r[2].to(at::kCPU).contiguous();
          const double* hp = H_c.data_ptr<double>();
          if (M_nz > 0) {
            double* dst = H_slot[s].data();
            for (int k = 0; k < M_nz; ++k) dst[k] = hp[(size_t)sparse_i[k] * q + sparse_j[k]];
          } else {
            // Store column-major for R matrix(H_mean, q, q); H is symmetric so row/col match, symmetrize explicitly
            double* dst = H_slot[s].data();
            for (int j = 0; j < q; ++j)
              for (int i = 0; i < q; ++i)
                dst[(size_t)j * q + i] = 0.5 * (hp[(size_t)i * q + j] + hp[(size_t)j * q + i]);
          }
        }
        ok_slot[s] = 1;
      } catch (...) {
        ok_slot[s] = 0;
      }
    }
  };
  if (s_start < S) run_threads(n_thr, work);

  // Deterministic index-order reduction across S draws
  int n_ok = 0;
  for (int s = 0; s < S; ++s) n_ok += ok_slot[s];
  out.n_ok = n_ok;
  if (n_ok != S) return out;

  double inv_S = 1.0 / (double)S;
  double f_sum = 0.0;
  for (int s = 0; s < S; ++s) f_sum += f_slot[s];
  out.f_mean = f_sum * inv_S;

  if (want_H == 0) {
    out.gp_mean.assign(P, 0.0);
    out.gmu_mean.assign(q, 0.0);
    for (int s = 0; s < S; ++s) {
      for (int j = 0; j < P; ++j) out.gp_mean[j] += gp_slot[s][j];
      for (int k = 0; k < q; ++k) out.gmu_mean[k] += gpsi_slot[s][perm[k]];
    }
    for (int j = 0; j < P; ++j) out.gp_mean[j] *= inv_S;
    for (int k = 0; k < q; ++k) out.gmu_mean[k] *= inv_S;
  } else {
    size_t hlen = M_nz > 0 ? (size_t)M_nz : (size_t)q * q;
    out.H_mean.assign(hlen, 0.0);
    for (int s = 0; s < S; ++s) {
      const double* src = H_slot[s].data();
      for (size_t k = 0; k < hlen; ++k) out.H_mean[k] += src[k];
    }
    for (size_t k = 0; k < hlen; ++k) out.H_mean[k] *= inv_S;
  }
  return out;
}

void core_pool_shutdown() {
  std::lock_guard<std::mutex> lk(g_pool_mu);
  if (g_pool && g_pool->pid == getpid()) {
    g_pool->shutdown();
    delete g_pool;
  }
  g_pool = nullptr;
}
