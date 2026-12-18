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
#ifndef NDEBUG
#define NDEBUG
#endif
#include <ATen/Parallel.h>
#include <torch/torch.h>

#include <atomic>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace from_raw {
at::Tensor& Tensor(void* x);
}
namespace make_raw {
void* Tensor(const at::Tensor& x);
}
std::vector<at::Tensor> tape_replay(void* h, const std::vector<at::Tensor>& inputs);

namespace {
using at::Tensor;
using Vec = std::vector<Tensor>;

struct Comp {
  void *one, *all;   // tapes of (p, psi, u[q, n, d]) -> log joint [n, q], at 1 and at Q nodes (all may be null)
  Tensor u;          // last mode [n, d]
  Tensor p_at, psi_at;  // where u was solved
};
struct Chunk {
  std::vector<Comp> comps;
  Tensor z, logw;  // [n, d, Q], [n or 1, Q]
};
struct Marginal {
  void* extra;  // tape of (p, psi) -> scalar added to f, or null
  std::vector<Chunk> chunks;
};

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
GH grad_hess(const Comp& c, const Tensor& p, const Tensor& psi, const Tensor& u, bool graph) {
  GH r;
  r.lp = tape_replay(c.one, {p, psi, u.unsqueeze(0)})[0].squeeze(1);
  r.g = grad(r.lp.sum(), {u}, true, true)[0];
  Vec cols;
  for (int64_t j = 0; j < u.size(1); ++j) cols.push_back(grad(r.g.select(1, j).sum(), {u}, graph, true)[0]);
  r.H = at::stack(cols, 2);
  return r;
}

Tensor log_joint(const Comp& c, const Tensor& p, const Tensor& psi, const Tensor& u) {
  at::NoGradGuard ng;
  return tape_replay(c.one, {p, psi, u.unsqueeze(0)})[0].squeeze(1);
}

void solve_mode(Comp& c, const Tensor& p, const Tensor& psi) {
  if (c.p_at.defined() && at::equal(c.p_at, p) && at::equal(c.psi_at, psi)) return;
  Tensor u = c.u;
  {  // per unit: start from zero where the last mode is not finite or lower than zero (the rule of the R path), so
     // that a unit with two modes does not stay at the one an earlier evaluation happened to reach
    Tensor zero = at::zeros_like(u), lw = log_joint(c, p, psi, u);
    u = at::where(lw.isfinite().logical_not().logical_or(log_joint(c, p, psi, zero) > lw).unsqueeze(1), zero, u);
  }
  int kicks = 0;
  for (int it = 0; it < 50; ++it) {
    Tensor ur = u.detach().clone().requires_grad_(true);
    GH s = grad_hess(c, p, psi, ur, false);
    at::NoGradGuard ng;
    Tensor A = -s.H.detach(), lp = s.lp.detach(), g = s.g.detach();
    auto ch = at::linalg_cholesky_ex(A);
    Tensor L = std::get<0>(ch);
    if (std::get<1>(ch).ne(0).any().item<bool>()) {  // not concave there: use |eigenvalues|
      auto e = at::linalg_eigh(0.5 * (A + A.mT()));
      const Tensor& V = std::get<1>(e);
      L = at::linalg_cholesky((V * std::get<0>(e).abs().clamp_min(1e-2).unsqueeze(-2)).matmul(V.mT()));
    }
    Tensor step = at::cholesky_solve(g.unsqueeze(2), L).squeeze(2);
    double big = step.abs().max().item<double>();
    if (big < 1e-3) {  // quadratic convergence: one step of 1e-6 leaves 1e-12
      u = ur.detach() + step;
      if (big < 1e-6) {
        Tensor bad = std::get<1>(ch).ne(0);
        if (bad.any().item<bool>() && kicks < 3) {
          // stationary but not a maximum (u = 0 under a model that is symmetric in u): leave along the direction of
          // largest positive curvature, sign fixed so that the result does not depend on the eigen solver
          Tensor v = std::get<1>(at::linalg_eigh(0.5 * (A + A.mT()))).select(2, 0);
          v = v * v.gather(1, v.abs().argmax(1, true)).sign();
          Tensor base = log_joint(c, p, psi, u), moved = at::zeros_like(bad);
          for (double h = 0.5; h > 1e-4; h *= 0.5) {
            Tensor tr = u + h * v;
            Tensor ok = bad.logical_and(moved.logical_not()).logical_and(log_joint(c, p, psi, tr) > base);
            u = at::where(ok.unsqueeze(1), tr, u);
            moved = moved.logical_or(ok);
          }
          ++kicks;
          if (moved.any().item<bool>()) continue;
        }
        c.u = u;
        c.p_at = p.detach().clone();
        c.psi_at = psi.detach().clone();
        return;
      }
      continue;
    }
    step = step * (3.0 * std::pow(2.0, std::max(0, it - 4)) / step.norm(2, {1}, true).clamp_min(1e-12)).clamp_max(1.0);
    Tensor best = ur.detach(), at_ = at::ones({u.size(0), 1}, u.options()), done = at::zeros({u.size(0), 1}, u.options().dtype(at::kBool));
    for (int ls = 0; ls < 12; ++ls) {
      Tensor tr = ur.detach() + at_ * step;
      Tensor ok = (log_joint(c, p, psi, tr) >= lp - 1e-8).unsqueeze(1).logical_and(done.logical_not());  // NaN: false
      best = at::where(ok, tr, best);
      done = done.logical_or(ok);
      if (done.all().item<bool>()) break;
      at_ = at_ * 0.5;
    }
    u = best;
  }
  throw std::runtime_error("unit marginal: no mode found in 50 Newton steps");
}

// log of the integral, per unit
Tensor log_integral(const Comp& c, const Tensor& z, const Tensor& logw, const Tensor& p, const Tensor& psi, int k) {
  // no nodes: the maximum over u, not the integral (for a lower bound, u holds the variational parameters). The function
  // is flat there (envelope theorem), so one step less is enough: none for gradients, one for Hessians
  bool max_only = z.size(2) == 0;
  if (max_only && k > 0) --k;
  Tensor u = c.u.detach().clone().requires_grad_(true);
  for (int i = 0; i < k; ++i) {
    GH s = grad_hess(c, p, psi, u, true);
    u = u - at::linalg_solve(s.H, s.g.unsqueeze(2)).squeeze(2);
  }
  if (max_only) return tape_replay(c.one, {p, psi, u.unsqueeze(0)})[0].squeeze(1);
  auto ch = at::linalg_cholesky_ex(-grad_hess(c, p, psi, u, k > 0).H);
  Tensor L = std::get<0>(ch);
  int64_t n_bad = std::get<1>(ch).ne(0).sum().item<int64_t>();
  if (n_bad > 0)
    throw std::runtime_error("unit marginal: for " + std::to_string(n_bad) + " of " + std::to_string(u.size(0)) +
                             " units the point found is not a maximum of the log joint density (flat or with several modes)");
  if (k == 0) {
    u = u.detach();
    L = L.detach();
  }
  Tensor x = u.unsqueeze(0) + at::linalg_solve_triangular(L.mT(), z, true).permute({2, 0, 1});
  Tensor lj;
  if (c.all) {
    lj = tape_replay(c.all, {p, psi, x})[0];
  } else {  // node by node
    Vec cols;
    for (int64_t q = 0; q < x.size(0); ++q) cols.push_back(tape_replay(c.one, {p, psi, x.narrow(0, q, 1)})[0]);
    lj = at::cat(cols, 1);
  }
  return at::logsumexp(lj + logw, {1}) - L.diagonal(0, 1, 2).log().sum(1);
}

Tensor marginal(const Chunk& c, const Tensor& p, const Tensor& psi, int k) {
  Vec m;
  for (const Comp& q : c.comps) m.push_back(log_integral(q, c.z, c.logw, p, psi, k));
  return -(m.size() == 1 ? m[0] : at::logsumexp(at::stack(m, 1), {1})).sum();
}

// mode 0: f. 1: f, df/dpsi. 2: f, df/dpsi, d2f/dpsi2. 3: d/d(p, psi) of f + 1/2 sum(M * d2f/dpsi2), M fixed.
// 4: d/dp of M'(df/dpsi). 5: df/dp. 6: d2f/dp2.
template <class F>
Vec derive(F f, int mode, const Tensor& p0, const Tensor& psi0, const Tensor& M) {
  if (mode == 0) {
    at::NoGradGuard ng;
    return {f(p0, psi0, 0)};
  }
  at::AutoGradMode on(true);
  bool wp = mode >= 3, wu = mode < 5;
  Tensor p = p0.detach().clone().requires_grad_(wp), psi = psi0.detach().clone().requires_grad_(wu);
  Tensor y = f(p, psi, mode == 1 || mode == 5 ? 1 : 2);
  if (mode == 5) return {grad(y, {p}, false, false)[0]};
  if (mode == 6) {
    Tensor g = grad(y, {p}, true, true)[0], H = at::zeros({p.size(0), p.size(0)}, p.options());
    if (g.requires_grad())
      for (int64_t j = 0; j < p.size(0); ++j) H.select(0, j).copy_(grad(g.select(0, j), {p}, false, true)[0]);
    return {H};
  }
  if (mode == 1) return {y.detach(), grad(y, {psi}, false, false)[0]};
  Tensor g = grad(y, {psi}, true, true)[0];
  if (mode == 4) return {grad((M * g).sum(), {p}, false, false)[0]};
  int64_t K = psi.size(0);
  if (mode == 2) {
    Tensor H = at::zeros({K, K}, psi.options());
    if (g.requires_grad())
      for (int64_t j = 0; j < K; ++j) H.select(0, j).copy_(grad(g.select(0, j), {psi}, false, true)[0]);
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
  for (size_t i = 0; i < one.size(); ++i) {
    Chunk c;
    c.z = from_raw::Tensor(nodes[i]).contiguous();
    c.logw = from_raw::Tensor(logw[i]);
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
void core_um_free(void* h) { delete static_cast<Marginal*>(h); }

std::vector<void*> core_um_eval(void* h, int mode, void* p_, void* psi_, void* m_, int threads) {
  auto* m = static_cast<Marginal*>(h);
  Tensor p = from_raw::Tensor(p_).detach(), psi = from_raw::Tensor(psi_).detach(), M;
  if (m_) M = from_raw::Tensor(m_).detach();
  int off = m->extra ? 1 : 0, n = (int)m->chunks.size() + off;
  std::vector<Vec> res(n);
  std::atomic<int> next{0};
  std::string err;
  std::mutex mu;
  auto work = [&]() {
    for (int i; (i = next++) < n;) {
      try {
        if (i < off) {
          res[i] = derive([&](const Tensor& a, const Tensor& b, int) { return tape_replay(m->extra, {a, b})[0].sum(); }, mode, p, psi, M);
        } else {
          Chunk& c = m->chunks[i - off];
          {
            at::AutoGradMode on(true);
            for (Comp& q : c.comps) solve_mode(q, p, psi);
          }
          res[i] = derive([&](const Tensor& a, const Tensor& b, int k) {
            at::AutoGradMode on(true);
            return marginal(c, a, b, k);
          }, mode, p, psi, M);
          for (Tensor& t : res[i]) t = t.detach();
        }
      } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lk(mu);
        if (err.empty()) err = e.what();
        next = n;
      }
    }
  };
  threads = std::min(std::max(threads, 1), n);
  if (threads == 1) {
    work();
  } else {
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back([&]() {
      at::set_num_threads(1);
      work();
    });
    for (auto& t : pool) t.join();
    at::set_num_threads(at::get_num_threads());  // MKL keeps one global setting: the workers changed it
  }
  if (!err.empty()) throw std::runtime_error(err);
  at::NoGradGuard ng;
  Vec tot = res[0];
  for (int i = 1; i < n; ++i)
    for (size_t j = 0; j < tot.size(); ++j) tot[j] = tot[j] + res[i][j];
  std::vector<void*> out;
  for (auto& t : tot) out.push_back(make_raw::Tensor(t.detach()));
  return out;
}
