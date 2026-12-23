// lumos special operators (compiled against libtorch): what libtorch lacks.
//
// 1. index_select / gather whose index is a tensor counted from 1, as in R. R torch reads
//    every index tensor in R to check and shift it, so an index that is an input of a tape
//    (data) cannot be recorded. Here the shift is an aten op and the values are never read.
// 2. Regularized incomplete beta I_x(a, b) and gamma P(a, x), Q(a, x) with gradients in
//    every argument. libtorch has no betainc, and its gammainc has no gradient in a.
//    They are registered in the dispatcher as lumos::betainc and lumos::gammainc, so
//    lumos_tape records and replays them like aten operators and autograd sees them.
//    The gradient in x is built from aten ops (differentiable again). The gradients in
//    a and b come from forward-mode duals through the same series / continued fraction
//    and are not differentiable again: a second derivative in a or b stops with an error.

// same layout of RecordFunction as libtorch (release build), as in lumos_tape.cpp
#ifndef NDEBUG
#define NDEBUG
#endif
#include <ATen/Parallel.h>
#include <torch/autograd.h>
#include <torch/csrc/autograd/autograd_not_implemented_fallback.h>
#include <torch/library.h>
#include <torch/torch.h>

#include <cmath>
#include <limits>
#include <tuple>

namespace from_raw {
at::Tensor& Tensor(void* x);
}
namespace make_raw {
void* Tensor(const at::Tensor& x);
}

namespace {

// ---- index from 1 ----
at::Tensor index_1(const at::Tensor& idx) {
  at::Tensor i = idx.scalar_type() == at::kLong ? idx : idx.to(at::kLong);
  return at::sub(i, 1);
}

// ---- duals: value and derivatives in a and b ----
struct D {
  double v, da, db;
};
inline D cst(double v) { return {v, 0.0, 0.0}; }
inline D operator+(D x, D y) { return {x.v + y.v, x.da + y.da, x.db + y.db}; }
inline D operator-(D x, D y) { return {x.v - y.v, x.da - y.da, x.db - y.db}; }
inline D operator*(D x, D y) { return {x.v * y.v, x.da * y.v + x.v * y.da, x.db * y.v + x.v * y.db}; }
inline D operator/(D x, D y) {
  double q = x.v / y.v;
  return {q, (x.da - q * y.da) / y.v, (x.db - q * y.db) / y.v};
}
inline D operator*(double s, D x) { return {s * x.v, s * x.da, s * x.db}; }
inline D dexp(D x) {
  double e = std::exp(x.v);
  return {e, e * x.da, e * x.db};
}

double digamma(double x) {
  if (x <= 0.0 && x == std::floor(x)) return std::numeric_limits<double>::quiet_NaN();
  double r = 0.0;
  if (x < 0.0) {  // reflection
    r = -M_PI / std::tan(M_PI * x);
    x = 1.0 - x;
  }
  while (x < 6.0) {
    r -= 1.0 / x;
    x += 1.0;
  }
  double f = 1.0 / (x * x);
  return r + std::log(x) - 0.5 / x -
         f * (1.0 / 12 - f * (1.0 / 120 - f * (1.0 / 252 - f * (1.0 / 240 - f * (1.0 / 132)))));
}

const double kEps = 1e-16, kTiny = 1e-300;
const int kMaxIt = 100000;

// The series and continued fractions are templates: T = double when only the value is wanted
// (as fast as a plain implementation), T = D for the derivatives in a and b.
template <class T> T C(double v);
template <> inline double C<double>(double v) { return v; }
template <> inline D C<D>(double v) { return cst(v); }
inline double val(double x) { return x; }
inline double val(const D& x) { return x.v; }
inline void floor_tiny(double& x) { if (std::fabs(x) < kTiny) x = kTiny; }
inline void floor_tiny(D& x) { if (std::fabs(x.v) < kTiny) x.v = kTiny; }
inline double texp(double x) { return std::exp(x); }
inline D texp(D x) { return dexp(x); }
// a variable in slot 0 (a) or 1 (b)
template <class T> T var(double v, int slot);
template <> inline double var<double>(double v, int) { return v; }
template <> inline D var<D>(double v, int slot) { return {v, slot == 0 ? 1.0 : 0.0, slot == 1 ? 1.0 : 0.0}; }
// lgamma of a variable that moves with slot a, slot b, or both
template <class T> T lgam(double x, bool sa, bool sb);
template <> inline double lgam<double>(double x, bool, bool) { return std::lgamma(x); }
template <> inline D lgam<D>(double x, bool sa, bool sb) {
  double g = digamma(x);
  return {std::lgamma(x), sa ? g : 0.0, sb ? g : 0.0};
}
inline bool done(double del, double) { return std::fabs(del - 1.0) < kEps; }
inline bool done(const D& del, const D& h) {
  return std::fabs(del.v - 1.0) < kEps && std::fabs(del.da) < kEps * (1.0 + std::fabs(h.da)) &&
         std::fabs(del.db) < kEps * (1.0 + std::fabs(h.db));
}
inline bool small(double del, double sum) { return std::fabs(del) < std::fabs(sum) * kEps; }
inline bool small(const D& del, const D& sum) {
  return std::fabs(del.v) < std::fabs(sum.v) * kEps && std::fabs(del.da) < (1.0 + std::fabs(sum.da)) * kEps;
}

// ---- continued fractions and series ----
// Written for lumos from the formulas of the NIST Digital Library of Mathematical Functions (DLMF):
// 3.10(iii) for the recurrence, 8.17.22 for I_x(a, b), 8.9.2 and 8.11.4 for the incomplete gamma function.

// b0 + n1 / (d1 + n2 / (d2 + ...)) by the modified Lentz recurrence (Lentz 1976; Thompson and Barnett 1986).
// term(k, num, den) fills the k-th partial numerator and denominator, k = 1, 2, ...
// It stops at the first factor that is 1 to rounding, in the value and in the derivatives. A numerator that is
// exactly 0 ends the fraction, so stopping there is exact.
template <class T, class Term>
T lentz(T b0, Term term) {
  T f = b0;
  floor_tiny(f);
  // up is the ratio of successive numerators of the convergents, inv the inverse ratio of the denominators
  T up = f, inv = C<T>(0.0);
  for (int k = 1; k <= kMaxIt; ++k) {
    T num = C<T>(0.0), den = C<T>(1.0);
    term(k, num, den);
    inv = den + num * inv;
    floor_tiny(inv);
    inv = C<T>(1.0) / inv;
    up = den + num / up;
    floor_tiny(up);
    T step = up * inv;
    f = f * step;
    if (done(step, f)) break;
  }
  return f;
}

// DLMF 8.17.22: I_x(a, b) = x^a (1 - x)^b / (a B(a, b)) / (1 + d1 / (1 + d2 / (1 + ...))),
// d(2m + 1) = -(a + m)(a + b + m) x / ((a + 2m)(a + 2m + 1)), d(2m) = m (b - m) x / ((a + 2m - 1)(a + 2m))
template <class T>
T beta_fraction(T a, T b, double x) {
  T X = C<T>(x);
  return lentz<T>(C<T>(1.0), [&](int k, T& num, T& den) {
    int m = k / 2;
    T a2m = a + C<T>(2.0 * m);
    num = (k % 2 == 1) ? C<T>(-1.0) * (a + C<T>(m)) * (a + b + C<T>(m)) * X / (a2m * (a2m + C<T>(1.0)))
                       : C<T>(m) * (b - C<T>(m)) * X / ((a2m - C<T>(1.0)) * a2m);
    den = C<T>(1.0);
  });
}

// I_x(a, b); with T = D also dI/da, dI/db
template <class T>
T betainc1(double a, double b, double x) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  if (!(a > 0.0) || !(b > 0.0) || std::isnan(x)) return C<T>(nan) + var<T>(0.0, 0) * C<T>(nan) + var<T>(0.0, 1) * C<T>(nan);
  if (x <= 0.0) return C<T>(0.0);
  if (x >= 1.0) return C<T>(1.0);
  // the fraction converges fast for x < (a + 1) / (a + b + 2) (DLMF 8.17(v)); past it use I_x(a, b) = 1 - I_(1-x)(b, a)
  bool swap = x > (a + 1.0) / (a + b + 2.0);
  double aa = swap ? b : a, bb = swap ? a : b, xx = swap ? 1.0 - x : x;
  // slots follow the original arguments
  int sa = swap ? 1 : 0, sb = swap ? 0 : 1;
  T A = var<T>(aa, sa), B = var<T>(bb, sb);
  T front = texp(lgam<T>(aa + bb, true, true) - lgam<T>(aa, sa == 0, sa == 1) - lgam<T>(bb, sb == 0, sb == 1) +
                 A * C<T>(std::log(xx)) + B * C<T>(std::log1p(-xx))) / A;
  T r = front / beta_fraction<T>(A, B, xx);
  if (swap) r = C<T>(1.0) - r;
  return r;
}

// DLMF 8.11.4: P(a, x) = e^(-x) x^a / Gamma(a) * sum over k >= 0 of x^k / (a (a + 1) ... (a + k))
template <class T>
T gamma_series(T a, double x) {
  T term = C<T>(1.0) / a, total = term;
  for (int k = 1; k <= kMaxIt; ++k) {
    term = term * C<T>(x) / (a + C<T>(k));
    total = total + term;
    if (small(term, total)) break;
  }
  return total;
}

// DLMF 8.9.2: Q(a, x) = e^(-x) x^a / Gamma(a) / (x + 1 - a - 1 (1 - a) / (x + 3 - a - 2 (2 - a) / (x + 5 - a - ...)))
template <class T>
T gamma_fraction(T a, double x) {
  return lentz<T>(C<T>(x + 1.0) - a, [&](int k, T& num, T& den) {
    num = C<T>(-1.0 * k) * (C<T>(k) - a);
    den = C<T>(x + 2.0 * k + 1.0) - a;
  });
}

// P(a, x) or Q(a, x); with T = D also the derivative in a (slot da)
template <class T>
T gammainc1(double a, double x, bool upper) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  if (!(a > 0.0) || std::isnan(x) || x < 0.0) return C<T>(nan) + var<T>(0.0, 0) * C<T>(nan);
  if (x == 0.0) return C<T>(upper ? 1.0 : 0.0);
  if (std::isinf(x)) return C<T>(upper ? 0.0 : 1.0);
  T A = var<T>(a, 0);
  T front = texp(C<T>(-x) + A * C<T>(std::log(x)) - lgam<T>(a, true, false));
  // the series is the stable one below x = a + 1, the fraction above
  bool by_series = x < a + 1.0;
  T part = by_series ? front * gamma_series<T>(A, x) : front / gamma_fraction<T>(A, x);
  return by_series == upper ? C<T>(1.0) - part : part;
}

// ---- CPU kernels: broadcast, compute in double, return in the common floating type ----
at::ScalarType out_type(std::initializer_list<at::Tensor> ts) {
  at::ScalarType t = at::kFloat;
  bool any = false;
  for (const auto& x : ts) {
    if (at::isFloatingType(x.scalar_type())) {
      t = any ? at::promote_types(t, x.scalar_type()) : x.scalar_type();
      any = true;
    }
  }
  return any ? t : at::kDouble;
}

// mode 0: value, 1: d/da, 2: d/db, 3: d/da and d/db stacked on a new first dimension (one continued fraction)
at::Tensor betainc_kernel(const at::Tensor& a, const at::Tensor& b, const at::Tensor& x, int64_t mode) {
  auto bt = at::broadcast_tensors({a, b, x});
  at::Tensor A = bt[0].to(at::kDouble).contiguous(), B = bt[1].to(at::kDouble).contiguous(),
             X = bt[2].to(at::kDouble).contiguous();
  std::vector<int64_t> sz = A.sizes().vec();
  if (mode == 3) sz.insert(sz.begin(), 2);
  at::Tensor out = at::empty(sz, A.options());
  const double *pa = A.data_ptr<double>(), *pb = B.data_ptr<double>(), *px = X.data_ptr<double>();
  double* po = out.data_ptr<double>();
  const int64_t N = A.numel();
  at::parallel_for(0, N, 2048, [&](int64_t s, int64_t e) {
    for (int64_t i = s; i < e; ++i) {
      if (mode == 0) {
        po[i] = betainc1<double>(pa[i], pb[i], px[i]);
      } else if (mode == 3) {
        D r = betainc1<D>(pa[i], pb[i], px[i]);
        po[i] = r.da;
        po[N + i] = r.db;
      } else {
        D r = betainc1<D>(pa[i], pb[i], px[i]);
        po[i] = mode == 1 ? r.da : r.db;
      }
    }
  });
  return out.to(out_type({a, b, x}));
}
at::Tensor gammainc_kernel(const at::Tensor& a, const at::Tensor& x, bool upper, int64_t mode) {
  auto bt = at::broadcast_tensors({a, x});
  at::Tensor A = bt[0].to(at::kDouble).contiguous(), X = bt[1].to(at::kDouble).contiguous();
  at::Tensor out = at::empty(A.sizes(), A.options());
  const double *pa = A.data_ptr<double>(), *px = X.data_ptr<double>();
  double* po = out.data_ptr<double>();
  at::parallel_for(0, A.numel(), 2048, [&](int64_t s, int64_t e) {
    for (int64_t i = s; i < e; ++i) {
      po[i] = mode == 0 ? gammainc1<double>(pa[i], px[i], upper) : gammainc1<D>(pa[i], px[i], upper).da;
    }
  });
  return out.to(out_type({a, x}));
}

at::Tensor betainc_cpu(const at::Tensor& a, const at::Tensor& b, const at::Tensor& x) {
  return betainc_kernel(a, b, x, 0);
}
at::Tensor betainc_dab_cpu(const at::Tensor& a, const at::Tensor& b, const at::Tensor& x, int64_t which) {
  return betainc_kernel(a, b, x, which);
}
// the value is lumos's own series / continued fraction: libtorch's special_gammainc is about 1e-9 relative off
// pgamma() in places, this one about 1e-14 (about 2 times slower)
at::Tensor gammainc_cpu(const at::Tensor& a, const at::Tensor& x, bool upper) { return gammainc_kernel(a, x, upper, 0); }
at::Tensor gammainc_da_cpu(const at::Tensor& a, const at::Tensor& x, bool upper) {
  return gammainc_kernel(a, x, upper, 1);
}

at::Tensor call_betainc_dab(const at::Tensor& a, const at::Tensor& b, const at::Tensor& x, int64_t which) {
  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("lumos::betainc_dab", "")
                       .typed<at::Tensor(const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t)>();
  return op.call(a, b, x, which);
}
at::Tensor call_gammainc_da(const at::Tensor& a, const at::Tensor& x, bool upper) {
  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("lumos::gammainc_da", "")
                       .typed<at::Tensor(const at::Tensor&, const at::Tensor&, bool)>();
  return op.call(a, x, upper);
}

// ---- autograd ----
using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

class BetaincFn : public torch::autograd::Function<BetaincFn> {
 public:
  static at::Tensor forward(AutogradContext* ctx, const at::Tensor& a, const at::Tensor& b, const at::Tensor& x) {
    at::AutoDispatchBelowADInplaceOrView guard;
    ctx->save_for_backward({a, b, x});
    return betainc_cpu(a, b, x);
  }
  static variable_list backward(AutogradContext* ctx, variable_list go) {
    auto s = ctx->get_saved_variables();
    const at::Tensor &a = s[0], &b = s[1], &x = s[2];
    at::Tensor g = go[0], ga, gb, gx;
    if (ctx->needs_input_grad(2)) {
      // dI/dx = x^(a-1) (1-x)^(b-1) / B(a, b): aten ops, so differentiable again
      // outside [0, 1] the value is constant (0 or 1), and at an edge where the density is infinite (a < 1 at 0,
      // b < 1 at 1) the gradient is set to 0: no Inf to turn into NaN through a chain rule with a zero factor.
      // The density is computed at a safe x there, so nothing non-finite enters the graph
      at::Tensor lbeta = at::lgamma(a) + at::lgamma(b) - at::lgamma(a + b);
      at::Tensor in = (x >= 0) & (x <= 1);
      at::Tensor xs = at::where(in, x, at::full({}, 0.5, x.options()));
      at::Tensor dens = at::exp(at::xlogy(a - 1, xs) + at::special_xlog1py(b - 1, -xs) - lbeta);
      dens = at::where(in & at::isfinite(dens), dens, at::zeros({}, dens.options()));
      gx = at::sum_to(g * dens, x.sizes());
    }
    if (ctx->needs_input_grad(0) && ctx->needs_input_grad(1)) {
      at::Tensor dab = call_betainc_dab(a, b, x, 3);  // both from one pass
      ga = at::sum_to(g * dab.select(0, 0), a.sizes());
      gb = at::sum_to(g * dab.select(0, 1), b.sizes());
    } else if (ctx->needs_input_grad(0)) {
      ga = at::sum_to(g * call_betainc_dab(a, b, x, 1), a.sizes());
    } else if (ctx->needs_input_grad(1)) {
      gb = at::sum_to(g * call_betainc_dab(a, b, x, 2), b.sizes());
    }
    return {ga, gb, gx};
  }
};

class GammaincFn : public torch::autograd::Function<GammaincFn> {
 public:
  static at::Tensor forward(AutogradContext* ctx, const at::Tensor& a, const at::Tensor& x, bool upper) {
    at::AutoDispatchBelowADInplaceOrView guard;
    ctx->save_for_backward({a, x});
    ctx->saved_data["upper"] = upper;
    return gammainc_cpu(a, x, upper);
  }
  static variable_list backward(AutogradContext* ctx, variable_list go) {
    auto s = ctx->get_saved_variables();
    const at::Tensor &a = s[0], &x = s[1];
    bool upper = ctx->saved_data["upper"].toBool();
    at::Tensor g = go[0], ga, gx;
    if (ctx->needs_input_grad(1)) {
      // dP/dx; 0 where it is infinite (a < 1 at x = 0), at x = Inf, and for x < 0 (as for betainc above)
      at::Tensor in = (x >= 0) & at::isfinite(x);
      at::Tensor xs = at::where(in, x, at::ones({}, x.options()));
      at::Tensor dens = at::exp(at::xlogy(a - 1, xs) - xs - at::lgamma(a));
      dens = at::where(in & at::isfinite(dens), dens, at::zeros({}, dens.options()));
      gx = at::sum_to(g * (upper ? -dens : dens), x.sizes());
    }
    if (ctx->needs_input_grad(0)) ga = at::sum_to(g * call_gammainc_da(a, x, upper), a.sizes());
    return {ga, gx, at::Tensor()};
  }
};

at::Tensor betainc_autograd(const at::Tensor& a, const at::Tensor& b, const at::Tensor& x) {
  return BetaincFn::apply(a, b, x);
}
at::Tensor gammainc_autograd(const at::Tensor& a, const at::Tensor& x, bool upper) {
  return GammaincFn::apply(a, x, upper);
}

}  // namespace

TORCH_LIBRARY(lumos, m) {
  m.def("betainc(Tensor a, Tensor b, Tensor x) -> Tensor");
  m.def("betainc_dab(Tensor a, Tensor b, Tensor x, int which) -> Tensor");
  m.def("gammainc(Tensor a, Tensor x, bool upper) -> Tensor");
  m.def("gammainc_da(Tensor a, Tensor x, bool upper) -> Tensor");
}
TORCH_LIBRARY_IMPL(lumos, CPU, m) {
  m.impl("betainc", betainc_cpu);
  m.impl("betainc_dab", betainc_dab_cpu);
  m.impl("gammainc", gammainc_cpu);
  m.impl("gammainc_da", gammainc_da_cpu);
}
TORCH_LIBRARY_IMPL(lumos, Autograd, m) {
  m.impl("betainc", betainc_autograd);
  m.impl("gammainc", gammainc_autograd);
  // gradients of the derivatives in a, b are not implemented: stop instead of returning zeros
  m.impl("betainc_dab", torch::autograd::autogradNotImplementedFallback());
  m.impl("gammainc_da", torch::autograd::autogradNotImplementedFallback());
}

// ---- entry points for lumos_func.cpp ----
void* core_index_select(void* x, int64_t dim, void* idx) {
  return make_raw::Tensor(at::index_select(from_raw::Tensor(x), dim, index_1(from_raw::Tensor(idx))));
}
void* core_gather(void* x, int64_t dim, void* idx) {
  return make_raw::Tensor(at::gather(from_raw::Tensor(x), dim, index_1(from_raw::Tensor(idx))));
}
void* core_betainc(void* a, void* b, void* x) {
  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("lumos::betainc", "")
                       .typed<at::Tensor(const at::Tensor&, const at::Tensor&, const at::Tensor&)>();
  return make_raw::Tensor(op.call(from_raw::Tensor(a), from_raw::Tensor(b), from_raw::Tensor(x)));
}
void* core_gammainc(void* a, void* x, bool upper) {
  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("lumos::gammainc", "")
                       .typed<at::Tensor(const at::Tensor&, const at::Tensor&, bool)>();
  return make_raw::Tensor(op.call(from_raw::Tensor(a), from_raw::Tensor(x), upper));
}
