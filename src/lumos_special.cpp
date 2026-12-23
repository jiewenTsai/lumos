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
//    a and b come from forward-mode duals through the same continued fraction
//    and are not differentiable again: a second derivative in a or b stops with an error.
//    CPU tensors only: any other device stops with an error that says so (need_cpu()).
//    The measured accuracy is in the note at the end of this file.

// same layout of RecordFunction as libtorch (release build), as in lumos_tape.cpp
#ifndef NDEBUG
#define NDEBUG
#endif
#include <ATen/Parallel.h>
#include <torch/autograd.h>
#include <torch/csrc/autograd/autograd_not_implemented_fallback.h>
#include <torch/library.h>
#include <torch/torch.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <limits>
#include <mutex>
#include <string>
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

// Stop when the last factor of a continued fraction, or the last term of a series, is within 4 units of rounding of
// having no effect (4 * 2^-52 = 8.9e-16). The old 1e-16 is below the spacing of doubles at 1, so "converged" meant
// "exactly 1", which a fraction that settles one unit off never reaches.
// kMaxIt: the most steps measured are 875000 (Q(a, a + 1) at a = 1e15); they grow about as a^(1/3) at the mode and
// stay below 400 one standard deviation away from it.
const double kEps = 4.0 * std::numeric_limits<double>::epsilon(), kTiny = 1e-300;
// not const: the tests lower it to reach the path of a fraction that does not converge (core_special_max_steps)
int kMaxIt = 2000000;
const double kHalfLog2Pi = 0.91893853320467274178;

// A continued fraction or series that has not converged after kMaxIt steps gives NaN, never the unconverged value.
// The first such element is kept so that the R side can warn (core_special_take_warning()).
thread_local bool tl_noconv = false;
std::atomic<long> g_noconv{0};
std::mutex g_noconv_mu;
std::string g_noconv_first;
void note_noconv(const char* fn, double a, double b, double x) {
  if (g_noconv.fetch_add(1) == 0) {
    char buf[200];
    if (std::isnan(b)) std::snprintf(buf, sizeof(buf), "%s(a = %.6g, x = %.17g)", fn, a, x);
    else std::snprintf(buf, sizeof(buf), "%s(a = %.6g, b = %.6g, x = %.17g)", fn, a, b, x);
    std::lock_guard<std::mutex> lk(g_noconv_mu);
    g_noconv_first = buf;
  }
}

// The series and continued fractions are templates: T = double when only the value is wanted
// (as fast as a plain implementation), T = D for the derivatives in a and b.
template <class T> T C(double v);
template <> inline double C<double>(double v) { return v; }
template <> inline D C<D>(double v) { return cst(v); }
// a value with given derivatives in a and b
template <class T> T make(double v, double da, double db);
template <> inline double make<double>(double v, double, double) { return v; }
template <> inline D make<D>(double v, double da, double db) { return {v, da, db}; }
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
inline bool done(double del, double) { return std::fabs(del - 1.0) < kEps; }
inline bool done(const D& del, const D& h) {
  return std::fabs(del.v - 1.0) < kEps && std::fabs(del.da) < kEps * (1.0 + std::fabs(h.da)) &&
         std::fabs(del.db) < kEps * (1.0 + std::fabs(h.db));
}

// ---- the factor in front, without the cancellation of lgamma ----
// exp(a log x - x - lgamma(a)) and exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a log x + b log(1 - x)) subtract
// numbers of size a log a: at a = 1e5 the result has lost 6 digits, at 1e10 all but 5. Below, Stirling's formula
// (DLMF 5.11.1) takes the large parts out by hand, and what is left is a sum of terms of one sign.

// log(1 + t) - t. With r = t / (2 + t): log(1 + t) = 2 atanh(r) = 2 (r + r^3 / 3 + r^5 / 5 + ...) (DLMF 4.38.5) and
// 2 r - t = -r t, so log(1 + t) - t = r (2 r^2 (1/3 + r^2 / 5 + r^4 / 7 + ...) - t): nothing cancels for small t.
// In -0.4 <= t <= 0.6, r^2 <= 1/16 and 16 terms leave less than 1e-19; outside, the direct difference loses one digit.
inline double log1pmx(double t) {
  if (t < -0.4 || t > 0.6) return std::log1p(t) - t;
  const double r = t / (2.0 + t), r2 = r * r;
  double sum = 0.0;
  for (int k = 15; k >= 0; --k) sum = sum * r2 + 1.0 / (2.0 * k + 3.0);
  return r * (2.0 * r2 * sum - t);
}
// w (log(1 + t) - t), where lg = log(1 + t) computed another way is used when 1 + t has lost its digits (t near -1)
inline double w_log1pmx(double w, double t, double lg) { return t < -0.4 ? w * (lg - t) : w * log1pmx(t); }

// lgamma(z) = (z - 1/2) log z - z + log(2 pi) / 2 + stirling(z). For z >= 10 the series of DLMF 5.11.1,
// B_2k / (2k (2k - 1) z^(2k - 1)) to k = 8 (the next term is below 2e-18); below 10 from lgamma itself, where all
// the numbers are small.
inline double stirling(double z) {
  if (z >= 10.0) {
    const double w = 1.0 / (z * z);
    return (1.0 / 12 - w * (1.0 / 360 - w * (1.0 / 1260 - w * (1.0 / 1680 - w * (1.0 / 1188 - w * (691.0 / 360360 -
           w * (1.0 / 156 - w * (3617.0 / 122400)))))))) / z;
  }
  return std::lgamma(z) - (z - 0.5) * std::log(z) + z - kHalfLog2Pi;
}
// digamma(z) - log(z): for z >= 10 the series of DLMF 5.11.2, -1 / (2z) - B_2k / (2k z^(2k)) to k = 7
inline double digamma_m_log(double z) {
  if (z >= 10.0) {
    const double w = 1.0 / (z * z);
    return -0.5 / z - w * (1.0 / 12 - w * (1.0 / 120 - w * (1.0 / 252 - w * (1.0 / 240 - w * (1.0 / 132 -
           w * (691.0 / 32760 - w * (1.0 / 12)))))));
  }
  return digamma(z) - std::log(z);
}

// log(z) / 2 - stirling(z) - log(2 pi) / 2, the part of the factor in front that belongs to one parameter; minus
// log(z) when over_z (the factor is divided by that parameter). Below 10 it is z log z - z - lgamma(z), and with
// over_z, lgamma(z) + log(z) = lgamma(1 + z): for a small z the two logarithms that would cancel are never formed,
// and log(2 pi) / 2 is not added and taken away.
inline double par_part(double z, double lz, bool over_z) {
  if (z >= 10.0) return (over_z ? -0.5 : 0.5) * lz - stirling(z) - kHalfLog2Pi;
  return z * lz - z - (over_z ? std::lgamma(1.0 + z) : std::lgamma(z));
}

// log of x^a (1 - x)^b Gamma(a + b) / (Gamma(a) Gamma(b)) / p, where p is b when over_b and a otherwise, with its
// derivatives in a and b when T = D.
// With s = a + b, x0 = a / s, u = x / x0 - 1 and v = (1 - x) / (1 - x0) - 1, Stirling's formula gives
//   a (log(1 + u) - u) + b (log(1 + v) - v) + log(a b / s) / 2 - log(2 pi) / 2 + stirling(s) - stirling(a) - stirling(b)
// (the terms a u and b v, which are put in, cancel exactly: a u + b v = 0). u and v come from d = x s - a, the one
// difference that matters near the mode: it is taken with fma and the rounding error of s, so it is exact to rounding
// whatever the sizes of a and b. 1 - x is never formed. d is also what the continued fraction needs (d_out).
template <class T>
T beta_log_front(double a, double b, double x, bool over_b, double* d_out) {
  const double s = a + b, bv = s - a, es = (a - (s - bv)) + (b - bv);  // a + b = s + es exactly
  const double d = std::fma(x, s, -a) + x * es;
  *d_out = d;
  const double u = d / a, v = -d / b;
  const double ls = std::log(s), la = std::log(a), lb = std::log(b);
  const double lu = u < -0.4 ? std::log(x) - la + ls : 0.0;      // log(x / x0)
  const double lv = v < -0.4 ? std::log1p(-x) - lb + ls : 0.0;   // log((1 - x) / (1 - x0))
  // The parts of a, b and s: par_part(a) + par_part(b) - par_part(s). When one parameter is large, its part and
  // that of s are nearly equal: their difference is -log(1 + small / big) / 2 + stirling(s) - stirling(big), taken
  // as such (a tiny b next to a = 1e4 lost a digit and a half otherwise, where I is 1 minus the result).
  double parts;
  if (a >= 10.0 || b >= 10.0) {
    const bool a_big = a >= b;
    const double big = a_big ? a : b, sm = a_big ? b : a;
    parts = -0.5 * std::log1p(sm / big) + (stirling(s) - stirling(big)) - (a_big != over_b ? (a_big ? la : lb) : 0.0) +
            par_part(sm, a_big ? lb : la, a_big == over_b);
  } else {
    parts = par_part(a, la, !over_b) + par_part(b, lb, over_b) - par_part(s, ls, false);
  }
  const double e = w_log1pmx(a, u, lu) + w_log1pmx(b, v, lv) + parts;
  if (sizeof(T) == sizeof(double)) return make<T>(e, 0.0, 0.0);
  // d/da = digamma(s) - digamma(a) + log x = log(x / x0) + (digamma(s) - log s) - (digamma(a) - log a)
  const double ps = digamma_m_log(s);
  return make<T>(e, (u < -0.4 ? lu : std::log1p(u)) + ps - digamma_m_log(a) - (over_b ? 0.0 : 1.0 / a),
                 (v < -0.4 ? lv : std::log1p(v)) + ps - digamma_m_log(b) - (over_b ? 1.0 / b : 0.0));
}

// log of e^(-x) x^a / Gamma(a), divided by a when over_a, with its derivative in a when T = D: with m = x / a - 1,
//   a (log(1 + m) - m) + log(a) / 2 - log(2 pi) / 2 - stirling(a)
template <class T>
T gamma_log_front(double a, double x, bool over_a) {
  const double m = (x - a) / a, la = std::log(a);
  const double lm = m < -0.4 ? std::log(x) - la : 0.0;  // log(x / a)
  const double e = w_log1pmx(a, m, lm) + par_part(a, la, over_a);
  if (sizeof(T) == sizeof(double)) return make<T>(e, 0.0, 0.0);
  // d/da = log x - digamma(a) = log(x / a) - (digamma(a) - log a)
  return make<T>(e, (m < -0.4 ? lm : std::log1p(m)) - digamma_m_log(a) - (over_a ? 1.0 / a : 0.0), 0.0);
}

// ---- continued fractions and series ----
// Written for lumos from the formulas of the NIST Digital Library of Mathematical Functions (DLMF):
// 3.10(iii) for the recurrence, 8.17.22 for I_x(a, b), 8.9.2 and 8.11.4 for the incomplete gamma function.

// b0 + n1 / (d1 + n2 / (d2 + ...)) by the modified Lentz recurrence (Lentz 1976; Thompson and Barnett 1986).
// term(k, num, den) fills the k-th partial numerator and denominator, k = 1, 2, ...
// It stops at the first factor that is 1 to rounding, in the value and in the derivatives. A numerator that is
// exactly 0 ends the fraction, so stopping there is exact. Without such a factor in kMaxIt steps the result is NaN
// and tl_noconv is set.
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
    if (done(step, f)) return f;
  }
  tl_noconv = true;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  return make<T>(nan, nan, nan);
}

// DLMF 8.17.22: I_z(p, q) = z^p (1 - z)^q / (p B(p, q)) / (1 + d1 / (1 + d2 / (1 + ...))),
// d(2m + 1) = -(p + m)(p + q + m) z / ((p + 2m)(p + 2m + 1)), d(2m) = m (q - m) z / ((p + 2m - 1)(p + 2m)).
//
// The fraction is not summed in that form. When p is large next to q (or z is near 1), d1 is close to -1 and
// 1 + d1 / (...) loses as many digits as p has: at a = 100, b = 1e10 that was 8 digits. Its even part (DLMF 1.12.22:
// the fraction whose convergents are every second convergent of this one) is
//   B0 - d1 d2 / (B1 - d3 d4 / (B2 - ...)),   Bm = 1 + d(2m) + d(2m + 1),
// and the sum Bm can be written out. With delta = z (p + q) - p, a short calculation gives
//   B0 = (1 - delta) / (p + 1),
//   Bm = (p (2m + 1 - delta + (2m - 1)(1 - z)) + (4 m^2 - 1)(1 - z) + z (2 m^2 + q - 1)) / ((p + 2m - 1)(p + 2m + 1)).
// Up to its sign delta is the difference x (a + b) - a that beta_log_front() takes exactly, so nothing cancels,
// and for m < q every term is positive. cz = 1 - z is passed in: on the swapped side it is the x the caller gave.
template <class T>
T beta_fraction(T p, T q, double z, double cz, T delta) {
  const T one = C<T>(1.0);
  return lentz<T>((one - delta) / (p + one), [&](int m, T& num, T& den) {
    const double M = m;
    // each of p + 2m - 2, ..., p + 2m + 1 from p itself: for a small p, (p + 2m) - 2 is not p + 2m - 2 to rounding
    T Pm2 = p + C<T>(2.0 * M - 2.0), Pm1 = p + C<T>(2.0 * M - 1.0), P = p + C<T>(2.0 * M), Pp1 = p + C<T>(2.0 * M + 1.0);
    // -d(2m - 1) d(2m), as a product of ratios (no overflow for huge p)
    num = ((p + C<T>(M - 1.0)) / Pm2) * ((p + q + C<T>(M - 1.0)) / Pm1) * (C<T>(M) * (q - C<T>(M)) / (Pm1 * P)) *
          C<T>(z * z);
    den = ((p / Pm1) * (C<T>(2.0 * M + 1.0 + (2.0 * M - 1.0) * cz) - delta) +
           (C<T>((4.0 * M * M - 1.0) * cz) + C<T>(z) * (C<T>(2.0 * M * M - 1.0) + q)) / Pm1) / Pp1;
  });
}

// I_x(a, b); with T = D also dI/da, dI/db
template <class T>
T betainc1(double a, double b, double x) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  if (!(a > 0.0) || !(b > 0.0) || std::isnan(x) || std::isinf(a) || std::isinf(b)) return make<T>(nan, nan, nan);
  if (x <= 0.0) return C<T>(0.0);
  if (x >= 1.0) return C<T>(1.0);
  // the fraction converges fast for x < (a + 1) / (a + b + 2) (DLMF 8.17(v)); past it use I_x(a, b) = 1 - I_(1-x)(b, a)
  const bool swap = x > (a + 1.0) / (a + b + 2.0);
  // x^a (1 - x)^b / B(a, b) is the same on both sides of the swap: from the original arguments. It is divided by
  // the first parameter of the fraction (b on the swapped side).
  double d = 0.0;
  T front = texp(beta_log_front<T>(a, b, x, swap, &d));
  // d = x (a + b) - a, with derivatives x - 1 in a and x in b
  T D1 = make<T>(d, x - 1.0, x);
  tl_noconv = false;
  T r = swap ? front / beta_fraction<T>(var<T>(b, 1), var<T>(a, 0), 1.0 - x, x, C<T>(0.0) - D1)
             : front / beta_fraction<T>(var<T>(a, 0), var<T>(b, 1), x, 1.0 - x, D1);
  if (tl_noconv) {
    tl_noconv = false;
    note_noconv("t_betainc", a, b, x);
    return make<T>(nan, nan, nan);
  }
  return swap ? C<T>(1.0) - r : r;
}

// P(a, x) = e^(-x) x^a / Gamma(a + 1) / F by a continued fraction, for x < a + 1.
// P(a, x) is the limit of I_(x / q)(a, q) as q grows (DLMF 8.17.20 with 13.2.6), so F is the limit of
// beta_fraction(a, q, x / q, ...): z^2 (p + q + m - 1)(q - m) -> x^2, 1 - z -> 1, delta -> x - a, which leaves
//   F = (a + 1 - x) / (a + 1) + n1 / (d1 + n2 / (d2 + ...)),
//   n(m) = (a + m - 1) m x^2 / ((a + 2m - 2)(a + 2m - 1)^2 (a + 2m)),
//   d(m) = (a (4m + a - x) + 4 m^2 - 1 + x) / ((a + 2m - 1)(a + 2m + 1)).
// (It is the even part of the fraction of DLMF 8.9.1.) Every term is positive for x < a + 1 and a - x is exact near
// the mode. 1 / F is the sum of the series of DLMF 8.11.4, which this replaces: near the mode of a large a the
// series needs about 10 sqrt(a) terms and its rounding errors add up (1e-12 at a = 1e10); the fraction needs few.
template <class T>
T gamma_lower_fraction(T a, double x) {
  const T one = C<T>(1.0);
  const T amx = make<T>(val(a) - x, 1.0, 0.0);  // a - x
  return lentz<T>((amx + one) / (a + one), [&](int m, T& num, T& den) {
    const double M = m;
    T Pm2 = a + C<T>(2.0 * M - 2.0), Pm1 = a + C<T>(2.0 * M - 1.0), P = a + C<T>(2.0 * M), Pp1 = a + C<T>(2.0 * M + 1.0);
    num = ((a + C<T>(M - 1.0)) / Pm2) * (C<T>(M * x) / Pm1) * (C<T>(x) / (Pm1 * P));
    den = ((a / Pm1) * (amx + C<T>(4.0 * M)) + C<T>(4.0 * M * M - 1.0 + x) / Pm1) / Pp1;
  });
}

// Q(a, x) for a < 1 and x < a + 1 (so x < 2), where P is close to 1 and 1 - P would lose its digits
// (a = 1e-3: three of them). From DLMF 8.11.4, with c(k) = x^k / k! and L(k) = log(1 + a / 1) + ... + log(1 + a / k),
//   P = G e^(-x) (e^x + W),   G = x^a / Gamma(a + 1),   W = sum over k >= 1 of c(k) (e^(-L(k)) - 1),
// because x^k / ((a + 1) ... (a + k)) = c(k) e^(-L(k)). Hence
//   Q = (1 - G) - G e^(-x) W,
// where 1 - G = -expm1(a log x - lgamma(1 + a)) and every term of W is negative: the 1 is never formed.
// dQ/da = -G (log x - digamma(1 + a)) (1 + e^(-x) W) + G e^(-x) sum of c(k) e^(-L(k)) (1 / (1 + a) + ... + 1 / (k + a)).
template <class T>
T gamma_upper_small(double a, double x) {
  const double lx = std::log(x), g = a * lx - std::lgamma(1.0 + a), G = std::exp(g), ex = std::exp(-x);
  double c = 1.0, L = 0.0, H = 0.0, W = 0.0, W1 = 0.0;
  for (int k = 1; k <= 1000; ++k) {
    c *= x / k;
    L += std::log1p(a / k);
    H += 1.0 / (k + a);
    const double t = c * std::expm1(-L), t1 = c * std::exp(-L) * H;
    W += t;
    W1 += t1;
    // once k + 1 > 2 x each term is less than half the one before: what follows is less than the last term
    if (k + 1.0 > 2.0 * x && std::fabs(t) * 2.0 <= kEps * std::fabs(W) && t1 * 2.0 <= kEps * W1) {
      const double q = -std::expm1(g) - G * ex * W;
      return make<T>(q, -G * (lx - digamma(1.0 + a)) * (1.0 + ex * W) + G * ex * W1, 0.0);
    }
  }
  tl_noconv = true;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  return make<T>(nan, nan, nan);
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
  if (!(a > 0.0) || std::isnan(x) || x < 0.0 || std::isinf(a)) return make<T>(nan, nan, 0.0);
  if (x == 0.0) return C<T>(upper ? 1.0 : 0.0);
  if (std::isinf(x)) return C<T>(upper ? 0.0 : 1.0);
  T A = var<T>(a, 0);
  // below x = a + 1 the fraction for P (all terms positive there), above it the fraction for Q
  const bool low = x < a + 1.0;
  tl_noconv = false;
  T part = C<T>(0.0);
  bool direct = false;  // part is already what was asked for
  if (low && upper && a < 1.0) {
    part = gamma_upper_small<T>(a, x);
    direct = true;
  } else {
    T front = texp(gamma_log_front<T>(a, x, low));
    part = low ? front / gamma_lower_fraction<T>(A, x) : front / gamma_fraction<T>(A, x);
  }
  if (tl_noconv) {
    tl_noconv = false;
    note_noconv(upper ? "t_gammaincc" : "t_gammainc", a, nan, x);
    return make<T>(nan, nan, 0.0);
  }
  return (!direct && low == upper) ? C<T>(1.0) - part : part;
}

// The kernels below read the memory of their arguments (data_ptr): CPU tensors only. Anything else stops here, before
// a device pointer is read on the host (CUDA), a conversion fails with a message about something else (MPS has no
// float64), or a tensor without data is read (meta).
void need_cpu(const char* fns, std::initializer_list<std::pair<const char*, const at::Tensor*>> args) {
  for (const auto& p : args) {
    const at::Tensor& t = *p.second;
    if (!t.defined()) continue;
    if (!t.device().is_cpu() || t.layout() != at::kStrided) {
      throw std::runtime_error(std::string(fns) + " currently support CPU float64 tensors only (other real CPU types " +
                               "are computed in float64): argument `" + p.first + "` is on device '" + t.device().str() +
                               "'" + (t.layout() != at::kStrided ? " and is not a dense tensor" : "") +
                               ". Move the arguments to the CPU first ($cpu()).");
    }
  }
}
const char* kBetaFns = "t_betainc() and t_stdtr()";
const char* kGammaFns = "t_gammainc() and t_gammaincc()";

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
  need_cpu(kBetaFns, {{"a", &a}, {"b", &b}, {"x", &x}});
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
  need_cpu(kGammaFns, {{"a", &a}, {"x", &x}});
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
// pgamma() in places (a = 40, x = 35). The measured accuracy of this one is in the note at the end of this file.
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

// the device is checked here as well: this kernel runs for every backend (the Autograd key covers them all), and
// the function below it would call the CPU kernel directly
at::Tensor betainc_autograd(const at::Tensor& a, const at::Tensor& b, const at::Tensor& x) {
  need_cpu(kBetaFns, {{"a", &a}, {"b", &b}, {"x", &x}});
  return BetaincFn::apply(a, b, x);
}
at::Tensor gammainc_autograd(const at::Tensor& a, const at::Tensor& x, bool upper) {
  need_cpu(kGammaFns, {{"a", &a}, {"x", &x}});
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
// "" when every series and continued fraction since the last call converged; else a sentence for an R warning.
std::string core_special_take_warning() {
  long n = g_noconv.exchange(0);
  if (n == 0) return "";
  std::lock_guard<std::mutex> lk(g_noconv_mu);
  return "a continued fraction or series did not converge in " + std::to_string(kMaxIt) + " steps for " +
         std::to_string(n) + " element" + (n == 1 ? "" : "s") + " (first: " + g_noconv_first +
         "): NaN returned there, not the unconverged value; see ?t_betainc";
}
// the limit on the steps of a fraction; n > 0 sets it. Returns the limit before the call. For the tests.
int core_special_max_steps(int n) {
  const int old = kMaxIt;
  if (n > 0) kMaxIt = n;
  return old;
}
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

// ---- Measured accuracy (2026-12-24, macOS arm64, libtorch 2.7.1, R 4.5 as the reference) ----
// Reference: R's pbeta() and pgamma(). Grid: shape parameters 10^(-3, -2.5, ..., 10) (all pairs for the beta
// function); x at the quantiles of probability 1e-200, 1e-50, 1e-10, 1e-5, 0.01, 0.2, 0.5, 0.8, 0.99, 1 - 1e-5 and
// 1 - 1e-10, and at fixed values (beta: 1e-10 ... 1 - 1e-8; gamma: 1e-3 ... 1e10). 12711 points for I_x(a, b), 655 for
// P and Q; points where the reference is below 1e-300 are left out.
//
// Largest relative error where the function is well conditioned in x (condition number x f(x) / F(x) below 450):
//   I_x(a, b)  3.2e-13      P(a, x)  3.9e-13      Q(a, x)  2.9e-13
// with no trend in the size of the parameters (by decade of the larger parameter, I_x: 2e-15, 1e-14, 4e-14, 3e-13,
// 1e-13, 2e-13, 2e-14, 3e-15, 4e-15, 1e-15, 9e-15, then 1e-16 from 1e8 to 1e10).
// In the far tails of large parameters no double-precision result can do better than the condition number times
// 1.1e-16, since x itself is only known to that: there the difference from R is at most 2.3 times that bound
// (largest: 7e-11 at a = 1e10, b = 3e9, probability 1e-200, condition number 6e5).
// No NaN on the grid, nor at a = 1e11 ... 1e15 (errors up to 1.7e-13 there, at the mode of a = b = 1e15).
//
// Before this (lgamma differences in front, the fraction of DLMF 8.17.22 as it stands, the series of 8.11.4, a
// tolerance of 1e-16): 1e-10 at a = 1e5, 2e-8 at a = 1e8, and P(1e10, 1e10) = 0.34 instead of 0.50, without a warning.
//
// Gradients in a and b against central differences of log pbeta() / log pgamma() (Richardson, 6131 and 256 points,
// probabilities 1e-50 ... 1 - 1e-10): at most 3.4e-7 relative, which is the accuracy of the differences themselves
// (2e-11 for parameters near 1, growing with the parameter); the two never differ by more.
//
// What is not covered: a second derivative in a or b; float32 results are the float64 result rounded; parameters
// above 1e15 are not measured (a + 1 is no longer a + 1 there).
