// Small vector kernels for the linpred pass, written with the GCC/clang vector extension (4 doubles at a time): they
// vectorise at -O2 without extra compiler flags. On x86-64 each kernel is also compiled for AVX2 + FMA and the CPU is
// asked once which set to use (`kernels()`), so a binary stays portable. Other platforms use their base
// instruction set. Results of the variants differ by rounding (about 1e-16 relative) because FMA rounds once.
#ifndef LUMOS_SIMD_H
#define LUMOS_SIMD_H

#include <cmath>
#include <cstdint>
#include <vector>
#include <cstring>

// (not on Windows: GCC there does not keep 32-byte stack alignment)
#if defined(__x86_64__) && !defined(_WIN32) && defined(__GNUC__)
#define LUMOS_AVX2 1
#endif
#define LUMOS_INLINE static inline __attribute__((always_inline))

namespace lumos_simd {

constexpr int W = 4;
typedef double vd __attribute__((vector_size(32)));
typedef int64_t vi __attribute__((vector_size(32)));

// forced inline, by reference: passing 32-byte vectors through a non-inlined call has an ABI that depends on the target
LUMOS_INLINE void ld(vd& v, const double* p) { std::memcpy(&v, p, sizeof(vd)); }
LUMOS_INLINE void st(double* p, const vd& v) { std::memcpy(p, &v, sizeof(vd)); }

// e = exp(x). Cody-Waite reduction, degree-13 Taylor polynomial on |r| <= log(2)/2. x is clamped to [-708, 709];
// NaN stays NaN
LUMOS_INLINE void vexp(vd& out, const vd& x0) {
  const vd lo = x0 * 0.0 - 708.0, hi = x0 * 0.0 + 709.0;
  vd x = x0 < lo ? lo : x0;
  x = x > hi ? hi : x;
  const double magic = 6755399441055744.0;  // 1.5 * 2^52: adding it rounds to an integer held in the low bits
  const vd t = x * 1.4426950408889634074 + magic;
  const vd k = t - magic;
  const vd r = (x - k * 6.93147180369123816490e-01) - k * 1.90821492927058770002e-10;
  vd p = r * (1.0 / 6227020800.0) + 1.0 / 479001600.0;
  p = p * r + 1.0 / 39916800.0;
  p = p * r + 1.0 / 3628800.0;
  p = p * r + 1.0 / 362880.0;
  p = p * r + 1.0 / 40320.0;
  p = p * r + 1.0 / 5040.0;
  p = p * r + 1.0 / 720.0;
  p = p * r + 1.0 / 120.0;
  p = p * r + 1.0 / 24.0;
  p = p * r + 1.0 / 6.0;
  p = p * r + 0.5;
  p = p * r + 1.0;
  p = p * r + 1.0;
  vi b;
  std::memcpy(&b, &t, sizeof b);
  b = (b + 1023) << 52;  // the magic number's own low bits are zero
  vd s;
  std::memcpy(&s, &b, sizeof s);
  out = p * s;
}

// log(x) for normal positive x: x = 2^k f with f in [sqrt(1/2), sqrt(2)), same polynomial as vlog1p01
LUMOS_INLINE void vlog(vd& out, const vd& x) {
  const int64_t shift = 0x3ff0000000000000LL - 0x3fe6a09e667f3bcdLL;
  vi b;
  std::memcpy(&b, &x, sizeof b);
  b += shift;
  const vi ki = (b >> 52) - 1023 + 0x4338000000000000LL;  // k in the low bits of 1.5 * 2^52
  const vi mi = (b & 0x000fffffffffffffLL) + 0x3fe6a09e667f3bcdLL;
  vd k, m;
  std::memcpy(&k, &ki, sizeof k);
  std::memcpy(&m, &mi, sizeof m);
  k -= 6755399441055744.0;
  const vd f = m - 1.0, s = f / (2.0 + f), z = s * s;
  vd R = z * 1.479819860511658591e-01 + 1.531383769920937332e-01;
  R = R * z + 1.818357216161805012e-01;
  R = R * z + 2.222219843214978396e-01;
  R = R * z + 2.857142874366239149e-01;
  R = R * z + 3.999999999940941908e-01;
  R = R * z + 6.666666666666735130e-01;
  R = R * z;
  const vd h = 0.5 * f * f;
  out = k * 6.93147180369123816490e-01 - ((h - (s * (h + R) + k * 1.90821492927058770002e-10)) - f);
}

// log(1 + e) for 0 <= e <= 1 (fdlibm log polynomial, with the rounding of 1 + e put back)
LUMOS_INLINE void vlog1p01(vd& out, const vd& e) {
  const vd one = e * 0.0 + 1.0;
  const vd u = one + e;
  const vd c = (e - (u - one)) / u;
  const vi big = u > 1.4142135623730951;
  const vd f = (big ? u * 0.5 : u) - 1.0;
  const vd k = big ? one : one * 0.0;
  const vd s = f / (2.0 + f), z = s * s;
  vd R = z * 1.479819860511658591e-01 + 1.531383769920937332e-01;
  R = R * z + 1.818357216161805012e-01;
  R = R * z + 2.222219843214978396e-01;
  R = R * z + 2.857142874366239149e-01;
  R = R * z + 3.999999999940941908e-01;
  R = R * z + 6.666666666666735130e-01;
  R = R * z;
  const vd h = 0.5 * f * f;
  out = k * 6.93147180369123816490e-01 - ((h - (s * (h + R) + (k * 1.90821492927058770002e-10 + c))) - f);
}

// logit link: ll = y eta - n log(1 + e^eta), and its first three derivatives in eta. L += ll. res, s, s3 may be null
LUMOS_INLINE void logit_block(const vd& eta, double y, double n, vd& ll, vd& r, vd& s, vd& s3) {
  const vd zero = eta * 0.0;
  const vi pos = eta > 0.0;
  vd e, l1;
  vexp(e, pos ? -eta : eta);
  vlog1p01(l1, e);
  const vd q = 1.0 / (1.0 + e), eq = e * q;  // logistic(|eta|) and logistic(-|eta|)
  const vd p = pos ? q : eq;
  ll = y * eta - n * ((pos ? eta : zero) + l1);
  r = y - n * p;
  s = -n * (q * eq);
  s3 = s * (1.0 - 2.0 * p);
}
LUMOS_INLINE void pois_block(const vd& eta, double y, double, vd& ll, vd& r, vd& s, vd& s3) {
  vd mu;
  vexp(mu, eta);
  ll = y * eta - mu;
  r = y - mu;
  s = -mu;
  s3 = -mu;
}

#define LUMOS_ROWS(NAME, BLOCK)                                                                                  \
  LUMOS_INLINE void NAME(int Q, double y, double n, const double* eta, double* L, double* res, double* s,        \
                         double* s3) {                                                                           \
    int q = 0;                                                                                                   \
    vd x, ll, r, sv, tv, a;                                                                                      \
    for (; q + W <= Q; q += W) {                                                                                 \
      ld(x, eta + q);                                                                                            \
      BLOCK(x, y, n, ll, r, sv, tv);                                                                             \
      ld(a, L + q);                                                                                              \
      a += ll;                                                                                                   \
      st(L + q, a);                                                                                              \
      if (res) st(res + q, r);                                                                                   \
      if (s) st(s + q, sv);                                                                                      \
      if (s3) st(s3 + q, tv);                                                                                    \
    }                                                                                                            \
    if (q < Q) {                                                                                                 \
      const size_t m = (size_t)(Q - q) * sizeof(double);                                                         \
      double b[W] = {0.0};                                                                                       \
      std::memcpy(b, eta + q, m);                                                                                \
      ld(x, b);                                                                                                  \
      BLOCK(x, y, n, ll, r, sv, tv);                                                                             \
      for (int i = 0; i < Q - q; ++i) L[q + i] += ll[i];                                                         \
      if (res) { st(b, r); std::memcpy(res + q, b, m); }                                                         \
      if (s) { st(b, sv); std::memcpy(s + q, b, m); }                                                            \
      if (s3) { st(b, tv); std::memcpy(s3 + q, b, m); }                                                          \
    }                                                                                                            \
  }
LUMOS_ROWS(rows_logit_b, logit_block)
LUMOS_ROWS(rows_pois_b, pois_block)
#undef LUMOS_ROWS

// softmax over G predictors and a reference category with predictor 0. eta and res are G x Q (one row of Q nodes per
// predictor); pick is the observed predictor, -1 for the reference. L += log p(observed); res = 1(observed) - p
LUMOS_INLINE void softmax_block(int G, int pick, const double* eta, int stride, double* L, double* res, int rstride) {
  vd mx = {0.0}, x, e, s, ls, po = {0.0}, l;
  for (int c = 0; c < G; ++c) {
    ld(x, eta + (size_t)c * stride);
    mx = x > mx ? x : mx;
    if (c == pick) po = x;
  }
  vexp(s, -mx);
  for (int c = 0; c < G; ++c) {
    ld(x, eta + (size_t)c * stride);
    vexp(e, x - mx);
    s += e;
    if (res) st(res + (size_t)c * rstride, e);
  }
  vlog(ls, s);
  ld(l, L);
  l += po - mx - ls;
  st(L, l);
  if (!res) return;
  const vd is = 1.0 / s;
  for (int c = 0; c < G; ++c) {
    ld(e, res + (size_t)c * rstride);
    e = (c == pick ? 1.0 : 0.0) - e * is;
    st(res + (size_t)c * rstride, e);
  }
}

LUMOS_INLINE void rows_softmax_b(int Q, int G, int pick, const double* eta, double* L, double* res) {
  int q = 0;
  for (; q + W <= Q; q += W) softmax_block(G, pick, eta + q, Q, L + q, res ? res + q : nullptr, Q);
  if (q == Q) return;
  // last Q mod W nodes: through padded buffers
  const int nq = Q - q;
  std::vector<double> b((size_t)2 * G * W, 0.0);
  double l[W] = {0.0};
  for (int c = 0; c < G; ++c) for (int i = 0; i < nq; ++i) b[(size_t)c * W + i] = eta[(size_t)c * Q + q + i];
  for (int i = 0; i < nq; ++i) l[i] = L[q + i];
  double* br = res ? &b[(size_t)G * W] : nullptr;
  softmax_block(G, pick, b.data(), W, l, br, W);
  for (int i = 0; i < nq; ++i) L[q + i] = l[i];
  if (res) for (int c = 0; c < G; ++c) for (int i = 0; i < nq; ++i) res[(size_t)c * Q + q + i] = br[(size_t)c * W + i];
}

// y += a x
LUMOS_INLINE void axpy_b(int Q, double a, const double* x, double* y) {
  int q = 0;
  vd u, v;
  for (; q + W <= Q; q += W) { ld(u, x + q); ld(v, y + q); v += a * u; st(y + q, v); }
  for (; q < Q; ++q) y[q] += a * x[q];
}
// y += a x z
LUMOS_INLINE void axzpy_b(int Q, double a, const double* x, const double* z, double* y) {
  int q = 0;
  vd u, v, t;
  for (; q + W <= Q; q += W) { ld(u, x + q); ld(t, z + q); ld(v, y + q); v += a * u * t; st(y + q, v); }
  for (; q < Q; ++q) y[q] += a * x[q] * z[q];
}
// z = x y
LUMOS_INLINE void mul_b(int Q, const double* x, const double* y, double* z) {
  int q = 0;
  vd u, v;
  for (; q + W <= Q; q += W) { ld(u, x + q); ld(v, y + q); u *= v; st(z + q, u); }
  for (; q < Q; ++q) z[q] = x[q] * y[q];
}
// sum x y
LUMOS_INLINE double dot_b(int Q, const double* x, const double* y) {
  int q = 0;
  vd u, v, a = {0.0};
  for (; q + W <= Q; q += W) { ld(u, x + q); ld(v, y + q); a += u * v; }
  double z = (a[0] + a[2]) + (a[1] + a[3]);
  for (; q < Q; ++q) z += x[q] * y[q];
  return z;
}
// sum x y t
LUMOS_INLINE double dot3_b(int Q, const double* x, const double* y, const double* t) {
  int q = 0;
  vd u, v, s, a = {0.0};
  for (; q + W <= Q; q += W) { ld(u, x + q); ld(v, y + q); ld(s, t + q); a += u * v * s; }
  double z = (a[0] + a[2]) + (a[1] + a[3]);
  for (; q < Q; ++q) z += x[q] * y[q] * t[q];
  return z;
}

// logit rows with libm, one node at a time: faster than the vector form on plain SSE2 (no blend instruction)
inline void rows_logit_libm(int Q, double y, double n, const double* eta, double* L, double* res, double* s, double* s3) {
  for (int q = 0; q < Q; ++q) {
    const double x = eta[q], e = std::exp(-std::fabs(x)), u = 1.0 / (1.0 + e), p = x > 0 ? u : e * u;
    const double sv = -n * (u * (e * u));
    L[q] += y * x - n * ((x > 0 ? x : 0.0) + std::log1p(e));
    if (res) res[q] = y - n * p;
    if (s) s[q] = sv;
    if (s3) s3[q] = sv * (1.0 - 2.0 * p);
  }
}

struct Kernels {
  void (*rows_logit)(int, double, double, const double*, double*, double*, double*, double*);
  void (*rows_pois)(int, double, double, const double*, double*, double*, double*, double*);
  void (*rows_softmax)(int, int, int, const double*, double*, double*);
  void (*axpy)(int, double, const double*, double*);
  void (*axzpy)(int, double, const double*, const double*, double*);
  void (*mul)(int, const double*, const double*, double*);
  double (*dot)(int, const double*, const double*);
  double (*dot3)(int, const double*, const double*, const double*);
};

#define LUMOS_SET(SUF, ATTR)                                                                                           \
  ATTR static void rows_logit_##SUF(int Q, double y, double n, const double* e, double* L, double* r, double* s,       \
                                    double* t) { rows_logit_b(Q, y, n, e, L, r, s, t); }                               \
  ATTR static void rows_pois_##SUF(int Q, double y, double n, const double* e, double* L, double* r, double* s,        \
                                   double* t) { rows_pois_b(Q, y, n, e, L, r, s, t); }                                 \
  ATTR static void rows_softmax_##SUF(int Q, int G, int pick, const double* e, double* L, double* r) {                 \
    rows_softmax_b(Q, G, pick, e, L, r); }                                                                             \
  ATTR static void axpy_##SUF(int Q, double a, const double* x, double* y) { axpy_b(Q, a, x, y); }                     \
  ATTR static void axzpy_##SUF(int Q, double a, const double* x, const double* z, double* y) { axzpy_b(Q, a, x, z, y); } \
  ATTR static void mul_##SUF(int Q, const double* x, const double* y, double* z) { mul_b(Q, x, y, z); }                \
  ATTR static double dot_##SUF(int Q, const double* x, const double* y) { return dot_b(Q, x, y); }                     \
  ATTR static double dot3_##SUF(int Q, const double* x, const double* y, const double* t) { return dot3_b(Q, x, y, t); } \
  static const Kernels set_##SUF = {rows_logit_##SUF, rows_pois_##SUF, rows_softmax_##SUF, axpy_##SUF, axzpy_##SUF, mul_##SUF, dot_##SUF,  \
                                    dot3_##SUF};
LUMOS_SET(base, )
#ifdef LUMOS_AVX2
LUMOS_SET(avx2, __attribute__((target("avx2,fma"))))
#endif
#undef LUMOS_SET

inline const Kernels& kernels() {
#ifdef LUMOS_AVX2
  static const bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  if (avx2) return set_avx2;
#endif
#if defined(__SSE2__) || defined(_M_X64)
  static const Kernels sse2 = {rows_logit_libm, rows_pois_base, rows_softmax_base, axpy_base, axzpy_base, mul_base, dot_base, dot3_base};
  return sse2;
#else
  return set_base;
#endif
}

}  // namespace lumos_simd

#endif
