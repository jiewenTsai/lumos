// Sobol points with nested uniform (Owen) scrambling, plain C++ (both builds).
//
// Direction numbers: S. Joe and F. Y. Kuo, "Constructing Sobol sequences with better two-dimensional projections",
// SIAM J. Sci. Comput. 30 (2008) 2635-2654 (file new-joe-kuo-6.21201 from https://web.maths.unsw.edu.au/~fkuo/sobol/),
// first 64 dimensions. Each polynomial is stored with its leading and constant bits.
// The table below (the arrays of degrees, polynomials and initial direction numbers) is theirs, under this licence:
//
// Copyright (c) 2008, Frances Y. Kuo and Stephen Joe
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//     * Redistributions of source code must retain the above copyright
//       notice, this list of conditions and the following disclaimer.
//
//     * Redistributions in binary form must reproduce the above copyright
//       notice, this list of conditions and the following disclaimer in the
//       documentation and/or other materials provided with the distribution.
//
//     * Neither the names of the copyright holders nor the names of the
//       University of New South Wales and the University of Waikato
//       and its contributors may be used to endorse or promote products derived
//       from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
// WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS BE LIABLE FOR ANY
// DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// Everything else in this file is part of lumos (GPL (>= 3)).
// Standard headers first and no short R names: the R macro length() breaks <locale> of newer libc++ (Apple clang 21).
#include <cstdint>
#include <vector>
#ifndef R_NO_REMAP
#define R_NO_REMAP
#endif
#include <R.h>
#include <Rinternals.h>

namespace {

constexpr int kDim = 64, kDeg = 9, kBits = 32;

const uint32_t kPoly[kDim] = {
    1, 3, 7, 11, 13, 19, 25, 37, 41, 47, 55, 59, 61, 67, 91, 97, 
    103, 109, 115, 131, 137, 143, 145, 157, 167, 171, 185, 191, 193, 203, 211, 213, 
    229, 239, 241, 247, 253, 285, 299, 301, 333, 351, 355, 357, 361, 369, 391, 397, 
    425, 451, 463, 487, 501, 529, 539, 545, 557, 563, 601, 607, 617, 623, 631, 637};

const uint32_t kInit[kDim][kDeg] = {
    {1, 0, 0, 0, 0, 0, 0, 0, 0},
    {1, 0, 0, 0, 0, 0, 0, 0, 0},
    {1, 3, 0, 0, 0, 0, 0, 0, 0},
    {1, 3, 1, 0, 0, 0, 0, 0, 0},
    {1, 1, 1, 0, 0, 0, 0, 0, 0},
    {1, 1, 3, 3, 0, 0, 0, 0, 0},
    {1, 3, 5, 13, 0, 0, 0, 0, 0},
    {1, 1, 5, 5, 17, 0, 0, 0, 0},
    {1, 1, 5, 5, 5, 0, 0, 0, 0},
    {1, 1, 7, 11, 19, 0, 0, 0, 0},
    {1, 1, 5, 1, 1, 0, 0, 0, 0},
    {1, 1, 1, 3, 11, 0, 0, 0, 0},
    {1, 3, 5, 5, 31, 0, 0, 0, 0},
    {1, 3, 3, 9, 7, 49, 0, 0, 0},
    {1, 1, 1, 15, 21, 21, 0, 0, 0},
    {1, 3, 1, 13, 27, 49, 0, 0, 0},
    {1, 1, 1, 15, 7, 5, 0, 0, 0},
    {1, 3, 1, 15, 13, 25, 0, 0, 0},
    {1, 1, 5, 5, 19, 61, 0, 0, 0},
    {1, 3, 7, 11, 23, 15, 103, 0, 0},
    {1, 3, 7, 13, 13, 15, 69, 0, 0},
    {1, 1, 3, 13, 7, 35, 63, 0, 0},
    {1, 3, 5, 9, 1, 25, 53, 0, 0},
    {1, 3, 1, 13, 9, 35, 107, 0, 0},
    {1, 3, 1, 5, 27, 61, 31, 0, 0},
    {1, 1, 5, 11, 19, 41, 61, 0, 0},
    {1, 3, 5, 3, 3, 13, 69, 0, 0},
    {1, 1, 7, 13, 1, 19, 1, 0, 0},
    {1, 3, 7, 5, 13, 19, 59, 0, 0},
    {1, 1, 3, 9, 25, 29, 41, 0, 0},
    {1, 3, 5, 13, 23, 1, 55, 0, 0},
    {1, 3, 7, 3, 13, 59, 17, 0, 0},
    {1, 3, 1, 3, 5, 53, 69, 0, 0},
    {1, 1, 5, 5, 23, 33, 13, 0, 0},
    {1, 1, 7, 7, 1, 61, 123, 0, 0},
    {1, 1, 7, 9, 13, 61, 49, 0, 0},
    {1, 3, 3, 5, 3, 55, 33, 0, 0},
    {1, 3, 1, 15, 31, 13, 49, 245, 0},
    {1, 3, 5, 15, 31, 59, 63, 97, 0},
    {1, 3, 1, 11, 11, 11, 77, 249, 0},
    {1, 3, 1, 11, 27, 43, 71, 9, 0},
    {1, 1, 7, 15, 21, 11, 81, 45, 0},
    {1, 3, 7, 3, 25, 31, 65, 79, 0},
    {1, 3, 1, 1, 19, 11, 3, 205, 0},
    {1, 1, 5, 9, 19, 21, 29, 157, 0},
    {1, 3, 7, 11, 1, 33, 89, 185, 0},
    {1, 3, 3, 3, 15, 9, 79, 71, 0},
    {1, 3, 7, 11, 15, 39, 119, 27, 0},
    {1, 1, 3, 1, 11, 31, 97, 225, 0},
    {1, 1, 1, 3, 23, 43, 57, 177, 0},
    {1, 3, 7, 7, 17, 17, 37, 71, 0},
    {1, 3, 1, 5, 27, 63, 123, 213, 0},
    {1, 1, 3, 5, 11, 43, 53, 133, 0},
    {1, 3, 5, 5, 29, 17, 47, 173, 479},
    {1, 3, 3, 11, 3, 1, 109, 9, 69},
    {1, 1, 1, 5, 17, 39, 23, 5, 343},
    {1, 3, 1, 5, 25, 15, 31, 103, 499},
    {1, 1, 1, 11, 11, 17, 63, 105, 183},
    {1, 1, 5, 11, 9, 29, 97, 231, 363},
    {1, 1, 5, 15, 19, 45, 41, 7, 383},
    {1, 3, 7, 7, 31, 19, 83, 137, 221},
    {1, 1, 1, 3, 23, 15, 111, 223, 83},
    {1, 1, 5, 13, 31, 15, 55, 25, 161},
    {1, 1, 3, 13, 25, 47, 39, 87, 257}};

// direction integers v[0..31] of one dimension, scaled to 32 bits
void directions(int dim, uint32_t* v) {
  if (dim == 0) {
    for (int i = 0; i < kBits; ++i) v[i] = 1u << (kBits - 1 - i);
    return;
  }
  const uint32_t p = kPoly[dim];
  int deg = 0;
  while ((p >> (deg + 1)) != 0u) ++deg;
  for (int i = 0; i < deg; ++i) v[i] = kInit[dim][i] << (kBits - 1 - i);
  for (int i = deg; i < kBits; ++i) {
    uint32_t x = v[i - deg] ^ (v[i - deg] >> deg);
    for (int k = 1; k < deg; ++k)
      if ((p >> (deg - k)) & 1u) x ^= v[i - k];
    v[i] = x;
  }
}

inline uint64_t mix64(uint64_t x) {  // splitmix64
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

// Owen scrambling: the flip of bit b depends on all higher bits of x. The node of the binary tree is coded as a
// leading 1 followed by those bits, so every node of one dimension has its own random bit.
inline uint32_t owen(uint32_t x, uint64_t key) {
  uint32_t out = 0u;
  uint64_t node = 1u;
  for (int b = kBits - 1; b >= 0; --b) {
    const uint32_t bit = (x >> b) & 1u;
    out |= (bit ^ (uint32_t)(mix64(key ^ mix64(node)) & 1u)) << b;
    node = (node << 1) | bit;
  }
  return out;
}

}  // namespace

extern "C" SEXP lumos_sobol_(SEXP n_, SEXP d_, SEXP scramble_, SEXP seed_) {
  const int n = Rf_asInteger(n_), d = Rf_asInteger(d_), scr = Rf_asLogical(scramble_);
  const uint64_t seed = (uint64_t)(int64_t)Rf_asInteger(seed_);
  if (n == NA_INTEGER || n < 1) Rf_error("lumos_sobol: n must be a positive integer");
  if (d == NA_INTEGER || d < 1 || d > kDim) Rf_error("lumos_sobol: d must be in 1..%d", kDim);
  SEXP ans = PROTECT(Rf_allocMatrix(REALSXP, n, d));
  double* out = REAL(ans);
  uint32_t v[kBits];
  for (int j = 0; j < d; ++j) {
    directions(j, v);
    const uint64_t key = mix64(mix64(seed) ^ (uint64_t)(j + 1));
    double* col = out + (R_xlen_t)j * n;
    uint32_t x = 0u;
    for (int i = 0; i < n; ++i) {
      // scrambled points sit at the middle of their 2^-32 cell, so they are never 0 or 1
      col[i] = scr ? ((double)owen(x, key) + 0.5) * 0x1p-32 : (double)x * 0x1p-32;
      int c = 0;  // Gray code order: the lowest zero bit of i
      while ((i >> c) & 1) ++c;
      x ^= v[c];
    }
  }
  UNPROTECT(1);
  return ans;
}

// Halton points 1..n in d dimensions: radical inverse of i in the first d primes (no limit on d).
// The arithmetic is the same as lumos's former R version, so the points are identical.
extern "C" SEXP lumos_halton_(SEXP n_, SEXP d_) {
  const int n = Rf_asInteger(n_), d = Rf_asInteger(d_);
  if (n == NA_INTEGER || n < 1) Rf_error("lumos_halton: n must be a positive integer");
  if (d == NA_INTEGER || d < 1) Rf_error("lumos_halton: d must be a positive integer");
  std::vector<int> primes;
  for (int c = 2; (int)primes.size() < d; ++c) {
    bool p = true;
    for (int q : primes) {
      if (q * q > c) break;
      if (c % q == 0) { p = false; break; }
    }
    if (p) primes.push_back(c);
  }
  SEXP ans = PROTECT(Rf_allocMatrix(REALSXP, n, d));
  double* out = REAL(ans);
  for (int j = 0; j < d; ++j) {
    const double b = primes[j];
    const int bi = primes[j];
    double* col = out + (R_xlen_t)j * n;
    for (int i = 1; i <= n; ++i) {
      double f = 1.0, r = 0.0;
      int k = i;
      while (k > 0) {
        f = f / b;
        r = r + f * (double)(k % bi);
        k /= bi;
      }
      col[i - 1] = r;
    }
  }
  UNPROTECT(1);
  return ans;
}
