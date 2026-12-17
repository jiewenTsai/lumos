// lumos linpred: one fused pass over the data for the log marginal likelihood
// of a model whose linear predictor is linear in the Laplace effects psi and
// whose unit-level latent theta is integrated with given quadrature nodes:
//
//   eta_r(theta) = offset_r + sum_k A_rk theta_k + sum_t c_rt psi[j_rt] * (theta_{k_t} or 1)
//   f(psi)       = sum_u log sum_q exp(lw_uq + sum_{r in u} log p(y_r | eta_r(theta_uq)))
//
// It returns f, its gradient g in psi and its Hessian H in psi (Louis identity:
// H = sum_u [sum_q w_uq (B_uq + G_uq G_uq') - gbar_u gbar_u'], where w_uq are the
// posterior node weights, G_uq the gradient of the unit-node log likelihood and
// B_uq its Hessian). Because each term holds at most one psi factor, the
// Hessian of eta in psi is zero and B_uq = sum_r s_rq d_rq d_rq', with s the
// second derivative of the row log likelihood in eta and d_rq = d eta / d psi.
//
// need = 3 also returns tr_j = sum_u tr(Ainv d_j H_u) for a given symmetric
// matrix Ainv (the inverse of the joint negative Hessian), which gives the
// gradient of (1/2) log det for the third-order (TMC) mean correction. With
// d_j w_q = w_q (G_qj - gbar_j) and d_j s_rq = s3_rq d_rqj:
//   tr_j(u) = sum_q w_q [sum_r (s3_rq c_rq + 2 s_rq e_rq) d_rqj + x_q (G_qj - gbar_j)] - 2 (H_u Ainv gbar)_j
// with c_rq = d_rq' Ainv d_rq, e_rq = d_rq' Ainv G_q and x_q = tr(Ainv B_q) + G_q' Ainv G_q.
//
// Everything that depends on the outer parameters (nodes, log weights,
// offset, A, c, sigma) is computed by the caller at each outer point; the
// kernel only needs doubles, so it builds with and without libtorch. Rows are
// read in the order `ord`, grouped by unit: rows ord[off[u]] .. ord[off[u+1]-1]
// belong to unit u. Intermediate per row-node values never leave the cache
// (the torch path writes several n x Q tensors per evaluation, so it is bound
// by memory bandwidth).

#include <R.h>
#include <Rinternals.h>
#include <Rmath.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "lumos_simd.h"

namespace {

enum Family { BERNOULLI_LOGIT = 1, BINOMIAL_LOGIT = 2, POISSON_LOG = 3, NORMAL = 4 };

// one row at Q nodes, normal with identity link: L += log likelihood; residual, second and third derivative in eta.
// The logit and log links are in lumos_simd.h
inline void rows_normal(int Q, double y, double sig, const double* eta, double* L, double* res, double* s, double* s3) {
  const double iv = 1.0 / (sig * sig);
  for (int q = 0; q < Q; ++q) {
    const double r = y - eta[q];
    L[q] += -0.5 * r * r * iv;
    if (res) res[q] = r * iv;
    if (s) s[q] = -iv;
    if (s3) s3[q] = 0.0;
  }
}

// constant part of the row log likelihood (does not depend on eta)
inline double row_const(int fam, double y, double n, double sig) {
  switch (fam) {
    case BINOMIAL_LOGIT:
      return Rf_lchoose(n, y);
    case POISSON_LOG:
      return -Rf_lgammafn(y + 1.0);
    case NORMAL:
      return -0.5 * std::log(2.0 * M_PI) - std::log(sig);
    default:
      return 0.0;
  }
}

SEXP elt(SEXP list, const char* name) {
  SEXP nms = Rf_getAttrib(list, R_NamesSymbol);
  for (R_xlen_t i = 0; i < Rf_xlength(list); ++i)
    if (std::strcmp(CHAR(STRING_ELT(nms, i)), name) == 0) return VECTOR_ELT(list, i);
  return R_NilValue;
}

const double* dbl(SEXP list, const char* name, R_xlen_t len, bool optional = false) {
  SEXP x = elt(list, name);
  if (Rf_isNull(x)) {
    if (optional) return nullptr;
    Rf_error("lumos_linpred: '%s' is missing", name);
  }
  if (TYPEOF(x) != REALSXP) Rf_error("lumos_linpred: '%s' must be double", name);
  if (len >= 0 && Rf_xlength(x) != len)
    Rf_error("lumos_linpred: '%s' has length %lld, expected %lld", name, (long long)Rf_xlength(x), (long long)len);
  return REAL(x);
}

const int* integer(SEXP list, const char* name, R_xlen_t len) {
  SEXP x = elt(list, name);
  if (TYPEOF(x) != INTSXP) Rf_error("lumos_linpred: '%s' must be integer", name);
  if (len >= 0 && Rf_xlength(x) != len)
    Rf_error("lumos_linpred: '%s' has length %lld, expected %lld", name, (long long)Rf_xlength(x), (long long)len);
  return INTEGER(x);
}

}  // namespace

extern "C" {

// st: list(family, y, trials (or NULL), ord (0-based), off (length U + 1), term_psi (n x T, 0-based, -1 = no psi in
//     this row), term_theta (length T, 0-based, -1 = no theta factor), n_psi, K, Q)
// dyn: list(nodes (Q x K x U), lw (Q x U), offset (n), A (n x K or NULL), coef (n x T), sigma (n or 1, normal only))
// need: 0 = f, 1 = f and g, 2 = f, g and H, 3 = also tr (needs dyn$Ainv, n_psi x n_psi)
SEXP lumos_linpred_fgh(SEXP st, SEXP dyn, SEXP psi_, SEXP need_) {
  const int fam = Rf_asInteger(elt(st, "family"));
  const int P = Rf_asInteger(elt(st, "n_psi")), K = Rf_asInteger(elt(st, "K")), Q = Rf_asInteger(elt(st, "Q"));
  const int need = Rf_asInteger(need_);
  SEXP off_ = elt(st, "off");
  const int U = Rf_length(off_) - 1;
  const int* off = INTEGER(off_);
  const double* y = dbl(st, "y", -1);
  const R_xlen_t n = Rf_xlength(elt(st, "y"));
  const double* trials = dbl(st, "trials", n, true);
  const int* ord = integer(st, "ord", n);
  SEXP tth_ = elt(st, "term_theta");
  const int T = Rf_length(tth_);
  const int* tth = INTEGER(tth_);
  const int* tpsi = T > 0 ? integer(st, "term_psi", n * T) : nullptr;
  const double* nodes = dbl(dyn, "nodes", (R_xlen_t)Q * K * U);
  const double* lw = dbl(dyn, "lw", (R_xlen_t)Q * U);
  const double* offset = dbl(dyn, "offset", n);
  const double* A = K > 0 ? dbl(dyn, "A", n * K, true) : nullptr;
  const double* coef = T > 0 ? dbl(dyn, "coef", n * T) : nullptr;
  SEXP sig_ = elt(dyn, "sigma");
  const double* sig = nullptr;
  bool sig_scalar = true;
  if (fam == NORMAL) {
    if (TYPEOF(sig_) != REALSXP) Rf_error("lumos_linpred: 'sigma' (double) is needed for the normal family");
    sig = REAL(sig_);
    sig_scalar = Rf_xlength(sig_) == 1;
    if (!sig_scalar && Rf_xlength(sig_) != n) Rf_error("lumos_linpred: 'sigma' must have length 1 or n");
  }
  if (Rf_length(psi_) != P || TYPEOF(psi_) != REALSXP) Rf_error("lumos_linpred: psi must be double of length n_psi");
  const double* psi = REAL(psi_);
  const double* Ainv = need >= 3 ? dbl(dyn, "Ainv", (R_xlen_t)P * P) : nullptr;

  const lumos_simd::Kernels& kn = lumos_simd::kernels();
  double f = 0.0;
  std::vector<double> g(need >= 1 ? P : 0, 0.0), H(need >= 2 ? (size_t)P * P : 0, 0.0), tr(need >= 3 ? P : 0, 0.0);
  std::vector<double> Al, v, tv, s3_s, ag;
  // per-unit scratch: local index of each psi touched by the unit's rows
  std::vector<int> loc(P, -1), touched;
  std::vector<double> L(Q), w(Q), G, gb, Hl, res_s, s_s, slope(K), eta_q(Q), ws(Q), phi1(Q), mom;
  std::vector<char> mom_ok;
  std::vector<int> jloc;    // local psi index of each (row, term) of the unit
  std::vector<double> dco;  // coefficient c_rt of each (row, term)
  // compact list of the active terms of each row (TE138): local psi index, theta factor (-1 = none), coefficient
  std::vector<int> cs, ca, ckk;
  std::vector<double> cc;
  if (need >= 3 && T > 64) Rf_error("lumos_linpred: need = 3 supports at most 64 terms");
  const int K1 = K + 1;  // theta factor index shifted by one: 0 = no theta factor
  for (int u = 0; u < U; ++u) {
    const int r0 = off[u], r1 = off[u + 1], nr = r1 - r0;
    // local psi indices of this unit
    touched.clear();
    jloc.assign((size_t)nr * T, -1);
    dco.assign((size_t)nr * T, 0.0);
    cs.assign(nr + 1, 0);
    ca.clear();
    ckk.clear();
    cc.clear();
    for (int i = 0; i < nr; ++i) {
      const int r = ord[r0 + i];
      cs[i] = (int)ca.size();
      for (int t = 0; t < T; ++t) {
        const int j = tpsi[(R_xlen_t)t * n + r];
        if (j < 0) continue;
        if (j >= P) Rf_error("lumos_linpred: term_psi index %d out of range", j);
        if (loc[j] < 0) {
          loc[j] = (int)touched.size();
          touched.push_back(j);
        }
        jloc[(size_t)i * T + t] = loc[j];
        dco[(size_t)i * T + t] = coef[(R_xlen_t)t * n + r];
        ca.push_back(loc[j]);
        ckk.push_back(tth[t]);
        cc.push_back(coef[(R_xlen_t)t * n + r]);
      }
    }
    cs[nr] = (int)ca.size();
    const int m = (int)touched.size();
    std::fill(L.begin(), L.end(), 0.0);
    if (need >= 1) {
      G.assign((size_t)m * Q, 0.0);  // G[a * Q + q]
      res_s.resize((size_t)nr * Q);
    }
    if (need >= 2) s_s.resize((size_t)nr * Q);
    if (need >= 3) s3_s.resize((size_t)nr * Q);
    const double* nd = nodes + (size_t)u * Q * K;  // nodes[q + Q * (k + K * u)]
    // theta factor of a term at node q: 1 for k < 0, else the node value
    auto phi = [&](int k) -> const double* { return k < 0 ? nullptr : nd + (size_t)Q * k; };
    double cst = 0.0;
    for (int i = 0; i < nr; ++i) {
      const int r = ord[r0 + i];
      const double yr = y[r], nn = trials ? trials[r] : 1.0, sg = sig ? (sig_scalar ? sig[0] : sig[r]) : 1.0;
      cst += row_const(fam, yr, nn, sg);
      // eta_q = base + sum_k slope_k theta_kq: the psi terms are folded into base (no theta factor) or slope_k
      double base = offset[r];
      for (int k = 0; k < K; ++k) slope[k] = A ? A[(R_xlen_t)k * n + r] : 0.0;
      for (int c = cs[i]; c < cs[i + 1]; ++c) {
        const double cp = cc[c] * psi[touched[ca[c]]];
        if (ckk[c] < 0) base += cp; else slope[ckk[c]] += cp;
      }
      for (int q = 0; q < Q; ++q) eta_q[q] = base;
      for (int k = 0; k < K; ++k) {
        const double sk = slope[k], *th = nd + (size_t)Q * k;
        if (sk != 0.0) kn.axpy(Q, sk, th, eta_q.data());
      }
      double* rs = need >= 1 ? &res_s[(size_t)i * Q] : nullptr;
      double* ss = need >= 2 ? &s_s[(size_t)i * Q] : nullptr;
      double* s3s = need >= 3 ? &s3_s[(size_t)i * Q] : nullptr;
      if (fam == BERNOULLI_LOGIT || fam == BINOMIAL_LOGIT) {
        kn.rows_logit(Q, yr, nn, eta_q.data(), L.data(), rs, ss, s3s);
      } else if (fam == POISSON_LOG) {
        kn.rows_pois(Q, yr, nn, eta_q.data(), L.data(), rs, ss, s3s);
      } else {
        rows_normal(Q, yr, sg, eta_q.data(), L.data(), rs, ss, s3s);
      }
      if (need >= 1) {
        for (int c = cs[i]; c < cs[i + 1]; ++c) {
          double* Ga = &G[(size_t)ca[c] * Q];
          const double cf = cc[c];
          const double* th = phi(ckk[c]);
          if (th) kn.axzpy(Q, cf, rs, th, Ga);
          else kn.axpy(Q, cf, rs, Ga);
        }
      }
    }
    // posterior node weights and the unit's log marginal
    const double* lwu = lw + (size_t)u * Q;
    double mx = -INFINITY;
    for (int q = 0; q < Q; ++q) {
      w[q] = lwu[q] + L[q];
      if (w[q] > mx) mx = w[q];
    }
    double sw = 0.0;
    for (int q = 0; q < Q; ++q) {
      w[q] = std::exp(w[q] - mx);
      sw += w[q];
    }
    f += mx + std::log(sw) + cst;
    for (int q = 0; q < Q; ++q) w[q] /= sw;
    if (need >= 1) {
      gb.assign(m, 0.0);
      for (int a = 0; a < m; ++a) {
        const double z = kn.dot(Q, w.data(), &G[(size_t)a * Q]);
        gb[a] = z;
        g[touched[a]] += z;
      }
    }
    if (need >= 2) {
      Hl.assign((size_t)m * m, 0.0);
      // sum_q w_q B_q with B_q = sum_r s_rq d_rq d_rq': for two terms of a row the q-sum is
      // c1 c2 sum_q w_q s_rq phi_k1(q) phi_k2(q), so each row needs only the (K + 1)^2 weighted moments
      mom.resize((size_t)K1 * K1);
      mom_ok.resize((size_t)K1 * K1);
      for (int i = 0; i < nr; ++i) {
        if (cs[i + 1] == cs[i]) continue;
        const double* ss = &s_s[(size_t)i * Q];
        kn.mul(Q, w.data(), ss, ws.data());
        std::fill(mom_ok.begin(), mom_ok.end(), 0);
        for (int c1 = cs[i]; c1 < cs[i + 1]; ++c1) {
          const int a = ca[c1], k1 = ckk[c1] + 1;
          for (int c2 = cs[i]; c2 < cs[i + 1]; ++c2) {
            const int b = ca[c2], k2 = ckk[c2] + 1;
            const int lo = std::min(k1, k2), hi = std::max(k1, k2), id = lo * K1 + hi;
            if (!mom_ok[id]) {
              const double* t1 = phi(lo - 1);
              const double* t2 = phi(hi - 1);
              double z = 0.0;
              if (!t1 && !t2) for (int q = 0; q < Q; ++q) z += ws[q];
              else if (!t1) z = kn.dot(Q, ws.data(), t2);
              else z = kn.dot3(Q, ws.data(), t1, t2);
              mom[id] = z;
              mom_ok[id] = 1;
            }
            Hl[(size_t)a * m + b] += cc[c1] * cc[c2] * mom[id];
          }
        }
      }
      // + sum_q w_q G_q G_q' - gbar gbar' (symmetric: fill the upper triangle, then mirror)
      for (int a = 0; a < m; ++a) {
        const double* Ga = &G[(size_t)a * Q];
        kn.mul(Q, w.data(), Ga, ws.data());
        for (int b = a; b < m; ++b) {
          const double z = kn.dot(Q, ws.data(), &G[(size_t)b * Q]);
          Hl[(size_t)a * m + b] += z - gb[a] * gb[b];
          if (b != a) Hl[(size_t)b * m + a] += z - gb[a] * gb[b];
        }
      }
      for (int a = 0; a < m; ++a)
        for (int b = 0; b < m; ++b) H[(size_t)touched[a] * P + touched[b]] += Hl[(size_t)a * m + b];
    }
    if (need >= 3) {
      Al.resize((size_t)m * m);
      for (int a = 0; a < m; ++a)
        for (int b = 0; b < m; ++b) Al[(size_t)a * m + b] = Ainv[touched[a] + (size_t)P * touched[b]];
      tv.assign(m, 0.0);
      v.resize(m);
      std::vector<double> Gq(m);
      int da[64];
      double dv[64];
      for (int q = 0; q < Q; ++q) {
        for (int a = 0; a < m; ++a) Gq[a] = G[(size_t)a * Q + q];
        double gAg = 0.0;
        for (int a = 0; a < m; ++a) {
          double z = 0.0;
          for (int b = 0; b < m; ++b) z += Al[(size_t)a * m + b] * Gq[b];
          v[a] = z;
          gAg += Gq[a] * z;
        }
        double trAB = 0.0;
        for (int i = 0; i < nr; ++i) {
          int nd_ = 0;
          for (int t = 0; t < T; ++t) {
            const int a = jloc[(size_t)i * T + t];
            if (a < 0) continue;
            da[nd_] = a;
            dv[nd_] = dco[(size_t)i * T + t] * (tth[t] >= 0 ? nd[q + (size_t)Q * tth[t]] : 1.0);
            ++nd_;
          }
          if (nd_ == 0) continue;
          double c = 0.0, e = 0.0;
          for (int t1 = 0; t1 < nd_; ++t1) {
            e += dv[t1] * v[da[t1]];
            for (int t2 = 0; t2 < nd_; ++t2) c += dv[t1] * dv[t2] * Al[(size_t)da[t1] * m + da[t2]];
          }
          const double s = s_s[(size_t)i * Q + q], s3 = s3_s[(size_t)i * Q + q];
          trAB += s * c;
          const double k = w[q] * (s3 * c + 2.0 * s * e);
          for (int t = 0; t < nd_; ++t) tv[da[t]] += k * dv[t];
        }
        const double xq = w[q] * (trAB + gAg);
        for (int a = 0; a < m; ++a) tv[a] += xq * (Gq[a] - gb[a]);
      }
      ag.assign(m, 0.0);
      for (int a = 0; a < m; ++a)
        for (int b = 0; b < m; ++b) ag[a] += Al[(size_t)a * m + b] * gb[b];
      for (int a = 0; a < m; ++a) {
        double z = 0.0;
        for (int b = 0; b < m; ++b) z += Hl[(size_t)a * m + b] * ag[b];
        tr[touched[a]] += tv[a] - 2.0 * z;
      }
    }
    for (int a = 0; a < m; ++a) loc[touched[a]] = -1;
  }

  const int nout = 1 + (need >= 1) + (need >= 2) + (need >= 3);
  SEXP out = PROTECT(Rf_allocVector(VECSXP, nout));
  SEXP nms = PROTECT(Rf_allocVector(STRSXP, nout));
  SET_VECTOR_ELT(out, 0, Rf_ScalarReal(f));
  SET_STRING_ELT(nms, 0, Rf_mkChar("f"));
  if (need >= 1) {
    SEXP gs = PROTECT(Rf_allocVector(REALSXP, P));
    std::copy(g.begin(), g.end(), REAL(gs));
    SET_VECTOR_ELT(out, 1, gs);
    SET_STRING_ELT(nms, 1, Rf_mkChar("g"));
    UNPROTECT(1);
  }
  if (need >= 2) {
    SEXP Hs = PROTECT(Rf_allocMatrix(REALSXP, P, P));
    double* h = REAL(Hs);
    for (int a = 0; a < P; ++a)
      for (int b = 0; b < P; ++b) h[a + (size_t)P * b] = H[(size_t)a * P + b];
    SET_VECTOR_ELT(out, 2, Hs);
    SET_STRING_ELT(nms, 2, Rf_mkChar("H"));
    UNPROTECT(1);
  }
  if (need >= 3) {
    SEXP ts = PROTECT(Rf_allocVector(REALSXP, P));
    std::copy(tr.begin(), tr.end(), REAL(ts));
    SET_VECTOR_ELT(out, 3, ts);
    SET_STRING_ELT(nms, 3, Rf_mkChar("tr"));
    UNPROTECT(1);
  }
  Rf_setAttrib(out, R_NamesSymbol, nms);
  UNPROTECT(2);
  return out;
}

// Theta-only models: eta_r(theta) = offset_r + sum_k A_rk theta_k, no psi. One pass over the rows per unit.
// st: as above (T = 0). dyn: nodes (Q x K x U), lw (Q x U), offset (n), A (n x K), sigma. U may exceed the number of
// units with rows (the rest only integrate lw).
// need: 0 = ll (per unit); 1 = also w (Q x U, posterior node weights) and the row moments go_r = sum_q w res_rq and
// gA_rk = sum_q w res_rq theta_qk, which are df/d offset_r and df/d A_rk; 2 = also gn (Q x K x U), the derivative of
// f in the node positions through the rows: w_uq sum_r res_rq A_rk.
// st$grp (optional, Bernoulli only): group of each row in the order `ord`. Rows of one group are the predictors of one
// categorical response (softmax with a reference category of predictor 0); y = 1 marks the observed one. A group of one
// row is a Bernoulli row.
SEXP lumos_linpred_theta(SEXP st, SEXP dyn, SEXP need_) {
  const int fam = Rf_asInteger(elt(st, "family")), K = Rf_asInteger(elt(st, "K")), Q = Rf_asInteger(elt(st, "Q"));
  const int need = Rf_asInteger(need_);
  SEXP off_ = elt(st, "off");
  const int U0 = Rf_length(off_) - 1;
  const int* off = INTEGER(off_);
  const R_xlen_t n = Rf_xlength(elt(st, "y"));
  const double* y = dbl(st, "y", n);
  const double* trials = dbl(st, "trials", n, true);
  const int* ord = integer(st, "ord", n);
  const R_xlen_t nlw = Rf_xlength(elt(dyn, "lw"));
  if (K < 1 || Q < 1 || nlw % Q != 0 || nlw / Q < U0) Rf_error("lumos_linpred_theta: 'lw' must be Q x U");
  const int U = (int)(nlw / Q);
  const double* lw = dbl(dyn, "lw", nlw);
  const double* nodes = dbl(dyn, "nodes", (R_xlen_t)Q * K * U);
  const double* offset = dbl(dyn, "offset", n);
  const double* A = dbl(dyn, "A", n * K);
  const double* sig = nullptr;
  bool sig_scalar = true;
  if (fam == NORMAL) {
    const R_xlen_t ns = Rf_xlength(elt(dyn, "sigma"));
    if (ns != 1 && ns != n) Rf_error("lumos_linpred_theta: 'sigma' must have length 1 or n");
    sig = dbl(dyn, "sigma", ns);
    sig_scalar = ns == 1;
  }
  const lumos_simd::Kernels& kn = lumos_simd::kernels();
  const int nout = need >= 2 ? 5 : (need >= 1 ? 4 : 1);
  const char* names[] = {"ll", "w", "go", "gA", "gn"};
  SEXP out = PROTECT(Rf_allocVector(VECSXP, nout)), nms = PROTECT(Rf_allocVector(STRSXP, nout));
  for (int i = 0; i < nout; ++i) SET_STRING_ELT(nms, i, Rf_mkChar(names[i]));
  Rf_setAttrib(out, R_NamesSymbol, nms);
  SET_VECTOR_ELT(out, 0, Rf_allocVector(REALSXP, U));
  double *ll = REAL(VECTOR_ELT(out, 0)), *wo = nullptr, *go = nullptr, *gA = nullptr, *gn = nullptr;
  if (need >= 1) {
    SET_VECTOR_ELT(out, 1, Rf_allocMatrix(REALSXP, Q, U));
    SET_VECTOR_ELT(out, 2, Rf_allocVector(REALSXP, n));
    SET_VECTOR_ELT(out, 3, Rf_allocMatrix(REALSXP, (int)n, K));
    wo = REAL(VECTOR_ELT(out, 1));
    go = REAL(VECTOR_ELT(out, 2));
    gA = REAL(VECTOR_ELT(out, 3));
  }
  if (need >= 2) {
    SET_VECTOR_ELT(out, 4, Rf_allocVector(REALSXP, (R_xlen_t)Q * K * U));
    gn = REAL(VECTOR_ELT(out, 4));
    std::fill(gn, gn + (R_xlen_t)Q * K * U, 0.0);
  }
  const int* grp = Rf_isNull(elt(st, "grp")) ? nullptr : integer(st, "grp", n);
  if (grp && fam != BERNOULLI_LOGIT) Rf_error("lumos_linpred_theta: groups need the bernoulli_logit family");
  std::vector<double> L(Q), eta(Q), w(Q), ws(Q), res, one(Q, 1.0);
  for (int u = 0; u < U; ++u) {
    const int r0 = u < U0 ? off[u] : 0, nr = u < U0 ? off[u + 1] - r0 : 0;
    const double* nd = nodes + (R_xlen_t)u * Q * K;
    std::fill(L.begin(), L.end(), 0.0);
    if (need >= 1) res.resize((size_t)nr * Q);
    double cst = 0.0;
    auto fill_eta = [&](int r, double* e) {
      std::fill(e, e + Q, offset[r]);
      for (int k = 0; k < K; ++k) {
        const double a = A[(R_xlen_t)k * n + r];
        if (a != 0.0) kn.axpy(Q, a, nd + (size_t)Q * k, e);
      }
    };
    for (int i = 0; i < nr; ++i) {
      const int r = ord[r0 + i];
      double* rs = need >= 1 ? &res[(size_t)i * Q] : nullptr;
      if (grp) {
        int G = 1;
        while (i + G < nr && grp[r0 + i + G] == grp[r0 + i]) ++G;
        if (G > 1) {
          if (eta.size() < (size_t)G * Q) eta.resize((size_t)G * Q);
          int pick = -1;
          for (int c = 0; c < G; ++c) {
            fill_eta(ord[r0 + i + c], &eta[(size_t)c * Q]);
            if (y[ord[r0 + i + c]] == 1.0) pick = c;
          }
          kn.rows_softmax(Q, G, pick, eta.data(), L.data(), rs);
          i += G - 1;
          continue;
        }
      }
      const double yr = y[r], nn = trials ? trials[r] : 1.0, sg = sig ? (sig_scalar ? sig[0] : sig[r]) : 1.0;
      cst += row_const(fam, yr, nn, sg);
      fill_eta(r, eta.data());
      if (fam == BERNOULLI_LOGIT || fam == BINOMIAL_LOGIT) {
        kn.rows_logit(Q, yr, nn, eta.data(), L.data(), rs, nullptr, nullptr);
      } else if (fam == POISSON_LOG) {
        kn.rows_pois(Q, yr, nn, eta.data(), L.data(), rs, nullptr, nullptr);
      } else {
        rows_normal(Q, yr, sg, eta.data(), L.data(), rs, nullptr, nullptr);
      }
    }
    const double* lwu = lw + (R_xlen_t)u * Q;
    double mx = -INFINITY, sw = 0.0;
    for (int q = 0; q < Q; ++q) {
      w[q] = lwu[q] + L[q];
      if (w[q] > mx) mx = w[q];
    }
    for (int q = 0; q < Q; ++q) {
      w[q] = std::exp(w[q] - mx);
      sw += w[q];
    }
    ll[u] = mx + std::log(sw) + cst;
    if (need < 1) continue;
    for (int q = 0; q < Q; ++q) w[q] /= sw;
    std::copy(w.begin(), w.end(), wo + (R_xlen_t)u * Q);
    for (int i = 0; i < nr; ++i) {
      const int r = ord[r0 + i];
      kn.mul(Q, w.data(), &res[(size_t)i * Q], ws.data());
      go[r] = kn.dot(Q, ws.data(), one.data());
      for (int k = 0; k < K; ++k) {
        gA[(R_xlen_t)k * n + r] = kn.dot(Q, ws.data(), nd + (size_t)Q * k);
        const double a = A[(R_xlen_t)k * n + r];
        if (gn && a != 0.0) kn.axpy(Q, a, ws.data(), gn + ((R_xlen_t)u * K + k) * Q);
      }
    }
  }
  UNPROTECT(2);
  return out;
}

}  // extern "C"
