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

namespace {

enum Family { BERNOULLI_LOGIT = 1, BINOMIAL_LOGIT = 2, POISSON_LOG = 3, NORMAL = 4 };

// log likelihood of one row, its derivative (residual) and second derivative in eta
inline void row_ll(int fam, double y, double n, double sig, double eta, double& ll, double& res, double& s, double& s3) {
  switch (fam) {
    case BERNOULLI_LOGIT:
    case BINOMIAL_LOGIT: {
      double p, sp;  // p = logistic(eta), sp = softplus(eta) = log(1 + exp(eta))
      if (eta > 0) {
        const double e = std::exp(-eta);
        p = 1.0 / (1.0 + e);
        sp = eta + std::log1p(e);
      } else {
        const double e = std::exp(eta);
        p = e / (1.0 + e);
        sp = std::log1p(e);
      }
      ll = y * eta - n * sp;
      res = y - n * p;
      s = -n * p * (1.0 - p);
      s3 = s * (1.0 - 2.0 * p);
      break;
    }
    case POISSON_LOG: {
      const double mu = std::exp(eta);
      ll = y * eta - mu;
      res = y - mu;
      s = -mu;
      s3 = -mu;
      break;
    }
    default: {  // NORMAL, identity link, sd sig
      const double iv = 1.0 / (sig * sig), r = y - eta;
      ll = -0.5 * r * r * iv;
      res = r * iv;
      s = -iv;
      s3 = 0.0;
      break;
    }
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

  double f = 0.0;
  std::vector<double> g(need >= 1 ? P : 0, 0.0), H(need >= 2 ? (size_t)P * P : 0, 0.0), tr(need >= 3 ? P : 0, 0.0);
  std::vector<double> Al, v, tv, s3_s, ag;
  // per-unit scratch: local index of each psi touched by the unit's rows
  std::vector<int> loc(P, -1), touched;
  std::vector<double> L(Q), w(Q), G, gb, Hl, res_s, s_s;
  std::vector<int> jloc;    // local psi index of each (row, term) of the unit
  std::vector<double> dco;  // coefficient c_rt of each (row, term)
  for (int u = 0; u < U; ++u) {
    const int r0 = off[u], r1 = off[u + 1], nr = r1 - r0;
    // local psi indices of this unit
    touched.clear();
    jloc.assign((size_t)nr * T, -1);
    dco.assign((size_t)nr * T, 0.0);
    for (int i = 0; i < nr; ++i) {
      const int r = ord[r0 + i];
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
      }
    }
    const int m = (int)touched.size();
    std::fill(L.begin(), L.end(), 0.0);
    if (need >= 1) G.assign((size_t)Q * m, 0.0);
    if (need >= 2) {
      res_s.resize((size_t)nr * Q);
      s_s.resize((size_t)nr * Q);
    }
    if (need >= 3) s3_s.resize((size_t)nr * Q);
    const double* nd = nodes + (size_t)u * Q * K;  // nodes[q + Q * (k + K * u)]
    double cst = 0.0;
    for (int i = 0; i < nr; ++i) {
      const int r = ord[r0 + i];
      const double yr = y[r], nn = trials ? trials[r] : 1.0, sg = sig ? (sig_scalar ? sig[0] : sig[r]) : 1.0;
      cst += row_const(fam, yr, nn, sg);
      // eta without theta, and the psi terms without a theta factor
      double base = offset[r];
      for (int t = 0; t < T; ++t)
        if (jloc[(size_t)i * T + t] >= 0 && tth[t] < 0) base += dco[(size_t)i * T + t] * psi[tpsi[(R_xlen_t)t * n + r]];
      for (int q = 0; q < Q; ++q) {
        double eta = base;
        for (int k = 0; k < K; ++k) {
          const double th = nd[q + (size_t)Q * k];
          if (A) eta += A[(R_xlen_t)k * n + r] * th;
        }
        for (int t = 0; t < T; ++t)
          if (jloc[(size_t)i * T + t] >= 0 && tth[t] >= 0)
            eta += dco[(size_t)i * T + t] * psi[tpsi[(R_xlen_t)t * n + r]] * nd[q + (size_t)Q * tth[t]];
        double ll, res, s, s3 = 0.0;
        row_ll(fam, yr, nn, sg, eta, ll, res, s, s3);
        L[q] += ll;
        if (need >= 1) {
          double* Gq = &G[(size_t)q * m];
          for (int t = 0; t < T; ++t) {
            const int a = jloc[(size_t)i * T + t];
            if (a < 0) continue;
            const double d = dco[(size_t)i * T + t] * (tth[t] >= 0 ? nd[q + (size_t)Q * tth[t]] : 1.0);
            Gq[a] += res * d;
          }
        }
        if (need >= 2) {
          res_s[(size_t)i * Q + q] = res;
          s_s[(size_t)i * Q + q] = s;
        }
        if (need >= 3) s3_s[(size_t)i * Q + q] = s3;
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
      for (int q = 0; q < Q; ++q)
        for (int a = 0; a < m; ++a) gb[a] += w[q] * G[(size_t)q * m + a];
      for (int a = 0; a < m; ++a) g[touched[a]] += gb[a];
    }
    if (need >= 2) {
      Hl.assign((size_t)m * m, 0.0);
      // sum_q w_q B_q: B_q = sum_r s_rq d_rq d_rq' (sparse: T entries per row)
      for (int i = 0; i < nr; ++i) {
        for (int q = 0; q < Q; ++q) {
          const double ws = w[q] * s_s[(size_t)i * Q + q];
          for (int t1 = 0; t1 < T; ++t1) {
            const int a = jloc[(size_t)i * T + t1];
            if (a < 0) continue;
            const double d1 = dco[(size_t)i * T + t1] * (tth[t1] >= 0 ? nd[q + (size_t)Q * tth[t1]] : 1.0);
            for (int t2 = 0; t2 < T; ++t2) {
              const int b = jloc[(size_t)i * T + t2];
              if (b < 0) continue;
              const double d2 = dco[(size_t)i * T + t2] * (tth[t2] >= 0 ? nd[q + (size_t)Q * tth[t2]] : 1.0);
              Hl[(size_t)a * m + b] += ws * d1 * d2;
            }
          }
        }
      }
      // + sum_q w_q G_q G_q' - gbar gbar'
      for (int q = 0; q < Q; ++q) {
        const double* Gq = &G[(size_t)q * m];
        for (int a = 0; a < m; ++a) {
          const double wa = w[q] * Gq[a];
          for (int b = 0; b < m; ++b) Hl[(size_t)a * m + b] += wa * Gq[b];
        }
      }
      for (int a = 0; a < m; ++a)
        for (int b = 0; b < m; ++b) {
          Hl[(size_t)a * m + b] -= gb[a] * gb[b];
          H[(size_t)touched[a] * P + touched[b]] += Hl[(size_t)a * m + b];
        }
    }
    if (need >= 3) {
      Al.resize((size_t)m * m);
      for (int a = 0; a < m; ++a)
        for (int b = 0; b < m; ++b) Al[(size_t)a * m + b] = Ainv[touched[a] + (size_t)P * touched[b]];
      tv.assign(m, 0.0);
      v.resize(m);
      int da[64];
      double dv[64];
      if (T > 64) Rf_error("lumos_linpred: need = 3 supports at most 64 terms");
      for (int q = 0; q < Q; ++q) {
        const double* Gq = &G[(size_t)q * m];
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

}  // extern "C"
