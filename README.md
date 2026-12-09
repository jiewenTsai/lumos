# torchkit

**Layer 2 scientific computing primitives, numerically guarded log-densities, and differentiable R6 posterior objects for R `torch`.**

`torchkit` is a standalone R package designed to bridge raw `torch` tensors and high-precision statistical inference in R. It enforces strict `float64` / `int64` numerics, propagates tensor devices cleanly across CPU/GPU/meta tensors, and provides differentiable posterior distributions suitable for variational inference, Laplace/ELGM approximations, and modular inference.

## Features

- **Strict `float64` / `int64` Scientific Primitives (`torch_internal.R`)**
  - Special functions missing or fragile in default bindings: `t_ndtr()`, `t_log_ndtr()`, `t_ndtri()`, `t_erfcx()`, `t_logit()`, `t_xlog1py()`, `t_multigammaln()`.
  - Differentiable linear algebra helpers: `t_ldl_factor()`, `t_ldl_solve()`, `t_lu_factor()`, `t_lu_solve()`.
  - Safe conversion and device-propagation helpers: `td_as_f64()`, `td_as_long()`, `td_scalar()`, `td_device_of()`.
- **Numerically Guarded Log-Densities (`torch_densities.R`)**
  - Tail-stable implementations for `td_bern_probit()`, `td_bern_cloglog()`, `td_norm_core()`, `td_norm_trunc()`, `td_norm_cens()`, `td_log_ndtr_diff_safe()`, `td_log1mexp()`, `td_pois_log()`, `td_nbinom_log()`, and row-wise multivariate normal `td_mnorm_rows()`.
- **Standalone Differentiable R6 Posteriors (`torch_post.R`)**
  - Primary `tk_*` API (with backward-compatible `jaba_*` aliases):
    - `tk_laplace_normal`: Gaussian Laplace posterior with **1-step differentiable Newton `rsample()`** and **3rd-order Tierney–Kadane / TMC skew-mean shift**.
    - `tk_signed_mixture`: Signed/weighted mixture posterior objects.
    - `tk_latent_marginal` and `tk_outer_marginal`: Marginal posterior wrappers for latent and outer parameters.
    - `tk_posterior` with standard R-style distribution helpers: `tk_dpost()`, `tk_ppost()`, `tk_qpost()`, `tk_rpost()`.

## Installation

```r
# install.packages("remotes")
remotes::install_github("jiewenTsai/torchkit")
```

Requires R (>= 4.4.0) and `torch (>= 0.16.0)`.

## Quick Example

```r
library(torch)
library(torchkit)

# Strict float64 tail-safe probit log-density
eta <- torch_tensor(c(-12, 0, 12), dtype = torch_float64())
y   <- torch_tensor(c(0, 1, 1), dtype = torch_float64())
td_bern_probit(y, eta)

# Differentiable Laplace normal posterior
mu <- torch_tensor(c(0.5, -0.3), dtype = torch_float64())
L  <- torch_tensor(matrix(c(0.4, 0.0, 0.1, 0.3), 2, 2), dtype = torch_float64())
q  <- tk_laplace_normal$new(loc = mu, scale_tril = L)
q$rsample(5L)
```

## Ecosystem Architecture

```text
Layer 1: jaba.ir     — Embedded DSL, Graph IR, Transforms, Static AST Lowering
Layer 2: torchkit    — Strict float64 R torch Primitives, Densities & Differentiable Posteriors
Layer 3: jaba.torch  — Pure R torch Inference Engine (ELGM, Quadrature, Laplace/Schur, GVA, Cut/SMI)
```

## License

MIT (`LICENSE.md`)
