# lumos

**Layer 2 scientific computing primitives, numerically guarded log-densities, and differentiable R6 posterior objects for R `torch`.**

`lumos` is a standalone R package designed to bridge raw `torch` tensors and high-precision statistical inference in R. It enforces strict `float64` / `int64` numerics, propagates tensor devices cleanly across CPU/GPU/meta tensors, and provides differentiable posterior distributions suitable for variational inference, Laplace/ELGM approximations, and modular inference.

## Features

- **Strict `float64` / `int64` Scientific Primitives (`torch_internal.R`)**
  - Special functions missing or fragile in default bindings: `t_ndtr()`, `t_log_ndtr()`, `t_ndtri()`, `t_erfcx()`, `t_logit()`, `t_xlog1py()`, `t_multigammaln()`.
  - Differentiable linear algebra helpers: `t_ldl_factor()`, `t_ldl_solve()`, `t_lu_factor()`, `t_lu_solve()`.
  - Safe conversion and device-propagation helpers: `td_as_f64()`, `td_as_long()`, `td_scalar()`, `td_device_of()`.
- **Numerically Guarded Log-Densities (`torch_densities.R`)**
  - Tail-stable implementations for `td_bern_probit()`, `td_bern_cloglog()`, `td_norm_core()`, `td_norm_trunc()`, `td_norm_cens()`, `td_log_ndtr_diff_safe()`, `td_log1mexp()`, `td_pois_log()`, `td_nbinom_log()`, and row-wise multivariate normal `td_mnorm_rows()`.
- **Differentiable Tensor Bijectors (`torch_bijectors.R`)**
  - Out-of-place `float64` parameter transforms with exact log-abs-det Jacobians: `lumos_bijector_pos()`, `lumos_bijector_unit()`, `lumos_bijector_bounds()`, `lumos_bijector_ordered()`, `lumos_bijector_simplex()`, and `lumos_bijector_pd()` (log-Cholesky positive-definite matrices).
- **Gaussian Quadrature & Cubature Rules (`torch_quad_rules.R`)**
  - 1D Golub–Welsch Gauss–Hermite (`lumos_ghq_1d()`), degree-7 Stroud spherical-radial cubature (`lumos_stroud7()`), and automatic multi-D wrapper (`lumos_ghq_nd()`).
- **Standalone DSL-Free Pure-Tensor Solvers (`torch_solvers.R`)**
  - `lumos_laplace_solve()`: damped Newton mode-finding + exact autograd Hessian + Laplace log marginal likelihood returning a `lumos_laplace_normal` posterior.
  - `lumos_schur_solve()`: bipartite Schur-Arrow Laplace solver for crossed random-effects (CCREM) in `O(n_q)` autograd passes with exact dual-side marginal SDs and `lumos_laplace_normal` posteriors.
  - `lumos_gva_solve()`: whitened antithetic reparameterized Gaussian variational approximation returning a `lumos_laplace_normal` posterior.
- **Standalone Differentiable R6 Posteriors (`torch_post.R`)**
  - Primary `lumos_*` API (with backward-compatible `jaba_*` aliases):
    - `lumos_laplace_normal`: Gaussian Laplace posterior with **1-step differentiable Newton `rsample()`** and **3rd-order Tierney–Kadane / TMC skew-mean shift**.
    - `lumos_signed_mixture`: Signed/weighted mixture posterior objects.
    - `lumos_latent_marginal` and `lumos_outer_marginal`: Marginal posterior wrappers for latent and outer parameters.
    - `lumos_posterior` with standard R-style distribution helpers: `lumos_dpost()`, `lumos_ppost()`, `lumos_qpost()`, `lumos_rpost()`.

## Installation

```r
# From R-universe (recommended)
install.packages("lumos", repos = c("https://jiewentsai.r-universe.dev", "https://cloud.r-project.org"))

# Or from GitHub
# install.packages("remotes")
remotes::install_github("jiewenTsai/lumos")
```

Requires R (>= 4.4.0) and `torch (>= 0.16.0)`.

## Quick Example

```r
library(torch)
library(lumos)

# Strict float64 tail-safe probit log-density
eta <- torch_tensor(c(-12, 0, 12), dtype = torch_float64())
y   <- torch_tensor(c(0, 1, 1), dtype = torch_float64())
td_bern_probit(y, eta)

# Differentiable Laplace normal posterior
mu <- torch_tensor(c(0.5, -0.3), dtype = torch_float64())
sd <- torch_tensor(c(0.4, 0.3), dtype = torch_float64())
q  <- lumos_laplace_normal(loc = mu, scale = sd)
q$rsample(5L)
```

## Ecosystem Architecture

```text
Layer 1: jaba.ir     — Embedded DSL, Graph IR, Transforms, Static AST Lowering
Layer 2: lumos    — Strict float64 R torch Primitives, Densities & Differentiable Posteriors
Layer 3: jaba.torch  — Pure R torch Inference Engine (ELGM, Quadrature, Laplace/Schur, GVA, Cut/SMI)
```

## License

MIT (`LICENSE.md`)
