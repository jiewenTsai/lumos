# lumos

**Layer 2 scientific computing primitives, numerically guarded log-densities, bijectors, quadrature, function transforms, the unit-marginal engine, and batched MCMC for R `torch`.**

`lumos` is a standalone R package designed to bridge raw `torch` tensors and high-precision statistical inference in R. Its densities, bijectors and engines work in `float64` / `int64`, it is tested on CPU tensors only, and it provides the tensor building blocks that `jaba.torch` compiles hierarchical models into.

Status: under development. The interface may still change, the package is not on CRAN, and there is no paper describing it yet.

## Features

- **Scientific Primitives (`torch_internal.R`)**
  - Special functions missing or fragile in default bindings: `t_ndtr()`, `t_log_ndtr()`, `t_ndtri()`, `t_erfcx()`, `t_logit()`, `t_xlog1py()`, `t_multigammaln()`.
  - Linear algebra helpers: `t_lu_factor()` and `t_lu_solve()` (differentiable), `t_ldl_factor()` and `t_ldl_solve()` (values only: libtorch has no derivative for the LDL solve).
  - The `t_*()` special functions call the libtorch function and keep the dtype of their input (a `float32` tensor gives `float32`). The `td_*()` densities and the bijectors convert to `float64`.
  - `t_betainc()`, `t_gammainc()`, `t_gammaincc()` and `t_stdtr()` are lumos' own operators (libtorch has no incomplete beta, and no gradient in the shape of the incomplete gamma). They work on CPU tensors only and stop with an error for MPS, CUDA or meta tensors. `?t_betainc` gives the measured accuracy.
  - `lumos_tape()` records a function of tensors and replays it in C++. Like any trace it keeps the control flow of the recording run; `?lumos_tape` lists what stops a recording and what the tape cannot see.
  - Safe conversion and device-propagation helpers: `td_as_f64()`, `td_as_long()`, `td_scalar()`, `td_device_of()`.
- **Numerically Guarded Log-Densities (`torch_densities.R`)**
  - Tail-stable implementations for `td_bern_probit()`, `td_bern_cloglog()`, `td_norm_core()`, `td_norm_trunc()`, `td_norm_cens()`, `td_log_ndtr_diff_safe()`, `td_log1mexp()`, `td_pois_log()`, `td_nbinom_log()`, and row-wise multivariate normal `td_mnorm_rows()`.
- **Differentiable Tensor Bijectors (`torch_bijectors.R`)**
  - Out-of-place `float64` parameter transforms with exact log-abs-det Jacobians: `lumos_bijector_pos()`, `lumos_bijector_unit()`, `lumos_bijector_bounds()`, `lumos_bijector_ordered()`, `lumos_bijector_simplex()`, and `lumos_bijector_pd()` (log-Cholesky positive-definite matrices).
- **Gaussian Quadrature & Cubature Rules (`torch_quad_rules.R`)**
  - 1D Golub–Welsch Gauss–Hermite (`lumos_ghq_1d()`), tensor-product multi-D wrapper (`lumos_ghq_nd()`), and scrambled Sobol points (`lumos_sobol()`).
- **Unit-marginal estimation (`um_*.R`, new in 0.7.0)**
  - The estimation engines that used to live in jaba.torch (`advb_*`): `lumos_nodes()`, `lumos_um_engine()`, `lumos_optimize()`, `lumos_setup()` + `lumos_fit()`, `lumos_draws()`, `lumos_report()`, `lumos_weak()`, `lumos_profile()`, `lumos_units()` and the `lumos_callback_*()` hooks. They take a functional model (a list with `par`, `lj`, optional `prior`, `data`, `transform = list(to_natural, to_unconstrained, names, kinds)`) and do not depend on any model language. See `?lumos_fit`. Without the function transforms (`lumos_ad_available() == FALSE`) the pure-R engine is used. Unit posteriors (`units = TRUE`) and unit-level SIR draws run in the C++ engine (`unit_post`, `unit_sir` modes of `lumos_unit_marginal_data()`), on several threads.
- **Density and link tables (0.6.5)**: `lumos_lpdf()`, `lumos_links()`.
- **Archived in 0.6.4**
  - The R6 posterior objects (`lumos_laplace_normal()` and relatives, `torch_post.R`), their deprecated `jaba_*` aliases, the standalone solvers (`lumos_laplace_solve()`, `lumos_schur_solve()`, `lumos_gva_solve()`), the Stroud-7 cubature and the `lumos_linpred*()` SIMD kernels had no callers and moved to the `jaba.torch-legacy` archive (`archive_20261220/`).

## Installation

Install from source, with libtorch already in place. The C++ engine is compiled against the libtorch that R `torch` downloaded, so it has to be there when lumos is built:

```r
install.packages("torch")
torch::install_torch()
# install.packages("remotes")
remotes::install_github("jiewenTsai/lumos")
```

Requires R (>= 4.4.0), `torch (>= 0.16.0)` and a C++17 compiler. Tested with R torch 0.16.3 (libtorch 2.7.1) on macOS arm64.

When libtorch is not found at build time, and on Windows, lumos is built without the C++ engine and runs on its R engine, which is several times slower (about 4 times for a 2PL with 20000 persons and 20 items in one comparison). A binary package built on another machine is in the same position. `fit$backend` says which engine a fit used.

## Checking lumos against PyTorch

`inst/pytorch-reference/` holds a 45-line PyTorch (`torch.func`) program for the objective of the unit-marginal engine, the R script that writes the data for it, and the recorded results: for a 2PL with 2000 persons and 20 items the two programs give 24424.0948795191 at the same parameters (difference -7.3e-12). A test compares lumos with that number.

## Environment variables

None of these is needed in normal use. They are read by the C++ and R engines, and fits for analysis should not set them.

| Variable | Effect |
|---|---|
| `LUMOS_NO_AD` (at install time) | Builds lumos without the C++ engine and the function transforms |
| `LUMOS_UM_TIME`, `LUMOS_UM_ROWS_INFO`, `LUMOS_UM_ROWS_FULLCHECK`, `LUMOS_UM_CUTINFO`, `LUMOS_UM_CUTOPS`, `LUMOS_DEBUG_MEM` | Print timings, the choice of Hessian path, the difference between the row-by-row Hessian and the full one, the recorded operations, or memory use. They do not change a result |
| `LUMOS_NO_HOIST`, `LUMOS_UM_NO_RED`, `LUMOS_UM_NO_SLOT_COLOUR`, `LUMOS_NO_COLOUR`, `LUMOS_CVI_NO_CPR` | Turn off one optimisation each (hoisting of constants, the reduced row Hessian, the coloured Hessians, the compressed Hessian of CVI) and take the plain, slower path. They exist to time the two paths against each other and to isolate a bug |

## Quick Example

```r
library(torch)
library(lumos)

# Strict float64 tail-safe probit log-density
eta <- torch_tensor(c(-12, 0, 12), dtype = torch_float64())
y   <- torch_tensor(c(0, 1, 1), dtype = torch_float64())
td_bern_probit(y, eta)

# Positive bijector with its exact log-abs-det Jacobian
b <- lumos_bijector_pos(c(-1, 0, 1))
b$x    # exp(theta)
b$jac  # sum(theta)
```

## Related packages

lumos does not know the model language. jaba.torch compiles a model into lumos functions.

| Package | What it does |
|---|---|
| jaba.ir | The model language `jaba_model()`, the graph intermediate representation, the transforms and the declaration-level graph plan. Every other package reads it |
| jaba.rtmb | The RTMB engine: each unknown gets its own integration method (quadrature, grid, sum, Laplace); the outer layer is fitted by ML, ELGM or MCMC |
| jaba.torch | The R torch engine. Writes a model as a lumos functional model: MML, MAP, Laplace, variational inference and sampling |
| lumos | This package. Float64 torch primitives, bijectors, quadrature and batched engines under jaba.torch |
| jaba | Conditional updates planned from the graph: Gibbs sampling and ECM, with a C++ core |
| jaba.code | Writes a jaba model's sampler or ECM as plain R code; the message graph and the rules can be edited |
| libjaba | Header-only C++ core (Polya-Gamma, truncated normal, ordinal responses, elementary symmetric functions) that jaba links to |

## License

lumos is free software under the GNU General Public License, version 3 or later (GPL (>= 3)); see [LICENSE.md](LICENSE.md). Copyright (C) 2026 Jie-Wen Tsai.

lumos calls, but does not include, torch and LibTorch (BSD-style licences).

lumos includes two pieces by other authors, both under licences that allow it. Their notices are in [inst/COPYRIGHTS](inst/COPYRIGHTS).

- JSON for Modern C++ 3.11.2 by Niels Lohmann (MIT), unchanged, in `src/vendor/nlohmann/`.
- The Sobol direction numbers of Joe and Kuo (2008) (BSD-style), the table in `src/lumos_sobol.cpp`.
