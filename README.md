# torchkit

Standalone Layer 2 scientific computing and differentiable posterior package for R `torch`:
- Strict `float64` / `int64` internal primitives (`torch_internal.R`)
- Numerically guarded log-density primitives (`torch_densities.R`)
- Standalone R6 posterior objects (`jaba_laplace_normal`, `jaba_signed_mixture`, `jaba_latent_marginal`, `jaba_outer_marginal`, `jaba_posterior`) with 1-step differentiable Newton `rsample()` and 3rd-order TMC shift (`torch_post.R`).
