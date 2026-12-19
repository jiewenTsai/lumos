\name{lumos-mcmc}
\alias{lumos_batched_mala}
\alias{lumos_chees_hmc}
\alias{print.lumos_mcmc}
\title{Preconditioned Batched Gradient-Based MCMC in float64 Torch}
\description{
Synchronous multi-chain gradient-based Markov chain Monte Carlo samplers in strict
\code{float64} R \code{torch}:
\itemize{
  \item \code{lumos_batched_mala()}: Preconditioned Batched Metropolis-Adjusted Langevin Algorithm (MALA, \eqn{L = 1}) with Hoffman--Gelman dual-averaging step-size adaptation and diagonal or full-covariance preconditioning.
  \item \code{lumos_chees_hmc()}: Preconditioned Batched ChEES-HMC (Hoffman et al., 2021) with automatic trajectory-length adaptation across parallel chains.
}
All \code{n_chains} chains evolve synchronously as a \code{[n_chains, D]} \code{float64} tensor with zero per-chain control-flow branching, running on multi-threaded CPU or CUDA \code{float64}, and accept either a pure-\code{torch} \code{log_prob_fn} or an external \code{val_grad_fn} callback.
}
\usage{
lumos_batched_mala(
  log_prob_fn = NULL,
  init,
  n_chains = 32L,
  n_warmup = 200L,
  n_samples = 200L,
  step_size = 0.1,
  target_accept = 0.574,
  precond = NULL,
  adapt_mass = TRUE,
  init_sd = 0.2,
  par_names = NULL,
  seed = 1L,
  device = NULL,
  val_grad_fn = NULL,
  trace = FALSE
)

lumos_chees_hmc(
  log_prob_fn = NULL,
  init,
  n_chains = 32L,
  n_warmup = 300L,
  n_samples = 200L,
  step_size = 0.05,
  num_leapfrog = 8L,
  max_leapfrog = 32L,
  target_accept = 0.65,
  jitter = TRUE,
  precond = NULL,
  adapt_mass = TRUE,
  init_sd = 0.2,
  par_names = NULL,
  seed = 1L,
  device = NULL,
  val_grad_fn = NULL,
  trace = FALSE
)
}
\arguments{
  \item{log_prob_fn}{Optional function taking a \code{[C, D]} \code{float64} \code{torch} tensor and returning a \code{[C]} \code{float64} tensor of log-probabilities.}
  \item{init}{Length-\code{D} numeric vector (jittered into \code{n_chains} chains using \code{init_sd}), or a \code{[C, D]} numeric matrix / \code{torch} tensor.}
  \item{n_chains}{Integer; number of synchronous parallel chains.}
  \item{n_warmup}{Integer; warm-up iterations for step-size, mass, and (for ChEES-HMC) trajectory-length adaptation.}
  \item{n_samples}{Integer; post-warmup sampling iterations retained per chain.}
  \item{step_size}{Initial Langevin / leapfrog step size.}
  \item{num_leapfrog}{Initial number of leapfrog steps per proposal (\code{lumos_chees_hmc()} only).}
  \item{max_leapfrog}{Maximum allowed leapfrog steps (\code{lumos_chees_hmc()} only).}
  \item{target_accept}{Target Metropolis acceptance probability (\code{0.574} for MALA; \code{0.65} for ChEES-HMC).}
  \item{jitter}{Logical; uniformly jitter leapfrog step count in \code{[ceiling(L/2), L]} to prevent resonance (\code{lumos_chees_hmc()} only).}
  \item{precond}{Optional length-\code{D} standard-deviation vector or \code{D x D} covariance matrix (e.g. inverse MAP Hessian \eqn{H^{-1}}) used to whiten the target geometry.}
  \item{adapt_mass}{Logical; if \code{TRUE} and \code{precond} is \code{NULL}, estimate diagonal scale from cross-chain standard deviations during warm-up.}
  \item{init_sd}{Standard deviation of initial Gaussian jitter when \code{init} is a 1D vector (in whitened coordinates when note: applied in parameter coordinates if \code{init} is 1D).}
  \item{par_names}{Optional character vector of parameter names.}
  \item{seed}{Integer random seed.}
  \item{device}{Target \code{torch} device (\code{"cpu"} or \code{"cuda"}). Defaults to \code{"cpu"}.}
  \item{val_grad_fn}{Optional R callback taking a \code{C x D} numeric matrix and returning \code{list(lp = numeric(C), grad = matrix(C, D))}, used when wrapping external R/C++/\code{MakeADFun}-style objectives.}
  \item{trace}{Logical; emit progress messages every 50 iterations.}
}
\value{
An object of class \code{"lumos_mcmc"} containing \code{draws} (numeric array \code{[n_samples, n_chains, D]}), \code{summary} (data frame with \code{param}, \code{mean}, \code{sd}, \code{q025}, \code{q50}, \code{q975}, split-\code{rhat}, and bulk \code{ess}), \code{accept_rate}, \code{step_size}, \code{elapsed}, \code{n_chains}, \code{n_samples}, and \code{method}.
}
\keyword{internal}
