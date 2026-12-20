% Please edit documentation in R/torch_ghmc.R
\name{lumos_ghmc}
\alias{lumos_ghmc}
\title{Preconditioned batched generalized HMC (GHMC) with dual-averaging or MEADS adaptation}
\usage{
lumos_ghmc(log_prob_fn = NULL, init, n_chains = 32L, n_warmup = 200L, n_samples = 200L,
  step_size = 0.5, target_accept = 0.8, n_leapfrog = 1L, adapt = c("dual_averaging", "meads"),
  n_folds = 4L, damping = 1, persistent = FALSE, precond = NULL, init_sd = 0.2, par_names = NULL, seed = 1L,
  device = NULL, val_grad_fn = NULL, trace = FALSE)
}
\arguments{
\item{log_prob_fn}{Function taking a \code{[C, D]} float64 torch tensor and returning a \code{[C]} float64 tensor of log-probabilities.}
\item{init}{Length-\code{D} numeric vector (jittered into \code{n_chains}), or \code{[C, D]} matrix/tensor.}
\item{n_chains}{Number of parallel chains.}
\item{n_warmup}{Warm-up iterations.}
\item{n_samples}{Post-warmup iterations per chain.}
\item{step_size}{Initial step size (used by \code{adapt = "dual_averaging"}).}
\item{target_accept}{Target acceptance rate for \code{adapt = "dual_averaging"} (default \code{0.8}).}
\item{n_leapfrog}{Leapfrog steps per iteration (default \code{1L}).}
\item{adapt}{\code{"dual_averaging"} (default) or \code{"meads"}.}
\item{n_folds}{Number of chain folds for \code{adapt = "meads"} (default \code{4L}; at least 2 chains per fold).}
\item{damping}{Momentum damping per unit time for \code{adapt = "dual_averaging"} (default \code{1}): the momentum is multiplied by \code{exp(-damping * step_size)} before its partial refresh.}
\item{persistent}{Logical: use Neal's (2020) persistent uniform value for the accept/reject decision, as in the MEADS paper (default \code{FALSE}: a fresh uniform value each iteration).}
\item{precond}{Optional length-\code{D} SD vector or \code{D x D} covariance matrix.}
\item{init_sd}{Jitter SD when \code{init} is a single vector.}
\item{par_names}{Optional parameter names for the summary table.}
\item{seed}{Random seed.}
\item{device}{Target torch device (\code{"cpu"} or \code{"cuda"}).}
\item{val_grad_fn}{Optional function of a \code{[C, D]} numeric matrix returning \code{list(lp, grad)}; used instead of \code{log_prob_fn}.}
\item{trace}{Logical; print periodic progress.}
}
\value{
A list of class \code{"lumos_mcmc"} with \code{draws} (\code{[n_samples, n_chains, D]}), \code{summary}, \code{accept_rate}, \code{step_size}, \code{damping}, \code{elapsed}, and \code{method} (\code{"ghmc"} or \code{"meads"}).
}
\description{
Generalized HMC (Horowitz 1991) takes one leapfrog step per iteration, as cheap as MALA, but only partly refreshes the momentum, so trajectories persist across iterations as in long-trajectory HMC; a rejection reverses the momentum. With \code{adapt = "meads"} the chains are split into folds and each fold's diagonal preconditioner, step size and damping are estimated from a neighboring fold, one fold skipping its update each iteration and the folds reshuffled every \code{n_folds} iterations (Hoffman and Sountsov 2022); after warm-up all chains use the values estimated from all chains, kept fixed. Unlike the paper, the accept/reject step uses a fresh uniform value each iteration unless \code{persistent = TRUE}. With \code{adapt = "dual_averaging"} one step size is tuned for a target acceptance rate.
}
\references{
Horowitz, A. M. (1991). A generalized guided Monte Carlo algorithm. Physics Letters B, 268, 247--252.

Neal, R. M. (2020). Non-reversibly updating a uniform [0,1] value for Metropolis accept/reject decisions. arXiv:2001.11950.

Hoffman, M. D. and Sountsov, P. (2022). Tuning-free generalized Hamiltonian Monte Carlo. AISTATS.
}
