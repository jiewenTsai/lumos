\name{lumos_layer_score}
\alias{lumos_layer_score}
\title{Score of a fitted method and of the marginal likelihood at the same parameter value}
\description{
For one data set simulated from the model at the outer parameters of \code{fit}, computes the gradient of the
objective the method uses (Laplace or collapsed variational inference on the shared layer) and the gradient of the
exact objective, at the same outer parameters. The difference, averaged over simulated data sets, is the error of
the estimating equation of the method. \code{jaba_score_check()} of the package jaba.torch does the simulation and
the averaging.
}
\usage{
lumos_layer_score(fit, data, psi0, n_draws = 200L, points_ref = NULL,
  seed = 1L, threads = 1L, module = NULL)
}
\arguments{
\item{fit}{A \code{lumos_fit} with solved embeddings, one set of grid nodes, \code{objective = "mml"} and a shared
  layer. It needs the C++ engine.}
\item{data}{Unit-level data tensors of the simulated data set, laid out as in \code{fit$data}.}
\item{psi0}{Numeric vector: the shared latent variables that generated \code{data}, in the order of
  \code{fit$par[fit$spec$psi]}.}
\item{n_draws}{Number of proposals of the reference chain.}
\item{points_ref}{Quadrature points per dimension of the reference. Default: those of the fit plus 6.}
\item{seed}{Seed of the proposals. It must differ from the seed that generated \code{data} and \code{psi0}: with the
  same seed the proposals repeat the random numbers behind \code{psi0}, and the average is biased.}
\item{threads}{Number of threads.}
\item{module}{Optional module to use in place of \code{fit$spec$module}, rebuilt for the simulated data.}
}
\details{
The exact gradient is the posterior mean, given the data, of the gradient at fixed shared latent variables. It is
estimated with an independence Metropolis-Hastings chain. The proposal is the Gaussian of the method, and the first
state is \code{psi0}. Because \code{psi0} generated the data, it is already a draw from the posterior, so the
average has no bias at any \code{n_draws}; a short chain is only noisier. The integral over the latent variables of
each unit is taken with \code{points_ref} quadrature points.
}
\value{
A list. The gradients are those of the objective (a negative log density) on the unconstrained scale:
\item{method}{the gradient of the method.}
\item{reference}{the reference average.}
\item{reference_coarse}{the reference average with the quadrature points of the fit.}
\item{start}{the gradient at \code{psi0}.}
\item{accept}{the acceptance rate of the chain.}
\item{visited}{the number of distinct states of the chain.}
}
\seealso{\code{\link{lumos_cvi}}, \code{\link{lumos_fit}}}
