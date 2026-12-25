\name{lumos_cvi}
\alias{lumos_cvi}
\alias{lumos_callback_psi_check}
\alias{lumos_unit_marginal_sparse_hess}
\title{Collapsed variational inference for a shared latent layer}
\description{
\code{lumos_cvi()} fits a model whose units share a latent layer \code{psi} (raters, random item effects): the
latent variables of each unit are integrated out by adaptive quadrature, \code{psi} gets a Gaussian
\eqn{N(\mu, (L L^T)^{-1})} whose precision matrix follows the graph of the model, and the outer parameters
maximize the resulting lower bound. It is \code{lumos_setup(psi_method = "cvi")} followed by \code{lumos_fit()}.
}
\usage{
lumos_cvi(spec, data = NULL, S = NULL, max_rounds = NULL, inner_maxit = NULL,
  damp = NULL, tol_p = NULL, tol_L = NULL, warm_start = NULL, se = TRUE,
  se_eps = NULL, se_side = NULL, chunk = 1000L, threads = NULL, fixed = NULL,
  callbacks = list(), seed = NULL)

lumos_callback_psi_check(S_mult = 2L, S = 16L, warn_se = 0.5, warn_f = 0.05,
  warn = TRUE)

lumos_unit_marginal_sparse_hess(fn, p, psi, nz_pattern, fixed = TRUE,
  verify = TRUE, threads = NULL)
}
\arguments{
\item{spec}{A functional model (a list with \code{lj}, \code{par}, \code{data}, \code{psi} and \code{d >= 1}) or a
  specification from \code{lumos_setup()}.}
\item{data, chunk, threads, callbacks, se}{As in \code{\link{lumos_fit}}.}
\item{S}{Number of draws for the expectation over \code{psi} (antithetic scrambled Sobol points, fixed during the
  fit). Default 16. In \code{lumos_callback_psi_check()}: the draws used when the callback is attached to a
  Laplace fit.}
\item{max_rounds}{Maximum rounds of the outer projected BFGS. Default 20. Without it, \code{lumos_fit(maxit = )}
  caps the rounds at the smaller of \code{maxit} and 20.}
\item{inner_maxit}{Maximum steps of each inner L-BFGS-B solve for the variational mean. Default 25 (the first
  solve after a Laplace warm start is capped at 15, those inside the line search at 12).}
\item{damp}{Damping of the precision update, in (0, 1]. 1 (default) replaces the precision by the average
  Hessian; a smaller value mixes it with the previous one.}
\item{tol_p}{Convergence tolerance of the outer parameters (step and projected gradient). Default 5e-4.}
\item{tol_L}{Convergence tolerance of the precision update inside one equilibration (largest change of the log
  diagonal of the Cholesky factor). Default 1e-4; the last equilibration and the standard errors use the smaller
  of this and 5e-5.}
\item{warm_start}{where the fit starts: \code{"laplace"}; \code{"coarse"}, a fit with 16 draws; \code{"cold"}, the starting
values; or \code{"auto"} (default), which is \code{"laplace"} up to 360 elements of \code{psi} and \code{"coarse"} above, or
\code{"cold"} above 1000 when the draws cannot be stacked.}

\item{se_eps, se_side}{Step and side (\code{"forward"} or \code{"central"}) of the finite differences of the
  profiled gradient that give the standard errors. Defaults 1e-4 and \code{"forward"}.}
\item{seed}{Seed of the draws.}
\item{S_mult, warn_se, warn_f, warn}{For the check: the fit is evaluated again with \code{S_mult} times the
  draws, and a warning is given when the estimates would move by more than \code{warn_se} standard errors (or,
  without standard errors, the objective by more than \code{warn_f}).}
\item{fn}{A unit-marginal function from \code{\link{lumos_unit_marginal_data}}.}
\item{p, psi}{Outer parameters and shared layer (float64 tensors).}
\item{nz_pattern}{List with \code{i} and \code{j}: the pairs of elements of \code{psi} that meet in one unit.}
\item{fixed}{For \code{lumos_cvi()}: as in \code{\link{lumos_fit}}. For \code{lumos_unit_marginal_sparse_hess()}: hold the quadrature nodes fixed (\code{TRUE}) or take the exact Hessian with moving nodes.}
\item{verify}{Check the result against three Hessian-vector products; on failure the dense Hessian is used.}
}
\details{
The settings can also be given as \code{lumos_setup(cvi = list(...))}; a name that is not a setting, or a value
out of range, is an error. \code{lumos_setup()} stores only what was given, and the defaults are filled in when
fitting.

The precision is updated by the fixed point \eqn{Q = E_q[\nabla^2_\psi f]} (Opper and Archambeau, 2009) rather
than by differentiating the sampled bound, so the reported bound is not guaranteed to increase from round to
round; convergence is judged by the projected gradient of the outer parameters. The reported value is an estimate from
\code{S} draws of \code{psi} and the quadrature of each unit, so it is not itself guaranteed to lie below the
log-likelihood.

When the graph of \code{psi} is sparse, the average Hessian is computed from Hessian-vector products with a
distance-2 colouring of the graph (Curtis, Powell and Reid, 1974), one product per colour, in place of the dense
Hessian. It is used when \code{psi} has at least 8 elements and the colouring needs at most
\code{min(q / 2, 24)} colours, and it is checked against three probe vectors at the first draw. Measured on ring
designs (each unit reads two elements of \code{psi}, 5 quadrature points, 16 draws, 1 thread), whole fits were
1.1, 2.4, 6.8 and 3.2 times faster at 30, 60, 200 and 500 elements, with identical estimates. Holding the
quadrature nodes fixed in the Hessian is checked for accuracy the first time each chunk is evaluated, as in the
dense path; where it is off by more than 1e-3 of the scale the exact Hessian is used.

The fast versions of the average Hessian (7 quadrature points for stacked draws, nodes held fixed) are compared with
the exact one at the start, when an outer parameter has moved by more than 0.5, and at the end of the fit. Each element
is compared relative to its own two diagonal elements. Where the difference could move an estimate by about 0.002
standard errors or more, the fit goes on from there with the exact Hessian, which takes longer.
\code{fit$records$cvi$hessian} has the differences found (\code{gap}) and whether the fast version was kept
(\code{cheap}).
}
\value{
\code{lumos_cvi()} returns a \code{lumos_fit}. \code{fit$records$cvi} has the draws \code{S}, the rounds, the
bound (\code{elbo}, \code{elbo_hist}), the posterior means and standard deviations of \code{psi}
(\code{psi_mean}, \code{psi_sd}) and the factor of the precision; \code{summary()} and \code{confint()} list
\code{psi} after the outer parameters. \code{lumos_unit_marginal_sparse_hess()} returns the value, the gradient
and the Hessian entries on the pattern (\code{i}, \code{j}, \code{x}), with \code{n_colors}, \code{verified} and
\code{used_cpr}.
}
\seealso{\code{\link{lumos_fit}}}
