\name{lumos-outer}
\alias{lumos_outer_optimize}
\alias{lumos_bfgs}
\alias{lumos_fd_hessian_forward}
\alias{lumos_fd_hessian_central}
\alias{lumos_pd_inverse}
\alias{lumos_hess_pd}
\alias{lumos_exact_hessian}
\alias{lumos_recentre_loop}
\alias{lumos_mem_budget}
\alias{lumos_local_threads}
\alias{lumos_auto_threads}
\alias{lumos_device}
\alias{lumos_cuda_f64_available}
\title{Outer Optimisation, Hessians, Re-centring Loop, and Resource Helpers}
\description{
Pure numerical helpers for the outer (hyper)parameter layer of a fitted model. They take closures
(\code{fn(par)}, \code{gr(par)}), numeric vectors, matrices and control lists only.

\code{lumos_outer_optimize()} minimises \code{fn}: with \code{optimizer = "auto"} (the default) it uses
\code{lumos_bfgs()} when \eqn{2 \le d \le 200} and \code{\link[stats]{nlminb}} otherwise, and hands over to
\code{nlminb} from the BFGS point when BFGS does not converge or stops at an active bound.

\code{lumos_bfgs()} is inverse-Hessian BFGS with Armijo backtracking, started from a forward-difference
Hessian (or \code{B0}). With bounds, a step is cut to 95\% of the distance to the bound; when the estimate
already sits on a bound it returns \code{convergence = 2}.

\code{lumos_fd_hessian_forward()} differences an analytic gradient forward with step
\code{1e-4 * max(1, |p_j|)} (backwards when the step would cross \code{upper}) and symmetrises.

\code{lumos_fd_hessian_central()} differences the gradient centrally, choosing a step per parameter: the
start step is kept when it is below \code{se_frac} of the conditional SE \eqn{1/\sqrt{H_{kk}}}; otherwise
it is divided by 10 until the curvature changes by less than \code{rel_tol}. The result is symmetrised.

\code{lumos_pd_inverse()} takes the absolute eigenvalues of a symmetric matrix, floors them at
\code{1e-6 * max(1, max |lambda|)} and returns the inverse of the repaired matrix (not the repaired matrix).

\code{lumos_hess_pd()} tests a vector of eigenvalues: positive definite when the smallest is above
\code{tol} times the largest absolute value.

\code{lumos_exact_hessian()} differentiates the gradient of a scalar torch objective a second time and checks
\eqn{Hv} against a central difference of \code{gr} along two fixed directions, component by component. When
the check fails (relative difference above \code{tol}) or autograd fails it emits a message starting with
\code{label} and returns \code{NULL}.

\code{lumos_recentre_loop()} alternates \code{refresh(par)} (moves quadrature centres to \code{par} and returns
the centre shift) and \code{reoptimize(par, opt)} for at most \code{rounds} rounds, and stops when both the
shift and the parameter change are below \code{tol}.

\code{lumos_mem_budget()} returns a memory budget in bytes: \code{override} when given, otherwise a quarter of
the available memory (respecting the address-space limit), at least 2.5e8, and 4e9 when it cannot be read.

On macOS the libtorch of R torch lets the thread count be set only once, before any parallel work: there
\code{lumos_local_threads()} may have no effect, or the count may not be restored on exit.
\code{lumos_local_threads()} sets the torch thread count for the calling function and restores it on exit;
it does nothing when \code{n} is \code{NULL} or already in effect.
}
\usage{
lumos_outer_optimize(par, fn, gr, lower, upper, control = list())
lumos_bfgs(par, fn, gr, lower = -Inf, upper = Inf, maxit = 200L, rel_tol = 1e-12, gtol = 1e-8, B0 = NULL)
lumos_fd_hessian_forward(gr, p, g0, lower = -Inf, upper = Inf)
lumos_fd_hessian_central(gr, x, start = 1e-3, max_shrink = 8, rel_tol = 0.01, se_frac = 0.1)
lumos_pd_inverse(H)
lumos_hess_pd(ev, tol = 1e-10)
lumos_exact_hessian(eval_fn, gr, par, tol = 1e-4, label = "lumos_exact_hessian", perturb = NULL, device = NULL)
lumos_recentre_loop(opt, refresh, reoptimize, rounds, tol = 1e-5)
lumos_mem_budget(override = NULL)
lumos_local_threads(n, envir = parent.frame())
lumos_auto_threads(workload = c("default", "dense", "worker"), workers = 1L)
lumos_device(device = "auto")
lumos_cuda_f64_available()
}
\arguments{
\item{par,p,x}{Numeric parameter vector.}
\item{fn}{Objective \code{function(par)} returning a number.}
\item{gr}{Gradient \code{function(par)} returning a numeric vector.}
\item{lower,upper}{Bounds, recycled to the length of the parameter vector.}
\item{control}{List. \code{optimizer} (\code{"auto"}, \code{"qn"} or \code{"nlminb"}), \code{inv_hessian}
(starting inverse Hessian for BFGS), \code{iter.max} (also the BFGS iteration limit, default 200); the
remaining fields are passed to \code{nlminb}.}
\item{maxit,rel_tol,gtol}{BFGS iteration limit, relative function tolerance (two small decreases in a row)
and scaled gradient tolerance.}
\item{B0}{Optional starting inverse Hessian.}
\item{g0}{Gradient at \code{p}.}
\item{start,max_shrink,se_frac}{Start step (relative to \code{max(1, |x_k|)}), number of tenfold reductions,
and the fraction of the conditional SE below which the start step is kept.}
\item{H}{Symmetric matrix.}
\item{ev}{Eigenvalues.}
\item{tol}{Tolerance (see Description).}
\item{eval_fn}{\code{function(p_t)} of a float64 \code{torch_tensor} returning a scalar tensor.}
\item{label}{Prefix of the message emitted when the exact Hessian is not usable.}
\item{perturb}{Optional \code{function(H)} applied before the check (for tests).}
\item{opt}{List with at least \code{par} (an optimiser result).}
\item{refresh}{\code{function(par)} returning the centre shift.}
\item{reoptimize}{\code{function(par, opt)} returning a new optimiser result.}
\item{rounds}{Maximum number of rounds.}
\item{override}{Optional budget in bytes.}
\item{n}{Thread count, \code{"auto"}/\code{"default"}/\code{"dense"}/\code{"worker"}, or \code{NULL}.}
\item{envir}{Frame whose exit restores the thread count.}
\item{device}{Optional device (\code{"auto"}, \code{"cpu"}, \code{"cuda"}, a \code{torch_device}, or \code{NULL}).}
\item{workload}{CPU workload profile: \code{"default"} (capped at 4), \code{"dense"} (capped at 16), or \code{"worker"} (for parallel workers).}
\item{workers}{Number of parallel R workers when \code{workload = "worker"}.}
}
\value{
\code{lumos_outer_optimize()} and \code{lumos_bfgs()}: a list with \code{par}, \code{objective},
\code{convergence} (0 on success), \code{iterations}, \code{evaluations}, \code{message} and \code{optimizer};
\code{lumos_bfgs()} also returns \code{inv_hessian}.
The Hessian helpers return a symmetric matrix (\code{lumos_exact_hessian()} may return \code{NULL});
\code{lumos_pd_inverse()} returns a matrix; \code{lumos_hess_pd()} a logical;
\code{lumos_recentre_loop()} the last optimiser result with \code{recentre = list(rounds, settled)};
\code{lumos_mem_budget()} a number; \code{lumos_local_threads()} invisible \code{NULL}.
}
\keyword{optimize}
