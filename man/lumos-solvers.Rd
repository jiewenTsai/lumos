\name{lumos-solvers}
\alias{lumos_laplace_solve}
\alias{lumos_schur_solve}
\alias{lumos_gva_solve}
\title{Standalone Pure-Tensor Laplace, Schur-Arrow, and GVA Solvers}
\description{
DSL-free pure R \pkg{torch} inference solvers returning \code{lumos_laplace_normal} posterior objects:
\code{lumos_laplace_solve()} (dense damped Newton),
\code{lumos_schur_solve()} (bipartite Schur-Arrow Laplace for CCREM in O(n_q) autograd passes with dual-side marginal SDs), and
\code{lumos_gva_solve()} (whitened antithetic Gaussian variational approximation).
}
\usage{
lumos_laplace_solve(log_joint_fn, u_init, max_iter = 40L, tol = 1e-10, damping = 1e-6, device = NULL)
lumos_schur_solve(log_joint_fn, u_p_init, u_q_init, max_iter = 40L, tol = 1e-10, damping = 1e-6, device = NULL)
lumos_gva_solve(log_joint_fn, d_u, cov = c("full", "diag"), n_mc = 16L, max_iter = 300L, lr = 0.05, seed = 1L, device = NULL)
}
\arguments{
\item{log_joint_fn}{Differentiable function returning a scalar float64 \code{torch_tensor}.}
\item{u_init,u_p_init,u_q_init}{Initial values for latent blocks.}
\item{d_u}{Integer latent dimension.}
\item{cov}{Variational covariance structure (\code{"full"} or \code{"diag"}).}
\item{n_mc}{Number of whitened antithetic draws.}
\item{max_iter}{Maximum iterations.}
\item{tol}{Gradient infinity-norm tolerance.}
\item{damping}{Initial Levenberg damping.}
\item{lr}{Adam learning rate.}
\item{seed}{Random seed for fixed base draws.}
\item{device}{Optional torch device.}
}
\value{
A list containing point estimates, covariance/SDs, marginal log-likelihood or ELBO, and \code{lumos_laplace_normal} posterior object(s).
}
