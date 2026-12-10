\name{lumos-bijectors}
\alias{lumos_bijector_pos}
\alias{lumos_bijector_unit}
\alias{lumos_bijector_bounds}
\alias{lumos_bijector_ordered}
\alias{lumos_bijector_simplex}
\alias{lumos_bijector_pd}
\alias{t_simplex_constrain}
\alias{t_logit_constrain}
\alias{t_pd_cholesky_constrain}
\title{Differentiable Float64 Tensor Bijectors with Exact Jacobians}
\description{
Out-of-place R \pkg{torch} parameter transforms returning \code{list(x, jac)} with exact log-abs-det Jacobians.
}
\usage{
lumos_bijector_pos(th)
lumos_bijector_unit(th)
lumos_bijector_bounds(th, lower, upper)
lumos_bijector_ordered(th)
lumos_bijector_simplex(th)
lumos_bijector_pd(th, p, lt_idx = NULL, dg_idx = NULL)
}
\arguments{
\item{th}{Unconstrained float64 \code{torch_tensor}.}
\item{lower,upper}{Finite numeric bounds with \code{upper > lower}.}
\item{p}{Positive-definite matrix dimension.}
\item{lt_idx,dg_idx}{Optional lower-triangular and diagonal index vectors.}
}
\value{
A list with constrained tensor \code{x} and scalar log-abs-det Jacobian \code{jac}.
}
