\name{lumos-quadrature}
\alias{lumos_ghq_1d}
\alias{lumos_ghq_nd}
\alias{lumos_sobol}
\alias{lumos_halton}
\title{Gaussian Quadrature Rules and Sobol Points}
\description{
1D Golub-Welsch Gauss-Hermite quadrature, its tensor-product multi-D wrapper, scrambled Sobol points, and Halton points.
}
\usage{
lumos_ghq_1d(points = 11L, as_tensor = FALSE, device = NULL)
lumos_ghq_nd(d, points = 7L, rule = c("auto", "tensor"), as_tensor = FALSE, device = NULL)
lumos_sobol(n, d, scramble = TRUE, seed = 0L)
lumos_halton(n, d)
}
\arguments{
\item{points}{Number of 1D quadrature nodes.}
\item{d}{Dimension.}
\item{rule}{Quadrature rule (\code{"tensor"}; \code{"auto"} is an alias).}
\item{as_tensor}{Logical; return float64 \code{torch_tensor}s if \code{TRUE}.}
\item{device}{Optional torch device.}
\item{n}{Number of points; for Sobol, a power of 2 keeps the balance of the sequence.}
\item{scramble}{Logical; Owen (nested uniform) scrambling. \code{FALSE} returns the plain sequence, whose first point is 0.}
\item{seed}{Integer seed of the scramble. The R random number generator is neither read nor changed.}
}
\value{
A list containing \code{nodes}, \code{weights}, and \code{log_weights}. \code{lumos_sobol()} returns an \code{n} x
\code{d} matrix of points in the unit cube (Joe and Kuo, 2008, direction numbers, \code{d} up to 64).
\code{lumos_halton()} returns the \code{n} x \code{d} matrix of Halton points 1 to \code{n} (radical inverse in the
first \code{d} primes, any \code{d}), not randomized.
}
