\name{lumos-quadrature}
\alias{lumos_ghq_1d}
\alias{lumos_stroud7}
\alias{lumos_ghq_nd}
\alias{lumos_sobol}
\title{Gaussian Quadrature and Stroud-7 Cubature Rules}
\description{
1D Golub-Welsch Gauss-Hermite quadrature, strictly positive-weight degree-7 Stroud cubature (d in 3..6), and multi-D wrapper.
}
\usage{
lumos_ghq_1d(points = 11L, as_tensor = FALSE, device = NULL)
lumos_stroud7(d, as_tensor = FALSE, device = NULL)
lumos_ghq_nd(d, points = 7L, rule = c("auto", "tensor", "stroud7"), as_tensor = FALSE, device = NULL)
lumos_sobol(n, d, scramble = TRUE, seed = 0L)
}
\arguments{
\item{points}{Number of 1D quadrature nodes.}
\item{d}{Dimension.}
\item{rule}{Quadrature rule (\code{"auto"}, \code{"tensor"}, or \code{"stroud7"}).}
\item{as_tensor}{Logical; return float64 \code{torch_tensor}s if \code{TRUE}.}
\item{device}{Optional torch device.}
\item{n}{Number of Sobol points; a power of 2 keeps the balance of the sequence.}
\item{scramble}{Logical; Owen (nested uniform) scrambling. \code{FALSE} returns the plain sequence, whose first point is 0.}
\item{seed}{Integer seed of the scramble. The R random number generator is neither read nor changed.}
}
\value{
A list containing \code{nodes}, \code{weights}, and \code{log_weights}. \code{lumos_sobol()} returns an \code{n} x
\code{d} matrix of points in the unit cube (Joe and Kuo, 2008, direction numbers, \code{d} up to 64).
}
