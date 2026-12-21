\name{lumos-special}
\alias{lumos-special}
\alias{t_betainc}
\alias{t_stdtr}
\alias{t_gammainc}
\alias{t_gammaincc}
\alias{lumos_index_select}
\alias{lumos_gather}
\title{Special Functions and Indexing That libtorch Lacks}
\usage{
t_betainc(a, b, x)
t_stdtr(df, t)
t_gammainc(a, x)
t_gammaincc(a, x)
lumos_index_select(x, dim, index)
lumos_gather(x, dim, index)
}
\arguments{
\item{a, b}{Shape parameters (positive). Tensors or numbers; they broadcast with \code{x}.}
\item{x}{For \code{t_betainc()}, a value in [0, 1]; for \code{t_gammainc()}, a value >= 0; for the indexing
functions, the tensor to read from.}
\item{df}{Degrees of freedom (positive).}
\item{t}{Quantile.}
\item{dim}{Dimension to index, counted from 1 as in R torch.}
\item{index}{Integer tensor (or vector) of positions counted from 1.}
}
\value{A tensor. The special functions return float64 when their inputs are not floating tensors.}
\description{
\code{t_betainc()} is the regularized incomplete beta function \eqn{I_x(a, b)} (\code{pbeta(x, a, b)}),
\code{t_stdtr()} the Student t distribution function (\code{pt(t, df)}), \code{t_gammainc()} and
\code{t_gammaincc()} the regularized lower and upper incomplete gamma functions (\code{pgamma(x, a)} and its upper
tail). All have gradients in every argument. libtorch has no incomplete beta function, and its incomplete gamma
function has no gradient in \code{a}; lumos registers \code{lumos::betainc} and \code{lumos::gammainc} as libtorch
operators, so \code{\link{lumos_tape}()} records them and autograd differentiates them like built-in operators.
The gradient in \code{x} (and in \code{t}) is built from libtorch operators and can be differentiated again. The
gradients in \code{a}, \code{b} and \code{df} come from forward-mode derivatives of the same continued fraction or
series; a second derivative in these arguments stops with an error instead of returning zeros.

\code{lumos_index_select()} and \code{lumos_gather()} do what \code{torch_index_select()} and
\code{torch_gather()} do, but the index values never go back to R (R torch reads them to check and shift them).
So the index can be an input of \code{\link{lumos_tape}()}, for example data that differs from unit to unit.
}
\examples{
\dontrun{
t_betainc(2, 3, 0.4)            # pbeta(0.4, 2, 3)
t_stdtr(5, c(-1, 0, 2))         # pt(c(-1, 0, 2), 5)
a <- torch::torch_tensor(2.5, dtype = torch::torch_float64(), requires_grad = TRUE)
t_gammainc(a, 1)$backward(); a$grad
x <- torch::torch_tensor(c(10, 20, 30), dtype = torch::torch_float64())
lumos_index_select(x, 1L, c(3L, 1L))
}
}
