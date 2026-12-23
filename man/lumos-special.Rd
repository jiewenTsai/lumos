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
\value{A tensor. The special functions return float64 when their inputs are not floating tensors. An element whose
continued fraction did not converge is \code{NaN}, with a warning that names the first such element; the
unconverged value is never returned. (When the element is computed inside torch's own backward pass, the warning
comes with the next call of a lumos function.)}
\description{
\code{t_betainc()} is the regularized incomplete beta function \eqn{I_x(a, b)} (\code{pbeta(x, a, b)}),
\code{t_stdtr()} the Student t distribution function (\code{pt(t, df)}), \code{t_gammainc()} and
\code{t_gammaincc()} the regularized lower and upper incomplete gamma functions (\code{pgamma(x, a)} and its upper
tail). All have gradients in every argument. libtorch has no incomplete beta function, and its incomplete gamma
function has no gradient in \code{a}; lumos registers \code{lumos::betainc} and \code{lumos::gammainc} as libtorch
operators, so \code{\link{lumos_tape}()} records them and autograd differentiates them like built-in operators.
The gradient in \code{x} (and in \code{t}) is built from libtorch operators and can be differentiated again. The
gradients in \code{a}, \code{b} and \code{df} come from forward-mode derivatives of the same continued fraction;
a second derivative in these arguments stops with an error instead of returning zeros.

\code{lumos_index_select()} and \code{lumos_gather()} do what \code{torch_index_select()} and
\code{torch_gather()} do, but the index values never go back to R (R torch reads them to check and shift them).
So the index can be an input of \code{\link{lumos_tape}()}, for example data that differs from unit to unit.
}
\section{Devices}{
\code{t_betainc()}, \code{t_stdtr()}, \code{t_gammainc()} and \code{t_gammaincc()} currently support CPU tensors
only. They compute in float64 and return the common floating type of their arguments (so a float32 result is the
float64 result rounded). A tensor on any other device (MPS, CUDA, meta) stops with an error that says so and names
the argument; move it with \code{$cpu()} first. This was checked on MPS and on meta tensors; CUDA was not
available to test.
}
\section{Accuracy}{
Measured against \code{pbeta()} and \code{pgamma()} of R 4.5 on a grid: shape parameters
\eqn{10^{-3}, 10^{-2.5}, \ldots, 10^{10}} (all pairs for \code{t_betainc()}), \code{x} at the quantiles of
probability \eqn{10^{-200}} to \eqn{1 - 10^{-10}} and at fixed values (12711 points for \code{t_betainc()}, 655
for the gamma functions).
\itemize{
\item Where the function is well conditioned in \code{x} (condition number \eqn{x f(x) / F(x)} below 450), the
largest relative error is 3.2e-13 for \code{t_betainc()}, 3.9e-13 for \code{t_gammainc()} and 2.9e-13 for
\code{t_gammaincc()}, with no trend in the size of the parameters.
\item In the far tails of large parameters the result changes by more than that when \code{x} changes in its last
digit, so no double-precision value can be closer than the condition number times 1.1e-16. There the difference from
R is at most 2.3 times that bound (the largest is 7e-11, at \code{a = 1e10}, \code{b = 3e9}, probability 1e-200).
\item No \code{NaN} on the grid, nor for parameters up to 1e15. Parameters above 1e15 were not measured.
\item Gradients in \code{a} and \code{b} agree with central differences of \code{pbeta(log.p = TRUE)} and
\code{pgamma(log.p = TRUE)} to 3.4e-7 or better on the same grid, which is the accuracy of the differences.
}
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
