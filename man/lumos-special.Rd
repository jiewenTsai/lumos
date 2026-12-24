\name{lumos-special}
\alias{lumos-special}
\alias{t_betainc}
\alias{t_betaincc}
\alias{t_stdtr}
\alias{t_gammainc}
\alias{t_gammaincc}
\alias{lumos_index_select}
\alias{lumos_gather}
\title{Special Functions and Indexing That libtorch Lacks}
\usage{
t_betainc(a, b, x)
t_betaincc(a, b, x)
t_stdtr(df, t)
t_gammainc(a, x)
t_gammaincc(a, x)
lumos_index_select(x, dim, index)
lumos_gather(x, dim, index)
}
\arguments{
\item{a, b}{Shape parameters (positive). Tensors or numbers; they broadcast with \code{x}.}
\item{x}{For \code{t_betainc()} and \code{t_betaincc()}, a value in [0, 1]; for \code{t_gammainc()}, a value >= 0; for the indexing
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
\code{t_betaincc()} its complement \eqn{1 - I_x(a, b)} (\code{pbeta(x, a, b, lower.tail = FALSE)}), computed as such
so that a small upper tail keeps its digits,
\code{t_stdtr()} the Student t distribution function (\code{pt(t, df)}), \code{t_gammainc()} and
\code{t_gammaincc()} the regularized lower and upper incomplete gamma functions (\code{pgamma(x, a)} and its upper
tail). libtorch has no incomplete beta function, and its incomplete gamma function has no gradient in \code{a};
lumos registers its own operators in libtorch (\code{lumos::betainc}, \code{lumos::betaincc},
\code{lumos::gammainc} and the operators for their derivatives), so \code{\link{lumos_tape}()} records them, and autograd and the function transforms of
lumos differentiate and batch them like built-in operators. They need the C++ engine of lumos
(\code{\link{lumos_ad_available}()}).

\code{lumos_index_select()} and \code{lumos_gather()} do what \code{torch_index_select()} and
\code{torch_gather()} do, but the index values never go back to R (R torch reads them to check and shift them).
So the index can be an input of \code{\link{lumos_tape}()}, for example data that differs from unit to unit.
}
\section{Derivatives and function transforms}{
First and second derivatives exist in every argument and every pair of arguments, in reverse mode and in forward
mode, and the operators have batching rules for \code{lumos_vmap()}.
\tabular{ll}{
\strong{Asked for} \tab \strong{Result} \cr
\code{$backward()}, \code{torch::autograd_grad()}, also with \code{create_graph = TRUE} \tab works \cr
\code{lumos_grad()}, \code{lumos_grad_and_value()}, \code{lumos_vjp()}, \code{lumos_jacrev()} \tab works \cr
\code{lumos_jvp()}, \code{lumos_jacfwd()} \tab works \cr
\code{lumos_hessian()}, \code{lumos_hvp()}, \code{grad(grad)}, \code{jacfwd(jacfwd)}, \code{jacrev(jacfwd)} \tab works \cr
\code{lumos_vmap()}, alone, around any of the above and inside \code{lumos_grad()} \tab works, in one call of the operator for the whole batch \cr
\code{lumos_unit_hessian()}, \code{lumos_batched_grad()} \tab works \cr
\code{lumos_tape()} of a function that calls them; transforms of that tape \tab works \cr
\code{lumos_tape()} of a function that itself calls \code{lumos_grad()} \tab stops with an error, as it does for every operator of torch (a tape does not record a backward pass) \cr
A third or higher derivative in \code{x} alone (in \code{t} for \code{t_stdtr()}) \tab works \cr
A third or higher derivative with one differentiation in \code{a} or \code{b} and the others in \code{x} \tab works \cr
A third or higher derivative with two or more differentiations in \code{a}, \code{b} or \code{df} \tab stops with an error \cr
A tensor that is not on the CPU, under any transform \tab stops with an error \cr
}
The error for a third derivative names the functions and the transform it was asked in, for example
"t_betainc() and t_stdtr(): a derivative of order three or more with two or more differentiations in a or b (df for
t_stdtr()) is not implemented (asked for inside a grad transform)". It is raised when that derivative is computed,
not when a graph that could give it is built, so \code{lumos_hessian()} works. The reason for the limit: the
derivatives in \code{a} and \code{b} are carried through the continued fraction as first and second order terms,
and third order terms are not written.

The derivative in \code{x} is the density, an operator of its own (\code{lumos::beta_dens},
\code{lumos::gamma_dens}) computed with the same care for large parameters as the function. At the edges of the
support and outside it the derivatives are 0, also where the density is infinite (\code{a < 1} at \code{x = 0}), so
that a chain rule with a zero factor does not give \code{NaN}.

This table was checked for each of the five functions, each argument and 21 uses of the transforms, against central
differences of \code{pbeta()}, \code{pgamma()} and \code{pt()}: of 252 combinations, 226 gave the reference and 26
stopped with an error (the 14 third derivatives in a shape parameter and the 12 tapes of a gradient). Measured on
macOS arm64 with torch 0.16.3.
}
\section{Devices}{
\code{t_betainc()}, \code{t_betaincc()}, \code{t_stdtr()}, \code{t_gammainc()} and \code{t_gammaincc()} currently
support CPU tensors only. They compute in float64 and return the common floating type of their arguments (so a float32 result is the
float64 result rounded). A tensor on any other device (MPS, CUDA, meta) stops with an error that says so and names
the argument; move it with \code{$cpu()} first. This was checked on MPS and on meta tensors. CUDA takes the same
branch in the code (the test is "not a CPU tensor") but no CUDA device was available to run it.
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
The derivatives were measured against a reference that does not use lumos or R: the integrals of the density, and
of the density times the logarithmic terms that differentiation in \code{a} and \code{b} brings, by quadrature with
40 digits (mpmath). Grid: shape parameters 0.05, 0.7, 3, 40, 1e3, 1e5, 1e7 and 1e10 (all pairs for
\code{t_betainc()}), \code{x} at the quantiles of probability 1e-5, 0.02, 0.4, 0.9 and 1 - 1e-4; 301 points for
\code{t_betainc()}, 40 for the gamma functions. Largest relative error of one derivative:
\itemize{
\item First derivatives of \code{t_betainc()}: 1.59e-13 in \code{a}, 1.56e-13 in \code{b}, 6.54e-14 in \code{x}.
Of \code{t_gammainc()}: 7.90e-14 in \code{a}, 3.55e-15 in \code{x}.
\item Second derivatives of \code{t_betainc()} with all shapes below 1e5: 2.37e-11 or better. With shapes up to
1e10: 7.28e-11 for the three in \code{a} and \code{b}, 7.35e-12 for the one in \code{x}, and up to 3.23e-4 for the
two mixed ones in a shape and \code{x}. The largest are at the corners of the grid, where one shape is 1e10, the
other is below 10 and \code{x} is within 1e-11 of 0 or 1; they come from a difference of two digamma values.
\item Second derivatives of \code{t_gammainc()}: 1.37e-13 or better for shapes below 1e5, 5.68e-10 up to 1e10.
\item \code{lumos_jvp()}, \code{lumos_hessian()}, \code{jacrev(grad)}, \code{jacfwd(jacfwd)} and the same under
\code{lumos_vmap()} gave the same numbers as reverse mode on this grid (largest difference 0).
}
\code{t_betaincc()} against \code{pbeta(lower.tail = FALSE)} at 17021 random points (shapes from 1e-3 to 1e10,
values from 1.55e-202 to 1): the largest relative error is 2.28e-13 where the condition number is below 450, and
elsewhere at most 9.11 times the condition number times 1.1e-16.

\code{t_stdtr()} is built from \code{t_betainc()} and \code{t_betaincc()}. Against \code{pt()} on a grid of 1809
points (\code{df} from 0.32 to 1e6, \code{t} from -100 to 100) the largest relative error is 1.68e-13, the lower
tail included (\code{t_stdtr(1000, -30)} is 7.69e-142). For a small upper tail use \code{t_stdtr(df, -t)}:
\code{1 - t_stdtr(df, t)} loses the digits of a result below 1e-16, as any such difference does.
}
\examples{
\dontrun{
t_betainc(2, 3, 0.4)            # pbeta(0.4, 2, 3)
t_betaincc(2, 3, 0.4)           # pbeta(0.4, 2, 3, lower.tail = FALSE)
t_stdtr(5, c(-1, 0, 2))         # pt(c(-1, 0, 2), 5)
a <- torch::torch_tensor(2.5, dtype = torch::torch_float64(), requires_grad = TRUE)
t_gammainc(a, 1)$backward(); a$grad
# gradient and Hessian in (a, b, x), and per-row gradients of a batch
f <- function(v) t_betainc(v[1], v[2], v[3])
v <- torch::torch_tensor(c(2.5, 3.5, 0.3), dtype = torch::torch_float64())
lumos_grad(f)(v)
lumos_hessian(f)(v)
V <- torch::torch_tensor(rbind(c(2.5, 3.5, 0.3), c(0.7, 40, 0.01)), dtype = torch::torch_float64())
lumos_vmap(lumos_grad(f))(V)
x <- torch::torch_tensor(c(10, 20, 30), dtype = torch::torch_float64())
lumos_index_select(x, 1L, c(3L, 1L))
}
}
