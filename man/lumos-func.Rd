\name{lumos-func}
\alias{lumos-func}
\alias{lumos_ad_available}
\alias{lumos_torch_build}
\alias{lumos_sitrep}
\alias{print.lumos_sitrep}
\alias{lumos_grad}
\alias{lumos_grad_and_value}
\alias{lumos_vjp}
\alias{lumos_jvp}
\alias{lumos_hvp}
\alias{lumos_vmap}
\alias{lumos_with_vmap}
\alias{lumos_batched_grad}
\alias{lumos_jacrev}
\alias{lumos_jacfwd}
\alias{lumos_hessian}
\alias{lumos_unit_hessian}
\alias{lumos_unit_jacobian}
\title{Function transforms: grad, vjp, jvp, vmap, Jacobians and Hessians}
\usage{
lumos_ad_available()
lumos_torch_build()
lumos_sitrep()
lumos_grad(f, argnums = 1L, has_aux = FALSE)
lumos_grad_and_value(f, argnums = 1L, has_aux = FALSE)
lumos_vjp(f, ...)
lumos_jvp(f, primals, tangents)
lumos_hvp(f, x, v)
lumos_vmap(f, in_dims = 1L, out_dims = 1L, randomness = c("error", "same", "different"), chunk_size = NULL)
lumos_with_vmap(batch_size, f, randomness = c("error", "same", "different"))
lumos_jacrev(f, argnums = 1L)
lumos_jacfwd(f, argnums = 1L)
lumos_hessian(f, argnums = 1L)
lumos_unit_hessian(fsum, create_graph = FALSE)
lumos_unit_jacobian(fn)
lumos_batched_grad(output, input, cotangents, retain_graph = TRUE, create_graph = FALSE, fallback = TRUE)
}
\arguments{
\item{f}{A function of tensors.}
\item{argnums}{Position(s) (1-based integer scalar or vector) of the argument(s) to differentiate.}
\item{has_aux}{If \code{TRUE}, \code{f} returns \code{list(value, aux)} where \code{value} is differentiated and \code{aux} is returned unwrapped.}
\item{...}{Arguments of \code{f}.}
\item{primals, tangents}{A tensor or a list of tensors, matched in order.}
\item{x, v}{Tensors of the same shape.}
\item{in_dims}{Batched dimension of each argument (1-based or negative; \code{NA}/\code{NULL} = not batched).}
\item{out_dims}{Dimension of the result that holds the batch (1-based or negative).}
\item{randomness}{Random calls inside vmap: \code{"error"}, \code{"same"} or \code{"different"}.}
\item{chunk_size}{Optional positive integer chunk size for \code{lumos_vmap()} to bound peak memory on large batches.}
\item{batch_size}{Size of the vmap batch.}
\item{fsum}{Function of \code{X} (\code{[N, d]}) returning a scalar, the sum of independent unit terms.}
\item{create_graph}{Keep the graph of the result so that it can be differentiated again.}
\item{output, input}{A tensor and the tensor (with \code{requires_grad}) it depends on.}
\item{cotangents}{Tensor of shape \code{c(B, output$shape)}: one cotangent per row.}
\item{retain_graph}{Keep the graph of \code{output} for later backward passes.}
\item{fallback}{If the batched pass fails (an operation without a batching rule), loop over the rows instead.}
\item{fn}{Function of \code{X} returning \code{[N, m]}, row \code{i} depending on \code{X[i, ]} only.}
}
\value{
\code{lumos_grad()}, \code{lumos_vmap()}, \code{lumos_jacrev()}, \code{lumos_jacfwd()}, \code{lumos_hessian()}
and the \code{lumos_unit_*()} helpers return functions. \code{lumos_grad_and_value()} returns a function
that returns \code{list(grad, value)}; \code{lumos_jvp()} returns \code{list(value, jvp)};
\code{lumos_vjp()} returns \code{list(value, vjp_fn)}; \code{lumos_hvp()} a tensor.
A Jacobian has the output dimensions followed by the input dimensions; \code{lumos_unit_hessian()}
returns \code{[N, d, d]} and \code{lumos_unit_jacobian()} \code{[N, m, d]}.
\code{lumos_batched_grad()} is \code{autograd_grad(..., is_grads_batched = TRUE)}: one backward pass for
all rows of \code{cotangents}, returning \code{c(B, input$shape)} (row \code{b} = the vector-Jacobian product
with \code{cotangents[b, ]}; with \code{output} a gradient and one-hot rows, rows of the Hessian).

\code{lumos_ad_available()} is \code{TRUE} when the C++ engine is loaded. \code{lumos_torch_build()} is the
version of the libtorch the engine was built against (\code{""} when lumos was installed without the engine).
\code{lumos_sitrep()} returns, and prints, a list of class \code{lumos_sitrep}: \code{lumos} (version),
\code{engine} (loaded or not), \code{engine_built}, \code{reason} (why the engine is not loaded, \code{""} when it
is), \code{built_with} and \code{installed} (the versions of the R package torch and of libtorch, at build time and
now), \code{platform} and \code{torch_threads}.
}
\description{
Composable function transforms in the style of PyTorch's \code{torch.func}: \code{vmap(grad(f))},
\code{jacfwd(jacrev(f))}, \code{grad(grad(f))} and so on. libtorch has the machinery (functorch
levels, tensor wrappers, batching rules, dual tensors) and lumos adds, in compiled code, the
level management that \code{torch.func} does in Python. Autograd runs on the calling thread, where
functorch keeps its level stack. Dimensions are 1-based as everywhere in R torch.

\code{lumos_hessian()} is \code{lumos_jacfwd(lumos_jacrev(f))} and \code{lumos_hvp()} is
\code{lumos_jvp(lumos_grad(f), x, v)}, as in the \code{torch.func} documentation.
\code{lumos_unit_hessian()} and \code{lumos_unit_jacobian()} are lumos additions for functions whose
units are independent: all per-unit blocks in one batched pass; \code{vmap(hessian(f_i))} gives the
same blocks from a per-unit function.
}
\section{The C++ engine and the installed torch}{
The transforms, \code{\link{lumos_tape}()}, the operators of \code{\link{t_betainc}()} and the fast path of
\code{\link{lumos_fit}()} are one compiled library, the C++ engine. It is built when lumos is installed, against
the libtorch and the lantern library of the R package torch that is installed then, and it uses parts of both that
are not a public interface (the level stack of functorch, the forward-mode levels, the hooks that record operators,
and two functions of lantern that convert tensor handles; \file{src/lumos_shim.h} is the one place that touches
them). A library built for one version must not run against another, so lumos checks before it uses the engine:
\enumerate{
\item When lumos is installed, \file{configure} records the version of the R package torch and of its libtorch.
\item When lumos is loaded, the two are compared with what is installed. The engine is a library of its own
(\file{lumos_engine.so}) and is loaded only when both are the same. Nothing of it runs otherwise: not its code,
and not the registration of its operators in libtorch.
\item After loading, the engine checks itself against the running libtorch: that the objects it reads have the
layout it was compiled for, that a tensor handle of lantern goes in and comes back, that a recorded operator shows
its arguments and results, that a level of grad, of vmap and of forward mode can be entered and left. Then it
registers its operators. A failure of either step turns the engine off.
}
When the engine is not loaded, \code{lumos_ad_available()} is \code{FALSE}, attaching lumos prints the reason once,
\code{lumos_sitrep()} shows it, and every function that needs the engine stops with that reason. Fits still run:
\code{\link{lumos_fit}()} uses its R engine, with one warning in the session when the engine was built but does not
match the installed torch, and \code{backend = "cpp"} stops. Reinstalling lumos from source builds the engine for
the torch that is installed.

lumos is installed without the engine when no libtorch is found at install time (\code{torch::install_torch()} not
run), on Windows, and when the environment variable \code{LUMOS_NO_AD} is \code{1} at install time. \code{LUMOS_NO_AD=1}
in the environment of an R session keeps an engine that was built from being loaded in that session.

What the checks cannot see: a libtorch that reports the same version but was compiled differently (another
compiler, other options). The self check covers the layouts lumos reads, not every one. For this reason the
engine also stays off with a torch newer than the newest one lumos was tested with; \code{LUMOS_UNTESTED_TORCH=1} in the
environment turns it on anyway.
}
\section{Notes}{
Inside a transform, tensors are wrapped and cannot be printed; print after the transform returns.

Write the tensor first in arithmetic with R numbers (\code{w * 0.5}, not \code{0.5 * w}): with
the number first, R torch makes it a \code{[1]} float32 tensor, which changes the shape of a scalar
result to \code{[1]} and the type of a 0-dimensional double tensor to float32.
}
\examples{
lumos_sitrep()
if (torch::torch_is_installed() && lumos_ad_available()) {
  f <- function(x) (x^3)$sum()
  x <- torch::torch_tensor(c(1, 2, 3), dtype = torch::torch_float64())
  lumos_grad(f)(x)                                  # 3 x^2
  lumos_hessian(f)(x)                               # diag(6 x)
  X <- torch::torch_tensor(matrix(c(1, 2, 3, 4), 2), dtype = torch::torch_float64())
  lumos_vmap(lumos_grad(f))(X)                      # per-row gradients
}
}
