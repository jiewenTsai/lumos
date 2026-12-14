\name{lumos-func}
\alias{lumos-func}
\alias{lumos_ad_available}
\alias{lumos_torch_build}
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
\section{Notes}{
lumos is compiled against the libtorch of the installed R torch; \code{lumos_ad_available()}
checks this, and lumos must be reinstalled from source (\code{install.packages("lumos", type = "source")})
after torch is upgraded or when a binary built against another torch was installed. When no libtorch
is found at install time (\code{torch::install_torch()} not run, or \code{LUMOS_NO_AD=1}), and on
Windows for now, lumos installs without the transforms and \code{lumos_ad_available()} is \code{FALSE};
the rest of lumos works as usual.

Inside a transform, tensors are wrapped and cannot be printed; print after the transform returns.

Write the tensor first in arithmetic with R numbers (\code{w * 0.5}, not \code{0.5 * w}): with
the number first, R torch makes it a \code{[1]} float32 tensor, which changes the shape of a scalar
result to \code{[1]} and the type of a 0-dimensional double tensor to float32.
}
\examples{
if (torch::torch_is_installed() && lumos_ad_available()) {
  f <- function(x) (x^3)$sum()
  x <- torch::torch_tensor(c(1, 2, 3), dtype = torch::torch_float64())
  lumos_grad(f)(x)                                  # 3 x^2
  lumos_hessian(f)(x)                               # diag(6 x)
  X <- torch::torch_tensor(matrix(c(1, 2, 3, 4), 2), dtype = torch::torch_float64())
  lumos_vmap(lumos_grad(f))(X)                      # per-row gradients
}
}
