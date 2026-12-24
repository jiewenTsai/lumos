\name{lumos_tensor}
\alias{lumos_tensor}
\title{Make a Tensor from R Data That Owns Its Memory}
\usage{
lumos_tensor(data, dtype = NULL, device = NULL, requires_grad = FALSE)
}
\arguments{
\item{data}{An R vector, matrix or array.}

\item{dtype}{A torch dtype. \code{NULL}: float64 for doubles, the default of \code{torch::torch_tensor()} for
everything else (integers become long).}

\item{device}{A torch device, or \code{NULL} for the CPU.}

\item{requires_grad}{Whether the tensor records operations for differentiation.}
}
\value{
A tensor with a copy of \code{data}.
}
\description{
Use this instead of \code{torch::torch_tensor()} for tensors that are passed to lumos.
}
\details{
With R torch 0.16.3 (the version lumos is tested with), \code{torch::torch_tensor()} of a matrix or array with a single column or row (n x 1, 1 x n,
n x 1 x 1) and a matching dtype does not copy: the tensor shares the memory of the R object. When R frees or reuses
that memory (for a temporary such as \code{torch_tensor(matrix(x, ncol = 1))}, at the next garbage collection) the
values of the tensor change without a warning, and an in-place change of the tensor changes the R object.
\code{torch::torch_tensor()} also makes float32 tensors from doubles unless a dtype is given. \code{lumos_tensor()}
always copies and makes doubles float64. The code of lumos makes all its tensors this way; a tensor that is made
elsewhere and passed in cannot be checked.
}
\examples{
\dontrun{
x <- rnorm(5)
t <- lumos_tensor(matrix(x, ncol = 1))
t$add_(1)   # x is unchanged
}
}
