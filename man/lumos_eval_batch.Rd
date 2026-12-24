\name{lumos_eval_batch}
\alias{lumos_eval_batch}
\title{Evaluate the Objective at Several Parameter Vectors}
\description{
Evaluates the objective of an engine (and its gradient) at each row of a matrix of outer parameters. On the C++
engine (solved embedding only) the rows are evaluated on several threads, each with its own cache of inner modes. It is used by the standard
errors by differences, by \code{\link{lumos_profile}} and by importance weights, and can be called directly to
evaluate a grid of parameter values.
}
\usage{
lumos_eval_batch(eng, par_mat, grad = TRUE, threads = NULL, par = NULL,
  lower = -Inf, upper = Inf)
}
\arguments{
\item{eng}{An engine (from \code{\link{lumos_um_engine}}) or a fit from \code{\link{lumos_fit}}.}
\item{par_mat}{Numeric matrix with one row per point: the packed outer parameters (all of them, or only the free
  ones when the fit holds some fixed).}
\item{grad}{Also return the gradients.}
\item{threads}{Number of threads over the rows. \code{NULL} takes the number of physical cores.}
\item{par}{Parameter list giving the shapes (and, with a \code{psi} layer, the starting values of \code{psi}).
  \code{NULL} takes those of the fit.}
\item{lower, upper}{Bounds of the outer parameters. A row outside them, or with a value that is not finite, is not
  evaluated and is marked not \code{ok}. For a fit the bounds of its model are the default.}
}
\value{
A list with \code{f} (one value per row), \code{g} (matrix of gradients, or \code{NULL}), \code{psi} (matrix of the
inner modes, or \code{NULL}), \code{ok} (which rows were evaluated without error) and \code{parallel} (whether the
rows ran on several threads).
}
\keyword{internal}
