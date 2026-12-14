\name{lumos-deprecated}
\alias{lumos-deprecated}
\alias{jaba_laplace_normal}
\alias{jaba_signed_mixture}
\alias{jaba_latent_marginal}
\alias{jaba_outer_marginal}
\alias{jaba_posterior}
\alias{jaba_dpost}
\alias{jaba_ppost}
\alias{jaba_qpost}
\alias{jaba_rpost}
\title{Deprecated Posterior Names}
\description{
These names are deprecated since lumos 0.5.0 and will be removed in the next version. Each one warns via
\code{\link{.Deprecated}} and then calls the \code{lumos_*} function of the same suffix
(\code{lumos_laplace_normal}, \code{lumos_signed_mixture}, \code{lumos_latent_marginal},
\code{lumos_outer_marginal}, \code{lumos_posterior}, \code{lumos_dpost}, \code{lumos_ppost},
\code{lumos_qpost}, \code{lumos_rpost}); results are unchanged.
}
\usage{
jaba_laplace_normal(...)
jaba_signed_mixture(...)
jaba_latent_marginal(...)
jaba_outer_marginal(...)
jaba_posterior(...)
jaba_dpost(...)
jaba_ppost(...)
jaba_qpost(...)
jaba_rpost(...)
}
\arguments{
\item{...}{Passed to the \code{lumos_*} function.}
}
\value{The value of the \code{lumos_*} function.}
\keyword{internal}
