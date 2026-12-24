\name{lumos-primitives}
\alias{lumos_lpdf}
\alias{lumos_links}
\alias{t_cholesky_ex}
\alias{t_distribution_class}
\alias{t_eigh}
\alias{t_eigvalsh}
\alias{t_entr}
\alias{t_erfcx}
\alias{t_ldl_factor}
\alias{t_ldl_solve}
\alias{t_log_ndtr}
\alias{t_logit}
\alias{t_lu_factor}
\alias{t_lu_solve}
\alias{t_mixture_same_family_class}
\alias{t_multigammaln}
\alias{t_ndtr}
\alias{t_ndtri}
\alias{t_slogdet}
\alias{t_solve_triangular}
\alias{t_xlog1py}
\alias{t_xlogy}
\alias{td_as_f64}
\alias{td_as_long}
\alias{td_bern_cloglog}
\alias{td_bern_probit}
\alias{td_device_of}
\alias{td_log1mexp}
\alias{td_log_ndtr_diff_safe}
\alias{td_mnorm_rows}
\alias{td_nbinom_log}
\alias{td_norm_cens}
\alias{td_norm_core}
\alias{td_norm_trunc}
\alias{td_pois_log}
\alias{td_scalar}
\alias{torch_internal_check}
\alias{torch_internal_fn}
\title{Float64 Scientific Primitives and Guarded Log-Densities}
\description{
Strict float64/int64 special functions and numerically guarded log-densities. The R6 posterior objects
(\code{lumos_laplace_normal} and relatives) and their deprecated \code{jaba_*} names were archived to
\code{jaba.torch-legacy} in lumos 0.6.4.
}
\section{Functions of torch that torch does not export}{
\code{torch_internal_fn(name)} returns an object of the torch namespace by name: the exported one when torch
exports it, the unexported one otherwise. The \code{t_*()} wrappers and the distribution classes get
\code{torch_special_*}, \code{torch_linalg_*}, \code{Distribution} and \code{MixtureSameFamily} this way. These are
not part of the interface that torch promises to keep, so another version of torch may not have them. When a name
is missing, \code{torch_internal_fn()} stops with an error that gives the name, the installed version of torch and
the version lumos was tested with; it never returns \code{NULL}.

\code{torch_internal_check(test_inherit = TRUE)} looks for all of them at once and does not stop. It returns a list:
\code{ok} (everything was found), \code{message} (one sentence that says what is missing, \code{""} when
\code{ok}), \code{torch_version}, \code{tested_with}, \code{missing_fns}, \code{dist_ok}, \code{dist_missing},
\code{msf_ok}, \code{msf_missing}, \code{inherit_ok}, \code{inherit_error} and \code{lock_objects_error}. With
\code{test_inherit = TRUE} it also makes a subclass of the two distribution classes and evaluates it. A package
that builds on these functions can call it once and stop with \code{message} when \code{ok} is \code{FALSE}.
}
\keyword{internal}
