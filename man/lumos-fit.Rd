\name{lumos-fit}
\alias{lumos-fit}
\alias{lumos_nodes}
\alias{lumos_um_engine}
\alias{lumos_optimize}
\alias{lumos_pack}
\alias{lumos_unpack}
\alias{lumos_setup}
\alias{lumos_set_hparams}
\alias{lumos_fit}
\alias{lumos_draws}
\alias{lumos_natural}
\alias{lumos_report}
\alias{lumos_weak}
\alias{lumos_profile}
\alias{lumos_units}
\alias{lumos_callback}
\alias{lumos_callback_log}
\alias{lumos_callback_quad_check}
\alias{lumos_callback_mode_check}
\alias{print.lumos_fit}
\alias{summary.lumos_fit}
\alias{coef.lumos_fit}
\alias{vcov.lumos_fit}
\alias{confint.lumos_fit}
\alias{logLik.lumos_fit}
\alias{nobs.lumos_fit}
\alias{print.lumos_draws}
\alias{summary.lumos_draws}
\alias{print.lumos_weak}
\alias{print.lumos_profile}
\title{Unit-marginal estimation: nodes, engine, fit, draws and diagnostics}
\usage{
lumos_nodes(d, objective = c("mml", "laplace", "elbo", "iwae"), points = 9L, K = 1L,
  M = 1L, seed = 1L, per_unit = NULL, kind = c("rnorm", "halton"), scale = 1)

lumos_um_engine(lj, data, d, nodes, par, psi = character(), chunk = 2000L, prior = NULL,
  threads = 1L, rows = TRUE, embed = c("solved", "learned"), allow_unbounded = FALSE,
  n_class = 1L)

lumos_optimize(eng, par, ...)

lumos_pack(lst)

lumos_unpack(x, like)

lumos_setup(module, embedding = c("solved", "learned"),
  objective = c("mml", "laplace", "elbo", "iwae"), d = NULL, points = NULL,
  K = NULL, M = 1L, seed = 1L, psi = NULL, backend = c("auto", "r", "cpp"),
  nodes = c("auto", "grid", "halton"), k_tol = 0.05, k_max = 4096L,
  k_units = 4096L, refine = c("one_step", "none"), iwvi = list(),
  hessian = c("auto", "fixed", "exact"), node_scale = 1.3, nz_pattern = NULL,
  n_class = NULL, psi_method = c("laplace", "cvi"), cvi = list(),
  chol_pattern = NULL)

lumos_set_hparams(spec, ...)

lumos_fit(spec, data, chunk = 1000L, maxit = 500L, callbacks = list(),
  se = FALSE, units = FALSE, threads = NULL, fixed = NULL,
  optimizer = c("lbfgsb", "nlminb"))

lumos_draws(fit, sampler = c("chees_hmc", "mala"), n_chains = 16L, n_warmup = 100L,
  n_samples = 100L, step_size = 0.25, target_accept = NULL, precond = NULL,
  init_sd = 0.2, seed = 1L, threads = NULL, natural = TRUE, units = FALSE,
  unit_draws = 100L, trace = FALSE, ...)

lumos_natural(fit)

lumos_report(fit, level = 0.95)

lumos_weak(fit, k = 3L, top = 5L)

lumos_profile(fit, par, index = 1L, grid = NULL, n_points = 7L, span = NULL,
  level = 0.95, natural = FALSE, maxit = 500L, threads = NULL)

lumos_units(lj, par, data, d, nodes, chunk = 2000L)

lumos_callback(name, ...)

lumos_callback_log(every = 10L)

lumos_callback_quad_check(extra = 2L, warn_se = 0.5, warn_f = 0.05, warn = TRUE,
  refine = NULL)

lumos_callback_mode_check(spread = 2, mass = 1e-3, chunk = 1000L)

\method{print}{lumos_fit}(x, digits = 4L, ...)

\method{summary}{lumos_fit}(object, level = 0.95, ...)

\method{coef}{lumos_fit}(object, natural = TRUE, ...)

\method{vcov}{lumos_fit}(object, natural = FALSE, ...)

\method{confint}{lumos_fit}(object, parm = NULL, level = 0.95, ...)

\method{logLik}{lumos_fit}(object, ...)

\method{nobs}{lumos_fit}(object, type = c("auto", "units", "rows"), ...)

\method{print}{lumos_draws}(x, digits = 3L, ...)

\method{summary}{lumos_draws}(object, natural = TRUE, ...)

\method{print}{lumos_weak}(x, ...)

\method{print}{lumos_profile}(x, digits = 4L, ...)
}
\arguments{
\item{data}{Named list of float64 tensors whose first dimension is the unit (optional when \code{module} carries its data).}
\item{points}{Quadrature points per dimension (grid for d <= 3).}
\item{module}{Functional model (a list, see Details) or a \code{torch::nn_module}.}
\item{embedding}{Either \code{"solved"} or \code{"learned"}.}
\item{objective}{One of \code{"mml"}, \code{"laplace"}, \code{"elbo"}, \code{"iwae"}.}
\item{d}{Latent dimension per unit (\code{0} for models without \code{quadrature()}).}
\item{K}{Node count for Halton (d >= 4) or IWVI.}
\item{M}{Number of node groups.}
\item{seed}{Integer random seed.}
\item{psi}{Character vector of shared Laplace latent variable names.}
\item{backend}{One of \code{"auto"}, \code{"r"}, \code{"cpp"}.}
\item{k_tol}{Per-parameter SE stopping tolerance for Halton node doubling.}
\item{k_max}{Maximum Halton node count.}
\item{k_units}{Node count for unit-level posterior summaries.}
\item{refine}{For \code{lumos_setup()}: what follows IWVI. \code{"one_step"} takes up to 3 Newton steps towards the maximum of the marginal likelihood, and stops when the next step would move no parameter by more than 0.05 SE; when more than 0.1 SE is left, the optimizer finishes the fit. \code{"none"} keeps the IWVI estimates.}
\item{iwvi}{Named list of IWVI hyperparameters (\code{batch}, \code{steps}, \code{lr}, \code{k_mle}).}
\item{hessian}{Outer Hessian method: \code{"auto"} (default), \code{"fixed"}, or \code{"exact"}.}
\item{node_scale}{Positive scalar scale for shifted-Halton normal nodes (default \code{1.3}).}
\item{nz_pattern}{Sparsity pattern of the Hessian with respect to the shared latent vector \code{psi}: a list with 1-based index vectors \code{i} and \code{j} (and optionally \code{q}), as in \code{\link{lumos_unit_marginal_sparse_hess}}. \code{NULL} takes \code{psi_nz_pattern} of a functional model, or a dense Hessian.}
\item{n_class}{Number of latent classes. For \code{lumos_setup()}: \code{NULL} takes \code{n_class} of a functional model, or 1. Above 1 with one function \code{lj}, that function is vectorized over the classes: it gets nodes with a class dimension and returns one value per unit, class and node.}
\item{psi_method}{How the shared latent vector \code{psi} is integrated out: \code{"laplace"} (its mode and curvature) or \code{"cvi"} (a Gaussian fitted by conjugate-computation variational inference; see \code{\link{lumos_cvi}}).}
\item{cvi}{Named list of settings for \code{psi_method = "cvi"}, such as \code{S} and \code{max_rounds}; the arguments of \code{\link{lumos_cvi}} give the names. Only what is given is stored, the rest takes the defaults at fitting time.}
\item{chol_pattern}{For \code{psi_method = "cvi"}: the pattern of the Cholesky factor of the precision of \code{psi}, when it is already known. \code{NULL} takes \code{psi_chol_pattern} of a functional model, or works it out from \code{nz_pattern}.}
\item{spec}{Model specification returned by \code{lumos_setup()}.}
\item{chunk}{Maximum number of units per chunk.}
\item{maxit}{Maximum optimizer iterations.}
\item{optimizer}{Outer optimizer of \code{lumos_fit()}: \code{"lbfgsb"} (default, \code{optim()} L-BFGS-B) or \code{"nlminb"} (PORT). Both honour the module's bounds. nlminb needed fewer evaluations on the larger models we timed (DSEM, longitudinal CCREM) and more on small ones; the end points agreed. The result keeps the optimizer's \code{counts}.}
\item{callbacks}{List of callback objects from \code{lumos_callback()}.}
\item{se}{Logical: compute standard errors.}
\item{units}{Logical: compute unit-level posterior summaries (\code{lumos_fit()}) or draw every unit's latent values (\code{lumos_draws()}). The draws come from the continuous posterior of the unit at the drawn outer parameters, not from the quadrature nodes, so their quantiles can be used and they are plausible values. One latent dimension: the inverse of the CDF, with the log density interpolated between 25 points around the mode. More dimensions: 20 steps (40 from four dimensions on) of independence Metropolis with \eqn{t_4} proposals around the mode, with the share of accepted proposals of every unit in \code{$units$accept}.}
\item{threads}{Number of C++ worker threads (\code{NULL} = automatic physical cores).}
\item{fixed}{Optional named list of outer parameter elements fixed on the unconstrained scale (\code{NA} for free elements).}
\item{nodes}{For \code{lumos_setup()}: \code{"auto"}, \code{"grid"} or \code{"halton"}. For \code{lumos_um_engine()} and \code{lumos_units()}: a node object from \code{lumos_nodes()}.}
\item{fit}{An \code{lumos_fit} object.}
\item{k}{Number of smallest eigenvalues / flattest directions to display.}
\item{top}{Number of largest loadings to display per direction.}
\item{par}{For \code{lumos_profile()}: the outer parameter name to profile. Elsewhere: named list of float64 parameter tensors on the unconstrained scale.}
\item{index}{Element index within \code{par} (default \code{1L}).}
\item{grid}{Optional numeric vector of grid values.}
\item{n_points}{Number of profile grid points when \code{grid} is \code{NULL}.}
\item{span}{Half-width of the grid in unconstrained SEs when \code{grid} is \code{NULL}. The default (\code{NULL}) is 1.5 times the Wald half-width (about 2.94 SEs at \code{level = 0.95}), so that a profile wider than a quadratic still reaches the cutoff. A bound the grid does not reach is \code{NA}, and printing says so. The bounds are interpolated on the square root of the deviance, which is exact for a quadratic profile. \code{par} may be written \code{"b[2]"} in place of \code{par = "b", index = 2}.}
\item{parm}{For \code{confint()}: names of the parameters to keep, a whole variable (\code{"b"}) or single elements (\code{"b[2]"}), or their positions. Default: all.}
\item{sampler}{Outer MCMC sampler: \code{"chees_hmc"} (default; \code{\link{lumos_chees_hmc}()}) or \code{"mala"} (\code{\link{lumos_batched_mala}()}). \code{"ghmc"} and \code{"meads"} (lumos 0.7.1) were removed in 0.7.2.}
\item{n_chains}{Number of parallel chains.}
\item{n_warmup}{Number of warmup iterations.}
\item{n_samples}{Number of post-warmup draws per chain.}
\item{step_size}{Initial MALA / HMC step size.}
\item{target_accept}{Optional target acceptance rate.}
\item{precond}{Optional preconditioning covariance matrix (defaults to \code{fit$vcov}).}
\item{init_sd}{Initial whitened chain jitter SD around \code{fit$par}.}
\item{natural}{Logical: also transform draws to natural parameter scale. For \code{vcov()}: \code{FALSE} (default) is the covariance on the unconstrained scale the fit works on; \code{TRUE} is the covariance of the outer parameters on the natural scale (delta method), with the names of \code{coef()}. \code{confint()} is always on the natural scale and equals the \code{lower} and \code{upper} columns of \code{summary()}.}
\item{unit_draws}{Number of outer draws at which every unit is drawn once when \code{units = TRUE}.}
\item{trace}{Logical: print sampler progress.}
\item{level}{Confidence / credible interval level.}
\item{name}{Callback name.}
\item{every}{Logging interval in evaluations.}
\item{extra}{Extra quadrature points per dimension for \code{lumos_callback_quad_check()}.}

\item{refine}{For \code{lumos_callback_quad_check()}: optional function without arguments, for a model that integrates
some latent variables inside each unit's log density with nodes of its own (the specific factors of a bifactor model).
It returns \code{list(module, label)}: the same model with more of these nodes, and the words for the warning, such as
\code{"11 points for `s`"}. The check then refines both at once.}

\item{warn_se}{\code{lumos_callback_quad_check()} warns when the estimates would move by more than this many standard errors.}

\item{warn_f}{Without standard errors, \code{lumos_callback_quad_check()} warns when the objective changes by more than this.
It always warns when the information matrix is not positive definite, since the move cannot be measured in SE then.}

\item{warn}{\code{FALSE}: only record, never warn. The record \code{fit$records$quad_check} holds \code{value_change},
\code{se} (\code{"ok"}, \code{"not positive definite"} or \code{"not computed (se = FALSE)"}), \code{shift_se},
\code{shift_maha} and \code{warned}.}
\item{spread}{Mode-search perturbation distance for \code{lumos_callback_mode_check()}.}
\item{mass}{Relative Laplace mass threshold for flagging secondary modes.}
\item{per_unit, kind, scale}{Node layout for \code{lumos_nodes()}: per-unit node sets, \code{"rnorm"} or \code{"halton"} nodes, and the node scale.}
\item{lj}{Function \code{(par, u, data)} returning the joint log-density of each unit at the nodes \code{u}.}
\item{prior}{Optional function \code{(par)} returning the scalar that is added to the objective: minus the log prior density (with the Jacobian, if wanted).}
\item{rows, embed, allow_unbounded}{Engine options: row-wise psi derivatives, solved or learned embeddings, and whether an unbounded learned objective is allowed.}
\item{eng}{Engine from \code{lumos_um_engine()} or an R engine.}
\item{lst, x, like}{\code{lumos_pack()} flattens the list of tensors \code{lst} to a numeric vector; \code{lumos_unpack()} puts the vector \code{x} back into the layout of \code{like}.}
\item{object}{A \code{lumos_fit} or \code{lumos_draws} object.}
\item{type}{For \code{nobs()}: \code{"units"} is the number of independent units (persons), \code{"rows"} the number of observed data rows. \code{"auto"} (default) takes the units when the model has latent variables at the unit level (integrated by quadrature or summed over classes) and the rows otherwise. \code{BIC()} and \code{logLik()} use the default, so the BIC of a latent variable model counts persons, as mirt and lavaan do.}
\item{digits}{Digits to print.}
\item{...}{Additional arguments (hyperparameters for \code{lumos_set_hparams()}, hooks for \code{lumos_callback()}, sampler arguments for \code{lumos_draws()}, optimizer arguments for \code{lumos_optimize()}).}
}
\value{
\code{lumos_fit()} returns a \code{lumos_fit} object, \code{lumos_draws()} a \code{lumos_draws} object, \code{lumos_report()} and \code{lumos_natural()} natural-scale tables, \code{lumos_weak()} and \code{lumos_profile()} diagnostic objects, and \code{lumos_units()} unit posterior means and SDs.
}
\description{
Marginal maximum likelihood, Laplace, ELBO and IWAE estimation of models with one latent vector per unit and an optional shared \code{psi} layer, followed by outer MALA / ChEES-HMC sampling and diagnostics. The functions know nothing about how the model was written: they take a functional model.
}
\details{
A functional model is a list with \code{par} (named list of float64 tensors on the unconstrained scale), \code{lj} (function \code{(par, u, data)}), and optionally \code{prior}, \code{data}, \code{d}, \code{points}, \code{psi}, \code{n_unit}, \code{lower}, \code{upper} and \code{transform}.

\code{transform} is a list with \code{to_natural} (function of \code{par} returning a named list of natural-scale tensors), \code{to_unconstrained} (function of a named list of natural-scale values, \code{NA} for free elements, returning unconstrained values), and \code{names} and \code{kinds} for the flattened elements of \code{to_natural()}. Without it the reports use the unconstrained scale.

The C++ engine needs \code{lumos_ad_available()}; otherwise the R engine is used.
}
