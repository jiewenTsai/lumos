# lumos 0.9.0 (development)

- New `lumos_layer_score()`: for one simulated data set, the gradient of the objective a fit used (Laplace or
  collapsed variational inference on the shared layer) and an unbiased estimate of the gradient of the exact marginal
  likelihood, at the same parameters. `jaba.torch::jaba_score_check()` averages the difference over data sets.
- `print()` and `summary()` of a fit show the lines in `fit$records$methods` when there are any (jaba.torch writes them:
  the method of each latent variable, the priors in use). `summary()` then has the class `"summary.lumos_fit"` and is
  still a data.frame.
- `lumos_callback_quad_check(refine = )` takes a function that returns the same model with more points inside the
  integrand, for latent variables that the model sums over at fixed points.
- The help says that `refine = "one_step"` takes up to 3 Newton steps after IWVI and that the value of a variational fit
  is an estimate of a bound.
- `lumos_draws(units = TRUE)` draws every unit from its continuous posterior. Up to now a draw was one of the quadrature
  nodes, so the draws of a unit took a few values only (the Kolmogorov distance to the exact posterior was 0.18 or more
  with 7 nodes) and their quantiles were wrong; means and SDs were right. One latent dimension: inverse CDF of the
  interpolated log density. More dimensions: independence Metropolis with t proposals around the mode; `$units$accept`
  has the share of accepted proposals and a warning names low ones. This also replaces the Gaussian approximation used
  with one node (`points = 1`). New mode `"unit_draw"` of `lumos_unit_marginal_data()`; `"unit_sir"` stays.
- `logLik()` returns the element `loglik` of a fit that has one: the log-likelihood at a posterior mode, without the
  priors. The MAP fits of jaba.torch have it, so their `AIC()` and `BIC()` no longer count the priors.
- `lumos_cvi()` uses the coloured sparse Hessian for more designs: also with more than 24 colours, when the colours are at
  most a quarter of the elements of the shared layer. With 300 elements and 31 colours a fit went from 10.0 to 5.6
  seconds (Apple M4, 4 threads). The results agree to 1e-11.
- The row-by-row Hessian no longer stops with "index out of range in self" when derivatives vanish at the starting
  values, as with binomial data of an even number of trials and all starting values at 0. The unit and node of an element
  came from ratios of derivatives that were only rounding error. Such elements are now placed at a moved point. In other
  cases the same fault was caught by the built-in check and the fit went on with the slower general Hessian.
- `t_betainc()`, `t_gammainc()`, `t_gammaincc()` and `t_stdtr()` now work inside the function transforms of lumos.
  `lumos_grad()`, `lumos_jvp()`, `lumos_hessian()`, `lumos_jacfwd()` and `lumos_vmap(lumos_grad(f))` through any of
  them used to stop with "cannot use C++ torch::autograd::Function with functorch transforms", and `lumos_vmap()`
  alone took libtorch's slow fallback with a warning. The operators are now written like libtorch's own: an autograd
  node, forward-mode formulas for every argument and batching rules.
- These functions have second derivatives in every argument (a second derivative in `a`, `b` or `df` used to stop
  with an error). A third derivative that differentiates two or more times in a shape parameter stops with an error
  that names the function and the transform. `?t_betainc` has the table of what is supported.
- The derivatives of these functions are more accurate. Against a 40-digit reference, on a grid with shapes from
  0.05 to 1e10, the largest relative error of a first derivative went from 3.09e-05 to 1.59e-13 for `t_betainc()`
  and from 1.85e-05 to 7.90e-14 for `t_gammainc()`. The derivative in `x` (the density) was written with `lgamma()`
  and lost digits in proportion to the shape; the derivatives in `a` and `b` used a digamma function good to 1e-11.
- New `t_betaincc()`, the complement `1 - I_x(a, b)` computed as such. `t_stdtr()` uses it for `t < 0`, where it
  returned 1/2 minus a number near 1/2: `t_stdtr(1000, -30)` gave 0 and now gives 7.69e-142, as `pt()` does.
- The C++ engine is checked against the installed torch before it is used. It is now a library of its own
  (`lumos_engine.so`), loaded only when the R package torch and the libtorch are the versions it was built against,
  and it then checks itself against the running libtorch. When it is not loaded, attaching lumos says why,
  `lumos_fit()` runs on the R engine (one warning in the session when the engine was built for another torch), and
  the functions that need the engine stop with the reason. The operators of lumos used to be registered in libtorch
  while the library was being loaded, before any check could run. New `lumos_sitrep()` prints the build, the
  installed torch and the state of the engine. `?lumos_grad` describes the checks and what they cannot see.
- The C++ engine works with torch 0.17.0 (libtorch 2.8.0) and torch 0.16.3 (libtorch 2.7.1). With a newer torch the
  engine is not loaded and fits run on the R engine, until lumos has been tested with it; `LUMOS_UNTESTED_TORCH=1`
  turns the engine on anyway.
- All the code that uses internals of libtorch and lantern is in `src/lumos_shim.h` and `src/lumos_shim.cpp`.
- The copy of JSON for Modern C++ in `src/vendor` is gone (984K). A header of libtorch 2.8 includes its main file,
  which R torch does not ship; lumos calls nothing that needs the library, so `src/compat` only declares two names.
- A build without the engine (no libtorch at install time, Windows, or `LUMOS_NO_AD=1`) now works: `lumos_fit()`
  with the R engine stopped with "the tensors of this object are gone", `lumos_save()` gave every tensor the same
  key, and `td_norm_cens()` stopped. Every function that needs the engine says so. `tools/check-no-engine.sh`
  builds lumos this way and runs the tests against it. `LUMOS_NO_AD=1` in a session also keeps a built engine from
  being loaded.
- `torch_internal_fn()` says, when a function is missing from torch, which version of torch is installed and which
  one lumos was tested with; `torch_internal_check()` returns a `message` that lists what is missing.
- `.github/workflows/R-CMD-check.yaml` builds and checks lumos on Linux and macOS, with the engine and without it.
  It checks torch 0.16.3 with R 4.5 (that torch does not compile with R 4.6) and torch 0.17.0 with the current R.

- Collapsed variational inference is 2.5 to 6 times faster with the same estimates (one thread, `S = 64`: 26.5 to
  4.0 s with 60 shared variables, 151 to 55 s with 960). The draws are stacked and evaluated in one pass, which a
  module supports with a function `prior_stacked(S)` and by reading the data column `draw__`; the first evaluation is
  compared with the separate one, and `records$cvi$stacked` and `stacked_why` tell what was used. The mean of the
  Gaussian is solved by Newton steps. The average Hessian uses 7 nodes held fixed where that is accurate. New
  `warm_start = "coarse"`.
- Collapsed variational inference compares its fast Hessian with the exact one again at the end of the fit, and on the
  way when the estimates have moved far. Where they differ too much, it goes on with the exact one, which takes longer.
  The comparison used to be made only where the fit starts. A model with a wide latent distribution (SD 4) and few
  quadrature points (7) could end 0.09 standard errors away from the solution with `convergence = 0`.
  `records$cvi$hessian` has the differences.
- Collapsed variational inference converges when an estimate ends on its bound. The steps of the other parameters
  were blocked, and the fit returned its starting values with `convergence = 1`.
- The standard errors of collapsed variational inference are more accurate. The inner solve used to stop too early
  for the finite differences. Against a tightly converged reference in 8 models with 16 draws, the largest error was 33
  percent in a model with a wide latent distribution (the intercept: 0.71 for 0.53), 9 percent in a 2PL and between 1
  and 12 percent in the others. In a later check two intercepts were much further off: 0.43 for 0.17 in a model for
  counts, and 0.34 for 0.82 in a model with a shared layer of two levels. They are now within 0.4 percent. Compute
  standard errors from earlier versions again.
- `print()` of a fit adds a note when the objective is nearly flat in one direction (smallest eigenvalue of the
  scaled outer Hessian below 0.001) and names the parameters involved. A 2PL with free slopes and a free standard
  deviation of the latent variable is reported this way; it used to print finite standard errors and nothing else.
- The README no longer says that devices are propagated across CPU, GPU and meta tensors (only CPU is tested), that
  the LDL helpers are differentiable (libtorch has no derivative for the LDL solve) or that every primitive is
  strict float64 (the `t_*()` special functions keep the dtype of their input). Installation is from source, after
  `torch::install_torch()`.

- The regularized incomplete beta and gamma functions (`t_betainc()`, `t_gammainc()`, `t_gammaincc()`) are
  rewritten from the formulas of the DLMF (8.17.22, 8.9.2, 5.11.1) around one continued fraction routine, and are
  now accurate for large shape parameters. The previous code lost accuracy there without a message: `gammainc` at
  a = x = 1e8 was off by 2.5e-8 and at a = x = 1e10 gave 0.34 for 0.50; `betainc` at a = b = 1e9 was off by 7.2e-6.
  Against `pbeta()` and `pgamma()` of R 4.5 on a grid of shapes from 1e-3 to 1e10, the largest relative error at
  well-conditioned points (condition number below 450) is 3.9e-13. In the far tails of large shapes the result moves
  by more than that when x moves by one unit in the last place; see `?t_betainc`. A point where the continued
  fraction does not converge gives `NaN` with a warning (none was found up to shapes of 1e15).
- `t_betainc()`, `t_gammainc()`, `t_gammaincc()` and `t_stdtr()` stop with a clear error for a tensor that is not on
  the CPU. They read CPU memory directly, and used to fail with an unrelated message (MPS) or were not safe.
- `lumos_tape()` no longer gives wrong numbers silently in the cases found by a review:
  - reading a value that depends on the inputs back into R (`as.numeric()`, `$item()`, `as_array()` and the like)
    stops the recording, since R code may branch on it;
  - random operators are replayed, so each replay draws again (they used to be frozen at the recorded draw);
  - the unary minus and the `_like` factories follow the shape of the input in the replay;
  - a size read in R (`length(x)`, `dim(x)`) cannot be seen by the tape, so with `check = TRUE` the first replay at
    input shapes not seen before is compared with `f`, and an error says so when they differ.
  New argument `check_inputs` (further inputs, possibly of other shapes, to compare at) and attribute `checked`.
  `?lumos_tape` lists what is not supported.
- `backend = "cpp"` now stops with the reason when the C++ engine cannot run the model. With the default
  `backend = "auto"` the R engine is still used, with one warning that gives the reason. The fit used to fall back
  silently, several times slower.
- With `threads` above 1 on macOS a fit no longer prints "Cannot set number of intraop threads" (35 lines for one
  fit). The libtorch of R torch on macOS lets the number be set only once, so lumos does not touch it there.
- `lumos_tape_mermaid()` and `lumos_tape_dot()` draw the edges (their pattern did not match the lines of the tape)
  and have a help page.
- `inst/COPYRIGHTS` lists the work of other authors that lumos includes (the Sobol direction numbers of Joe and
  Kuo), with its licence. `src/lumos_sobol.cpp` carries the licence of the direction numbers.

- `nobs()` of a fit with latent variables at the unit level is the number of units (persons), not the number of
  data rows. `BIC()` therefore changes for these models and now agrees with mirt and lavaan (and with jaba.rtmb).
  `nobs(fit, type = "rows")` gives the number of observed rows.

- The licence is GPL (>= 3), as for the other jaba packages. `DESCRIPTION` said MIT while `LICENSE.md` held the
  text of the GPL, version 3.

- Collapsed variational inference has a help page (`?lumos_cvi`). Its settings are now in one place and all of them
  act: `damp`, `inner_maxit` and `tol_L` were accepted and ignored, `max_rounds` below 15 had no effect, and three
  sets of defaults disagreed. `lumos_setup(cvi = )` stores only what was given and refuses an unknown name or a
  value out of range. The defaults keep the behaviour the fits had: no damping (`damp = 1`), `tol_L = 1e-4`,
  `max_rounds = 20`, `inner_maxit = 25`.
- `lumos_fit(maxit = )` acts on a CVI fit: it caps the outer rounds at the smaller of `maxit` and 20, unless
  `cvi = list(max_rounds = )` is given.
- The average Hessian over the shared layer is computed from Hessian-vector products with a distance-2 colouring
  of its graph when the graph is sparse (at least 8 elements, at most `min(q / 2, 24)` colours), checked against
  three probe vectors. Whole fits on ring designs were 1.1, 2.4, 6.8 and 3.2 times faster at 30, 60, 200 and 500
  elements (1 thread), with identical estimates. It asks, as the dense path does, whether holding the quadrature
  nodes fixed is accurate, and takes the exact Hessian where it is not. `lumos_unit_marginal_sparse_hess()` gives
  the coloured Hessian of a unit-marginal function. `LUMOS_CVI_NO_CPR` (measurement only) forces the dense path.
- `confint()` for a fit: the intervals of `summary()`, on the natural scale. The default method returned NA for
  every parameter (it matched `coef()`, natural scale and with the shared layer, against `vcov()`, unconstrained
  scale and outer parameters only). `vcov(fit, natural = TRUE)` gives the covariance of the outer parameters on the
  natural scale, named as `coef()`.
- `lumos_profile()`: the default grid reaches 1.5 times the Wald half-width (it stopped at 2 SEs, so a profile
  wider than a quadratic gave NA bounds), the bounds are interpolated on the square root of the deviance, printing
  says when a bound was not reached, and `par = "b[2]"` is accepted.
- A CVI fit says so when printed (`psi = cvi(S = 16)`), lists the shared layer with its posterior means and
  standard deviations in `summary()`, works with `units = TRUE`, and `logLik()` warns that the value is a bound.
  A fit whose variational precision had to be regularised warns.
- `lumos_tape_mermaid()` and `lumos_tape_dot()` write the operators of a recorded tape as a graph.

# lumos 0.8.9

- Installation: when the installed torch has no `build-version` file (seen on macOS), `configure` no longer falls back to
  the build without the function transforms; it reads the libtorch version from `torch/version.h`, and so does the check
  at run time.
- Installation with Apple clang 21: `configure` adds `-Wno-invalid-specialization` when a libtorch header does not
  compile without it, and the two C++ files without libtorch no longer let R's `length()` macro reach the standard
  headers.
- lumos' own C++ is compiled with `-ffp-contract=off` when the compiler takes it, so the Halton points are the same bit
  for bit on arm64 (no fused multiply-add). libtorch is not affected.
- `lumos_local_threads()` does not set the thread count where it could not be set back (libtorch on macOS lets it
  be set only once). Three tests no longer fail on macOS for reasons of platform: the comparison with stored results uses
  a tolerance of 1e-10 off Linux x86-64, the thread test is skipped, the R-hat bound of the 8-schools check is 1.05.
- Installation: the environment variable `LUMOS_CXXFLAGS` adds compiler flags, for a compiler that needs some to compile
  the libtorch headers. `LUMOS_TORCH_HOME` points `configure` to another torch installation.

# lumos 0.8.8

- In R torch a number on the left of a 0-dim double tensor gives a float32 result (`0.5 * x$sum()`), and a number on the left of
  any double tensor is rounded to float32 first (`0.1 * x`). The engine, the importance-weighted optimizer and the samplers
  now write the tensor first. Fits do not change beyond rounding.
- Draws change slightly for the same seed, because the step constants of the samplers are no longer rounded to float32
  and a chain amplifies that: in a 2PL check with 70 iterations the largest change of a draw was 7e-4 (MALA, one chain;
  the draws have SD 0.76) and 2e-6 (ChEES-HMC). Means agreed to 5 decimals. Estimates and scores did not change.
- A `prior` or `log_prior()` that returns a float32 tensor is converted to double, with a warning that says how to write
  it. Before, it made the reported objective float32 (gradients were still double).
- Tensors made from R matrices with one row or one column are copied in the remaining places (`torch_tensor()` borrows
  the memory of such a matrix, and the values change when R frees it): sampling with one chain or one parameter.
- Two guards for the code of the package (`R/aaa_tensor.R`): every tensor made from R data goes through one function that
  copies it and makes doubles float64, and `+ - * / ^` give an R number or vector the dtype of the tensor it meets. Code
  outside the package is not changed. A test fails when a function calls `torch::torch_tensor()` directly. Both can go
  when R torch fixes the two traps (mlverse/torch pull requests 1471 and 1496).
- New `lumos_tensor()`: the same copying, float64-by-default way to make a tensor, for code outside the package. Use it
  instead of `torch::torch_tensor()` for anything passed to lumos: a tensor made by `torch_tensor()` from a matrix or
  array with a single column or row (n x 1, 1 x n, n x 1 x 1) shares the memory of the R object, and lumos cannot tell.

# lumos 0.8.7

- `lumos_save()` / `lumos_load()`: write a fit to a file and read it back in another session. Tensors, dtypes and devices
  are written beside the object (through the `refhook` of `serialize()`); tapes and C++ handles are recorded again at
  their first use, so summaries, evaluations, profiles and sampling work on the loaded fit. After `saveRDS()` /
  `readRDS()`, which cannot write torch tensors, `summary()` and evaluations now say to use these functions.
- The checks of the sparse psi Hessians take Hessian-vector products with 3 fixed pseudo-random vectors instead of the
  dense Hessian (one pass per element of psi). In the d = 0 engine the first evaluation needed 3 dense Hessians and 2
  dense third-order passes, and needs 1 dense Hessian now (at a moved point, where no element is 0 by chance; if the
  check at the current point fails, its non-zeros are added to the pattern). The first gradient is checked the same way,
  with W = R R'. Crossed random effects, 1000 persons x 30 items: first evaluation 4.5 s to 1.2 s, whole fit 7.9 s to
  4.4 s, same objective.
- Unit marginal: the first psi Hessian of a chunk is computed once, not twice; which operators of a tape are cut for the
  row-by-row Hessian is worked out once per tape; the last backward pass of a dense Hessian frees the graph.

# lumos 0.8.6

The rest of the external review (each reproduced first, a regression test for each in test-review-1222b.R):

- Gradients at the edges of the special functions: `t_betainc()` in x at 0 and 1 (and outside [0, 1]) and
  `t_gammainc()` / `t_gammaincc()` in x at 0 and Inf gave Inf or NaN, and NaN through a chain rule with a zero factor.
  The gradient is now 0 where the density is infinite or the value is constant, and finite edge values are kept (a = 1
  at x = 0). d/da and d/db of `t_betainc()` come from one pass of the continued fraction instead of two.
- `dzipois()` at zi = 0 or 1, `stukel()` far out in the branch not taken, `cloglog()` at p = 1: NaN gradients
  (0 times Inf) are gone. `td_norm_cens()` can be recorded with x and status as tape inputs (it read them back to R).
- ChEES-HMC: one diverging chain (a huge proposal, rejected) moved log T by a gradient 1e5 to 1e26 times too large, and a
  non-finite one skipped the adaptation of every chain. Chains with a non-finite proposal or accept probability 0 now
  get weight 0, and proposals are centred on their accept-weighted mean (as TFP's `chees_criterion`).
- `lumos_optimize()` dispatches on the embedding: a learned C++ engine goes to the learned optimizer (it failed on
  `emb =`), and an R psi-layer engine (`um_psi()`) to the solved one (it failed with "argument is of length zero").
- `lumos_fit(embedding = "learned")`: the route follows the objective. `iwae` is fitted by IWVI and needs K > 1 (it ended
  in a confusing bound error); `elbo` with K > 1 warns that K is not used (it took the IWVI route before).
- The one-step refinement after IWVI stays inside the bounds and halves its step until the objective decreases; any
  failure falls back to the optimizer (only a Hessian that is not positive definite did before).
- A unit-marginal handle from a saved and reloaded fit gives an error instead of a crash.
- Inner solves: NaN in a unit's gradient or Hessian stops at once (it ran 80 x 30 useless trials first); the psi line
  searches accept with a relative tolerance 1e-10 (1 + |f|), not an absolute 1e-10.
- Smaller: `um_engine_d0()` infers n_unit before checking the data; `lumos_nodes(scale = )` errors where the scale is not
  used; `um_sandwich()` works with one unit and takes one-sided steps at the bounds; the posterior SD of units is
  centred (no cancellation); a non-finite linear-response Hessian warns instead of stopping the fit; the
  quadrature check uses the change of the gradient; `lumos_natural()` works without a covariance (values only).

Speed (engineering, same objective):

- R engines: the gradient takes one graph Newton step (first derivatives need one, as in the C++ engine), the
  linear-response Hessian builds no graph it does not use, and `gc()` runs every 10 chunks across calls (it ran on every
  call when there was one chunk).
- One backward pass instead of two over the third-order graph in the Laplace gradient of the psi layer (R and d = 0).
- `lumos_draws(units = TRUE)` draws the units on an engine with all threads (it used the one-thread chain engine).

# lumos 0.8.5

Speed (engineering, same objective):

- Row by row Hessian in psi with several elements per unit and node that couple (partial credit steps): the places of
  a cell are coloured so that places of one colour never couple with the same place of any tensor, and one backward
  pass per colour replaces one per place. Random-item TPPCM 1000 x 15 (30 places in 2 colours): 70.1 s / 3.15 GB peak to
  18.7 s / 0.64 GB, same objective (14068.79288). The pass for the whole of g[b] is skipped when nothing uses it.
- The inner Newton solve for psi (C++) stops when the next step is below 1e-8, before evaluating there (that evaluation
  only confirmed a step it would not take). Random-item TPPCM 1000 x 15: 18.7 to 14.9 s, same objective.
- `LUMOS_UM_TIME=1` prints the wall time of each unit marginal call and the CPU time of its stages (measurement only).

Fixes from an external review (each reproduced first):

- `lumos_tape()`: the recorder came off only on an error. An interrupt or a jump to an outer handler (for example
  `tryCatch(warning = )`) left it on, every later `lumos_tape()` in the session failed, and the freed tape could be
  read. It now comes off on every exit (`on.exit`), and freeing a tape that is still recording removes the callback.
- `lumos_draws()` sampled with the module's data instead of the data the fit used (`lumos_fit(spec, data = )`).
- `lumos_draws(units = TRUE)` with `objective = "laplace"` returned the mode for every unit draw (one node, weight 1).
  It now draws u = mode + A eps from the Gaussian approximation.
- `lumos_unit_marginal()`: the chunks had no start and size, so with more than 16 chunks `unit_post` put the values on
  the wrong units and `unit_sir` returned no rows.
- `lumos_bfgs()` never tried the full quasi-Newton step (0.95 of it at most, also far from the bounds), so a quadratic
  took 7 iterations instead of 1 or 2. After a restart, a failed line search away from a stationary point now reports
  failure, and `lumos_outer_optimize()` hands over to nlminb.
- `mcmc_diagnostics()`: chains that are each constant at different values gave rhat = 1; now Inf (NA when all equal).
- `lumos_profile()`: each grid point uses the K the fit ended with (no node doubling per point), and a model with one
  outer parameter evaluates the objective instead of stopping with "fixed leaves no free outer parameter".
- `t_stdtr()` (Student t CDF): gradient NaN at t = 0 and relative error near 1e-4 at |t| ~ 1e-6. Now accurate to about
  1e-15 in value and gradient (checked against `pt`, `dt` for df 1, 3.5, 30).
- Tapes: `_standard_gamma` is a random op (it was folded into a constant, so a Gamma draw repeated at every replay).

# lumos 0.8.4

- Units without a latent of their own (d = 0, crossed random effects): the psi Hessian inside the inner Newton
  steps is now built from the sparse colouring (nc Hessian-vector products in one batched backward pass) instead
  of a dense pass per element of psi. The dense Hessian, still used for the plan and the checks, is taken in blocks
  of `getOption("lumos.hess_block", 64)` directions, so its memory no longer grows with q. The coloured trace
  term of the Laplace gradient runs as one batched backward pass. The coloured Hessian is checked against the dense
  one at first use (start and a moved point); on a mismatch the dense one is used.
  CCREM 1000 x 30 (q = 1030): 26.2 s / 3.9 GB peak to 5.4 s / 1.2 GB, same optimization path and objective.
- Fix (found by an external review): with a cut tensor nonlinear in psi, every cut tensor's d/dpsi was taken again
  as one column, so a linear tensor whose elements read two elements of psi stopped with "index out of range".
  Only the nonlinear tensors are redone now.
- The rows check at the moved point keeps the nodes of the start (the identity holds for any fixed nodes); finding
  a new mode there could fail on models that fit fine.
- `LUMOS_DEBUG_MEM=1` prints resident memory at the stages of the d = 0 engine (Linux).

# lumos 0.8.3

- Fix: the row by row Hessian in psi (0.8.1) stopped at the first evaluation when a tensor linear in psi sat beside
  one that is a nonlinear function of psi (a random-item TPPCM: intercepts `b[i, ]` and slopes `exp(la[i, ])`),
  with "element 0 of tensors does not require grad". The curvature term of a linear tensor is now 0. The TPPCM
  400 x 10 fit takes 11.4 s (32.9 s with 0.8.0, which did not use the rows here).
- The row by row Hessian is checked against the one taken element by element at the start and at a fixed moved
  point: the start is often psi = 0, where exp(psi) and its derivatives are all 1.

# lumos 0.8.2

- `lumos_fit()` results keep the outer optimizer's `counts` (function and gradient evaluations), which were computed
  but dropped.
- `lumos_fit(optimizer = "nlminb")` runs the main outer fit with `stats::nlminb()` (PORT) instead of `optim()`
  L-BFGS-B (still the default). Both honour the module's bounds. In our timings nlminb needed fewer evaluations on
  DSEM and the longitudinal CCREM (19 to 33 percent faster) and more on 2PL, GRM and MNLFA; the optimum was the same.
- Learned embeddings (`embedding = "learned"`, ELBO): the outer parameters get the typical scale `1 / sqrt(N)` in the
  optimizer (`parscale`), the embeddings scale 1. Their gradients and curvatures grow with the number of units, the
  embeddings' do not, and without the scaling L-BFGS-B stopped at a wrong point for N = 20000 (one item slope at 0,
  reported as converged) in 2PL and GRM. Where the old run converged the optimum is the same with 2 to 4 times fewer
  evaluations.

# lumos 0.8.1

- The row by row Hessian in `psi` (modes `"fgh"` and `"outer"`) now also takes tensors that are a nonlinear elementwise
  function of `psi`, such as an item slope `exp(la)[item]`, where each element reads one element of `psi`. Their
  derivative in `psi` is taken again with automatic differentiation at every call (in the graph for third
  derivatives), and the curvature term `sum dF/dh * h''` is added the same way. Before, such models fell back to one
  backward pass per element of `psi`. On a 2PL with item-side empirical Bayes (400 persons, 40 items, `la` Laplace) the
  fit with standard errors goes from 50.8 s to 4.2 s with the same estimates and standard errors (to 4e-9).
- The row by row Hessian in `p` (`hess_fixed`, used for MML standard errors) now also takes tensors with several
  elements per unit and node whose second derivatives couple, such as the categories of a `categorical()` or
  `partial_credit()` response under a softmax. One pass with fixed pseudo-random weights tells whether the elements of a
  cell couple; only then is there one pass per place in the cell, so that each cross term goes to its own pair (before,
  they were all put on the element's own pair, the check found a relative error of 0.07 to 0.5, and the general
  algorithm was used). Tensors without coupling (one bernoulli per item) keep the single pass. On the four golden
  polytomous models the estimates are unchanged and the standard errors now come from the fixed-node Hessian like
  the other MML models (they move by at most 1e-3 relative). `LUMOS_UM_ROWS_FULLCHECK=1` compares every row by row
  Hessian in `p` with the element by element one and logs the difference (diagnostic, slow).
- The d = 0 engine's outer gradient of the Laplace objective (`laplace_grad`) uses the sparsity pattern of the Hessian
  in `psi`: columns are coloured so that columns of one colour share no row, and one Hessian-vector product per colour
  replaces the dense Hessian with a graph. Columns read by every row (a shared `psi`) get a colour each. The pattern is
  taken at the current point and at a fixed perturbed one, and the first use is compared with the dense algorithm at
  both; it falls back to the dense way when they differ or when there are more than `q / 2` colours. Set
  `LUMOS_NO_COLOUR=1` to turn it off. On the 87 golden pure-Laplace models the results are unchanged (objective to
  2e-14, standard errors to 2e-7) and the 20 slowest fits are 1.6 times faster (median).

# lumos 0.8.0

- `lumos_callback_quad_check()` no longer skips silently when there are no standard errors. It records the change of
  the objective, warns when the information matrix is not positive definite (the move cannot be measured in SE then),
  and warns when the estimates would move by more than `warn_se` SE or, without SE, the objective by more than `warn_f`.

* New functions for what libtorch lacks, all with gradients and recorded by `lumos_tape()`: `t_betainc()` (regularized
  incomplete beta, which libtorch does not have), `t_stdtr()` (Student t distribution function), and `t_gammainc()` /
  `t_gammaincc()` now also have the gradient in the shape `a` (libtorch's has none) and agree with `pgamma()` to
  about 1e-12 instead of 2e-9 (relative; they no longer call libtorch's). They are registered as libtorch
  operators (`lumos::betainc`, `lumos::gammainc`). Values match `pbeta()`, `pt()` and `pgamma()` to about 1e-12, the
  gradients match finite differences to 1e-7; a second derivative in a shape parameter stops with an error.
* New `lumos_index_select()` and `lumos_gather()`: indexing counted from 1 whose index values never go back to R, so a
  tape can take the index as an input. jaba.torch uses it for designs where units read different items, which were
  3 to 12 times slower with a one-hot product.
* New `lumos_halton()` in C++: any dimension (the R version stopped at 10) and 60 to 90 times faster, same points.
* The effective sample size in `lumos_draws()` summaries computes all autocovariances by FFT (exact, zero-padded):
  25 s to 0.9 s for 16 chains of 4000 draws and 100 parameters, same ESS to 1e-10.
* The unit-marginal engine keeps one pool of worker threads instead of starting threads on every call, and the
  batched samplers turn each step's results into R numbers in two calls: `lumos_draws()` takes 2 to 3 times less
  time on small models (2PL 27.9 s to 10.7 s), with the same draws.

# lumos 0.7.2

* Two outer samplers are kept: `lumos_chees_hmc()` (the default of `lumos_draws()`) and `lumos_batched_mala()`.
  `lumos_ghmc()` from 0.7.1 (with its `"meads"` adaptation and `persistent` option) is removed, and
  `lumos_draws(sampler = "ghmc")` / `"meads"` stop with a message. On four benchmark models (categorical DSEM,
  three-level categorical DSEM, 2PL, a three-layer flagship model; 3-5 seeds each) ChEES-HMC had the smallest
  seconds per 400 effective draws on every model and the smallest spread across seeds on the two large ones. GHMC
  was faster than MALA at the median but less stable on the hardest model (worst seed 1435 s vs 1100 s, largest
  R-hat 1.18 vs 1.12, mean error 0.21 vs 0.09 posterior SD) and on a target with a hard wall; MEADS was 2-4 times
  slower than ChEES-HMC. Memory was the same for all four.

# lumos 0.7.1

* New sampler `lumos_ghmc()`: generalized HMC (Horowitz 1991), one leapfrog step per iteration with a partial momentum
  refresh, so it costs about as much as MALA per iteration but keeps its direction across iterations. Two ways to tune
  it: `adapt = "dual_averaging"` (one step size for a target acceptance rate) and `adapt = "meads"` (Hoffman and
  Sountsov 2022: chains in folds, each fold tuned from a neighboring fold). The accept/reject step uses a fresh uniform
  value each iteration; `persistent = TRUE` uses Neal's (2020) persistent uniform value as in the MEADS paper.
* `lumos_draws(sampler = )` takes `"ghmc"` and `"meads"` besides `"chees_hmc"` and `"mala"`.

# lumos 0.7.0

* The estimation engines moved here from jaba.torch 0.4.6: `lumos_setup()`, `lumos_fit()` (`objective = "mml"`,
  `"map"`, `"laplace"`, `"elbo"`, `"iwae"`), `lumos_draws()` (preconditioned batched ChEES-HMC and MALA),
  `lumos_report()`, `lumos_units()`, `lumos_weak()`, `lumos_profile()`. They take a functional model (a list with
  `par`, `lj`, optional `prior`, `data`, `transform`) and do not depend on any model language.
* Two new modes of the C++ unit-marginal engine: `"unit_post"` (each unit's posterior mean and SD from the same
  adaptive nodes as the marginal) and `"unit_sir"` (one SIR draw per unit from given uniforms). Both run on several
  threads. `lumos_fit(units = TRUE)` and `lumos_draws(units = TRUE)` use them when the backend is `"cpp"`, and fall
  back to the R path if a model cannot use them. They give the R path's numbers (relative difference about 1e-13)
  much faster: on a 2PL with N = 2000, `units = TRUE` adds 0.09 s instead of 10.3 s; on a three-layer model
  (N = 300, a `laplace()` layer) 0.01 s instead of 24.4 s. `options(lumos.unit_cpp = FALSE)` keeps the R path.
  The IWVI path (`embedding = "learned"`, `refine = "one_step"`) uses them too: the finite-difference passes run
  on the MML engine's own nodes (4D, N = 300: 10.7 s -> 4.2 s, same numbers to 5e-13).
* No dependency on jaba.ir.

# lumos 0.6.5

* `lumos_lpdf()` and `lumos_links()`: the density and link tables used by jaba.torch's compiler.
