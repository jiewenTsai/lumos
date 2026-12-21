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
