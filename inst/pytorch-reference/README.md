# A PyTorch reference for the unit-marginal engine

lumos is built on the libtorch that R `torch` ships. This folder holds an independent program, written in
Python with `torch.func`, that computes the same objective as the lumos unit-marginal engine: the marginal
log-likelihood of a 2PL by per-unit adaptive Gauss-Hermite quadrature (Newton mode search per person, then 15
nodes scaled by the curvature at the mode). It is here so that the numbers of lumos can be checked by anyone
with PyTorch, without reading the C++.

## Run

```sh
Rscript reference_2pl.R 2000 1      # writes y_2000.csv, lumos_opt_2000.txt, lumos_se_2000.txt
python reference_2pl.py 2000 1      # reads them, prints the comparison
```

## Recorded results

One machine (macOS arm64), R torch 0.16.3 with libtorch 2.7.1, PyTorch 2.10.0, scipy 1.15.3, 2026-12-24.
2000 persons, 20 items, 1 thread.

| Quantity | lumos (C++ engine) | PyTorch (`torch.func`) |
|---|---|---|
| Objective at the lumos optimum | 24424.0948795191 | 24424.0948795191 (difference -7.3e-12) |
| Objective at its own optimum (L-BFGS-B from zeros) | 24424.0948795191 | 24424.0948819846 (2.5e-06 higher, 14 evaluations) |
| Largest difference between the two parameter vectors | | 7.0e-05 |
| Standard errors, largest relative difference | | 6.2e-05 |
| Whole fit | 0.29 s | 0.56 s |
| Standard errors on top of the fit | 0.07 s | 1.84 s (two dense Hessians) |

The test `tests/testthat/test-pytorch-reference.R` fits the same data and compares the objective with the
PyTorch value above.

## What this does and does not show

- The two programs agree on the objective to 12 digits at the same parameters, so the quadrature, the mode
  search and the log-determinant term of lumos are the ones an independent implementation gives.
- The timing is one model on one machine, with a PyTorch script that was not tuned, on CPU. It says nothing about
  GPU, where a fully batched `vmap` may well be faster and where the thread-per-chunk design of lumos does not
  help.
- Only this one model is covered. Shared Laplace layers, CVI, discrete classes, multi-dimensional quadrature and
  the samplers have no PyTorch reference yet.
