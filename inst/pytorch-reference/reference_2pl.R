# Writes the data and the lumos results that reference_2pl.py reads.
# Usage: Rscript reference_2pl.R <N> [threads]     (N = 2000 in the recorded run)
suppressMessages({
  library(torch)
  library(lumos)
})
args <- commandArgs(TRUE)
N <- if (length(args) >= 1L) as.integer(args[1]) else 2000L
threads <- if (length(args) >= 2L) as.integer(args[2]) else 1L
J <- 20L

set.seed(11)
a <- exp(rnorm(J, 0, 0.3))
b <- rnorm(J)
th <- rnorm(N)
y <- matrix(as.numeric(runif(N * J) < plogis(outer(th, a) - matrix(b, N, J, byrow = TRUE))), N, J)
write.table(y, sprintf("y_%d.csv", N), row.names = FALSE, col.names = FALSE, sep = ",")

f64 <- function(v) torch_tensor(v, dtype = torch_float64())$clone()
model <- list(d = 1L, points = 15L, par = list(la = f64(rep(0, J)), b = f64(rep(0, J))), data = list(y = f64(y)),
  lj = function(par, u, dat) {
    eta <- par$la$exp() * u - par$b                       # u [n, Q, 1], eta [n, Q, J]
    (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
  })
setup <- lumos_setup(model)
t1 <- system.time(fit <- lumos_fit(setup, se = FALSE, threads = threads))
cat(sprintf("lumos N=%d threads=%d backend=%s value=%.10f convergence=%s elapsed=%.2f s\n", N, threads, fit$backend,
  fit$value, fit$convergence, t1[3]))
writeLines(sprintf("%.17g", c(fit$value, lumos_pack(fit$par))), sprintf("lumos_opt_%d.txt", N))
t2 <- system.time(fit_se <- lumos_fit(setup, se = TRUE, threads = threads))
cat(sprintf("with standard errors: elapsed=%.2f s, se[1:3] = %s\n", t2[3], paste(signif(fit_se$se[1:3], 8), collapse = " ")))
writeLines(sprintf("%.17g", fit_se$se), sprintf("lumos_se_%d.txt", N))
