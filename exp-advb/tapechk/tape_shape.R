# Can one lumos tape, recorded at n = 100, be replayed at another n and S with the data as an input?
.libPaths(c("<scratch>/os/lib35", .libPaths()))
suppressMessages(library(torch))
library(lumos)
torch_set_num_threads(1L)
cat("lumos", as.character(packageVersion("lumos")), " torch", as.character(packageVersion("torch")), "\n")
dt <- torch_float64()
tt <- \(x) torch_tensor(x, dtype = dt)
set.seed(1)
J <- 6L
load <- tt(matrix(rnorm(J * 2L), J, 2L))

# the engine's function, flat calling convention (lumos_tape takes a list of tensors)
lj <- function(par, u, dat) {
  eta <- torch_einsum("nsk,jk->nsj", list(u, load * par$a$unsqueeze(2L))) - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
}
lj_flat <- function(a, b, u, y) lj(list(a = a, b = b), u, list(y = y))

make <- function(n, S, seed) {
  set.seed(seed)
  list(a = tt(runif(J, 0.5, 1.5))$requires_grad_(TRUE), b = tt(rnorm(J))$requires_grad_(TRUE),
    u = tt(array(rnorm(n * S * 2L), c(n, S, 2L)))$requires_grad_(TRUE), y = tt(matrix(rbinom(n * J, 1L, 0.5), n, J)))
}
num <- \(t) as.numeric(t$detach())
md <- \(x, y) if (length(x) != length(y)) NA_real_ else max(abs(x - y))

# value, first derivatives (a, b, u), second derivatives through the gradient graph
derivs <- function(h, x) {
  v <- h(x$a, x$b, x$u, x$y)
  g <- autograd_grad(v$sum(), list(x$a, x$b, x$u), create_graph = TRUE)
  q <- g[[3L]]$pow(2)$sum() + g[[1L]]$pow(2)$sum()          # a scalar function of the gradient
  gg <- autograd_grad(q, list(x$a, x$b, x$u), create_graph = TRUE)
  huu <- autograd_grad(g[[3L]][, , 1L]$sum(), list(x$u), retain_graph = TRUE)[[1L]]   # d2/du du_1
  ggg <- autograd_grad(gg[[1L]]$sum(), list(x$a, x$u))      # third order
  list(shape = paste(v$shape, collapse = "x"), v = num(v), ga = num(g[[1L]]), gb = num(g[[2L]]), gu = num(g[[3L]]),
    gga = num(gg[[1L]]), ggb = num(gg[[2L]]), ggu = num(gg[[3L]]), huu = num(huu), ggga = num(ggg[[1L]]), gggu = num(ggg[[2L]]))
}
compare <- function(tape, f, n, S, seed, label) {
  x <- make(n, S, seed)
  r <- tryCatch(derivs(tape, x), error = function(e) conditionMessage(e))
  if (is.character(r)) {
    cat(sprintf("%-34s n=%3d S=%2d  ERROR: %s\n", label, n, S, gsub("\n", " | ", substr(r, 1, 300))))
    return(invisible(NULL))
  }
  e <- derivs(f, x)
  k <- setdiff(names(e), "shape")
  d <- vapply(k, \(nm) md(r[[nm]], e[[nm]]), 0)
  cat(sprintf("%-34s n=%3d S=%2d  out %s (eager %s)  max|diff|: %s\n", label, n, S, r$shape, e$shape,
    paste(sprintf("%s=%.2e", k, d), collapse = " ")))
  invisible(d)
}
grid <- list(c(100L, 5L), c(37L, 5L), c(37L, 3L), c(100L, 1L), c(1L, 7L), c(250L, 16L))

cat("\n== A. the engine's lj, recorded at n = 100, S = 5 ==\n")
x0 <- make(100L, 5L, 10L)
tp <- lumos_tape(lj_flat, list(x0$a, x0$b, x0$u, x0$y))
print(tp)
cat(paste0("  ", attr(tp, "ops")), sep = "\n")
for (g in grid) compare(tp, lj_flat, g[1L], g[2L], 20L + g[1L] + g[2L], "A lj")

cat("\n== A2. same tape under no-grad and with float32 / wrong-shape inputs ==\n")
x <- make(37L, 3L, 99L)
v1 <- with_no_grad(tp(x$a, x$b, x$u, x$y))
cat("no-grad replay n=37 S=3: requires_grad =", v1$requires_grad, " max|diff| =", md(num(v1), num(lj_flat(x$a, x$b, x$u, x$y))), "\n")
r <- tryCatch(tp(x$a, x$b, x$u, make(36L, 3L, 1L)$y), error = function(e) conditionMessage(e))
cat("y with 36 rows against u with 37:", if (is.character(r)) substr(gsub("\n", " | ", r), 1, 200) else "NO ERROR", "\n")

cat("\n== B. variants that might bake the shape in; all recorded at n = 100, S = 5 ==\n")
variants <- list(
  "B1 reshape(c(n,S)) from u$shape" = function(a, b, u, y) {
    n <- u$shape[1L]
    S <- u$shape[2L]
    lj_flat(a, b, u, y)$reshape(c(n, S))
  },
  "B2 reshape(c(-1,S)) S from shape" = function(a, b, u, y) lj_flat(a, b, u, y)$reshape(c(-1L, u$shape[2L])),
  "B3 reshape(c(n,-1)) n from shape" = function(a, b, u, y) lj_flat(a, b, u, y)$reshape(c(u$shape[1L], -1L)),
  "B4 view(c(n,M,K)) as advb_chunk" = function(a, b, u, y) lj_flat(a, b, u, y)$reshape(c(u$shape[1L], 1L, u$shape[2L]))$sum(dim = 2L),
  "B5 expand(c(n,S,J)) explicit" = function(a, b, u, y) {
    yy <- y$unsqueeze(2L)$expand(c(u$shape[1L], u$shape[2L], J))
    eta <- torch_einsum("nsk,jk->nsj", list(u, load * a$unsqueeze(2L))) - b
    (yy * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
  },
  "B6 expand(c(-1,S,-1))" = function(a, b, u, y) {
    yy <- y$unsqueeze(2L)$expand(c(-1L, u$shape[2L], -1L))
    eta <- torch_einsum("nsk,jk->nsj", list(u, load * a$unsqueeze(2L))) - b
    (yy * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
  },
  "B7 expand_as(eta)" = function(a, b, u, y) {
    eta <- torch_einsum("nsk,jk->nsj", list(u, load * a$unsqueeze(2L))) - b
    (y$unsqueeze(2L)$expand_as(eta) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
  },
  "B8 + torch_zeros(c(n,S))" = function(a, b, u, y) lj_flat(a, b, u, y) + torch_zeros(c(u$shape[1L], u$shape[2L]), dtype = dt),
  "B9 + torch_zeros_like(u[,,1])" = function(a, b, u, y) lj_flat(a, b, u, y) + torch_zeros_like(u[, , 1L]),
  "B10 u[, , 1] and u[, 1, ]" = function(a, b, u, y) lj_flat(a, b, u, y) + u[, , 1L] * u[, 1L, 2L]$unsqueeze(2L),
  "B11 narrow(1, 1, n)" = function(a, b, u, y) lj_flat(a, b, u$narrow(1L, 1L, u$shape[1L]), y),
  "B12 u[1:n, , ] slice" = function(a, b, u, y) lj_flat(a, b, u[1:u$shape[1L], , ], y),
  "B13 mean over S (dim)" = function(a, b, u, y) lj_flat(a, b, u, y)$mean(dim = 2L, keepdim = TRUE)$expand(c(-1L, 4L)),
  "B14 sum / S (S read in R)" = function(a, b, u, y) lj_flat(a, b, u, y)$sum(dim = 2L, keepdim = TRUE) / u$shape[2L],
  "B15 logsumexp - log(S)" = function(a, b, u, y) torch_logsumexp(lj_flat(a, b, u, y), dim = 2L) - log(u$shape[2L]),
  "B16 index by arange(n)" = function(a, b, u, y) lj_flat(a, b, u, y)[torch_arange(1L, u$shape[1L], dtype = torch_long()), ],
  "B17 index_add by id tensor" = function(a, b, u, y) {
    id <- torch_tensor(rep(1:10, length.out = u$shape[1L]), dtype = torch_long())
    torch_zeros(c(10L, u$shape[2L]), dtype = dt)$index_add(1L, id, lj_flat(a, b, u, y))
  },
  "B18 matmul instead of einsum" = function(a, b, u, y) {
    eta <- torch_matmul(u, (load * a$unsqueeze(2L))$t()) - b
    (y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
  },
  "B19 flatten + unflatten" = function(a, b, u, y) lj_flat(a, b, u, y)$flatten()$unflatten(1L, c(u$shape[1L], u$shape[2L])),
  "B20 permute + contiguous + t" = function(a, b, u, y) lj_flat(a, b, u, y)$t()$contiguous()$permute(c(2L, 1L))
)
for (nm in names(variants)) {
  f <- variants[[nm]]
  t1 <- tryCatch(lumos_tape(f, list(x0$a, x0$b, x0$u, x0$y)), error = function(e) conditionMessage(e))
  if (is.character(t1)) {
    cat(sprintf("%-34s RECORDING FAILED: %s\n", nm, substr(gsub("\n", " | ", t1), 1, 300)))
    next
  }
  cat(sprintf("-- %s: %d ops, %d consts\n", nm, attr(t1, "n_ops"), attr(t1, "n_consts")))
  for (g in grid[1:3]) compare(t1, f, g[1L], g[2L], 40L + g[1L] + g[2L], nm)
}

cat("\n== C. operators of tape A that carry non-tensor arguments ==\n")
cat("(printed as 'other'; their values are stored as recorded)\n")
cat(paste0("  ", grep("other", attr(tp, "ops"), value = TRUE)), sep = "\n")
