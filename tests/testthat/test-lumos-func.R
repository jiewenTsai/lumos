# Function transforms (src/lumos_core.cpp, src/lumos_func.cpp, R/torch_func.R)

skip_if_no_ad <- function() {
  skip_if_not(torch::torch_is_installed(), "torch not installed")
  skip_if_not(lumos_ad_available(), "lumos built without the function transforms or against another torch")
}
f64 <- function(x) torch::torch_tensor(x, dtype = torch::torch_float64())
maxabs <- function(a, b) as.numeric((a - b)$abs()$max())

# f(x) = sum(tanh(A x)): grad = A' (1 - t^2), Hessian = A' diag(-2 t (1 - t^2)) A
set.seed(1)
A <- f64(matrix(rnorm(12), 3, 4))
f <- function(x) torch::torch_tanh(torch::torch_matmul(A, x))$sum()
F <- function(x) torch::torch_tanh(torch::torch_matmul(A, x))
g_true <- function(x) { t <- F(x); torch::torch_matmul(A$t(), 1 - t^2) }
H_true <- function(x) { t <- F(x); torch::torch_matmul(A$t() * (-2 * t * (1 - t^2)), A) }
J_true <- function(x) (1 - F(x)^2)$unsqueeze(2) * A
x0 <- f64(rnorm(4))
X <- f64(matrix(rnorm(20), 5, 4))

test_that("grad, grad_and_value and argnums", {
  skip_if_no_ad()
  expect_lt(maxabs(lumos_grad(f)(x0), g_true(x0)), 1e-12)
  gv <- lumos_grad_and_value(f)(x0)
  expect_equal(as.numeric(gv$value), as.numeric(f(x0)))
  h <- function(a, x) (a * x)$sum()^2
  a0 <- f64(c(1, 2, 3, 4))
  expect_lt(maxabs(lumos_grad(h, argnums = 2L)(a0, x0), (a0 * x0)$sum() * a0 * 2), 1e-12)  # not 2 * <0-dim double>: R torch gives float32
})

test_that("jvp, vjp and hvp", {
  skip_if_no_ad()
  v <- f64(c(1, 0, -1, 2))
  expect_lt(maxabs(lumos_jvp(F, x0, v)$jvp, torch::torch_matmul(J_true(x0), v)), 1e-12)
  vj <- lumos_vjp(F, x0)
  u <- f64(c(1, -1, 0.5))
  expect_lt(maxabs(vj$vjp_fn(u), torch::torch_matmul(J_true(x0)$t(), u)), 1e-12)
  expect_lt(maxabs(lumos_hvp(f, x0, v), torch::torch_matmul(H_true(x0), v)), 1e-12)
  r <- lumos_jvp(function(x) (x^3)$sum(), f64(c(1, 2, 3)), f64(c(1, 0, 1)))
  expect_equal(as.numeric(r$jvp), 30)
})

test_that("jacrev, jacfwd and hessian match the closed form", {
  skip_if_no_ad()
  expect_lt(maxabs(lumos_jacrev(F)(x0), J_true(x0)), 1e-12)
  expect_lt(maxabs(lumos_jacfwd(F)(x0), J_true(x0)), 1e-12)
  expect_equal(lumos_jacfwd(F)(x0)$shape, c(3L, 4L))
  expect_lt(maxabs(lumos_hessian(f)(x0), H_true(x0)), 1e-12)
})

test_that("transforms compose: vmap over grad, jacobians and hessian; grad of grad", {
  skip_if_no_ad()
  rows <- function(fun) torch::torch_stack(lapply(seq_len(5), \(i) fun(X[i, ])))
  expect_lt(maxabs(lumos_vmap(lumos_grad(f))(X), rows(g_true)), 1e-12)
  expect_lt(maxabs(lumos_vmap(lumos_jacrev(F))(X), rows(J_true)), 1e-12)
  expect_lt(maxabs(lumos_vmap(lumos_jacfwd(F))(X), rows(J_true)), 1e-12)
  expect_lt(maxabs(lumos_vmap(lumos_hessian(f))(X), rows(H_true)), 1e-11)
  gg <- lumos_grad(function(z) lumos_grad(function(y) (y^3)$sum())(z)$sum())(f64(c(0.1, 0.3)))
  expect_equal(as.numeric(gg), c(0.6, 1.8), tolerance = 1e-12)
  expect_lt(maxabs(lumos_jacrev(lumos_grad(f))(x0), H_true(x0)), 1e-12)
})

test_that("vmap batches a per-example function and handles unbatched arguments", {
  skip_if_no_ad()
  M <- f64(matrix(c(1, 2, 3, 4), 2))
  Z <- f64(matrix(1:6, 3, 2))
  g <- lumos_vmap(function(z, M) torch::torch_matmul(M, z)$sum(), in_dims = c(1L, NA))
  expect_equal(as.numeric(g(Z, M)), as.numeric(torch::torch_matmul(Z, M$t())$sum(2)))
})

test_that("unit Hessians match the closed form and allow a third derivative", {
  skip_if_no_ad()
  set.seed(2)
  N <- 200L; d <- 3L
  B <- torch::torch_tensor(matrix(rnorm(d * d), d), dtype = torch::torch_float64(), requires_grad = TRUE)
  w <- f64(runif(N))
  Xu <- torch::torch_randn(N, d, dtype = torch::torch_float64(), requires_grad = TRUE)
  fsum <- function(X) (torch::nnf_softplus(torch::torch_matmul(X, B$t()))$sum(2) + 0.5 * w * (X^2)$sum(2))$sum()
  H <- lumos_unit_hessian(fsum, create_graph = TRUE)(Xu)
  s <- torch::torch_sigmoid(torch::torch_matmul(Xu$detach(), B$detach()$t()))
  Ht <- torch::torch_einsum("nk,ki,kj->nij", list(s * (1 - s), B$detach(), B$detach())) +
    w$view(c(N, 1, 1)) * torch::torch_eye(d, dtype = torch::torch_float64())
  expect_lt(maxabs(H$detach(), Ht), 1e-12)
  gB <- torch::autograd_grad(torch::torch_logdet(H)$sum(), B)[[1]]
  g <- torch::autograd_grad(fsum(Xu), Xu, create_graph = TRUE)[[1]]
  H2 <- torch::torch_stack(lapply(seq_len(d), \(k) torch::autograd_grad(g[, k]$sum(), Xu, retain_graph = TRUE,
    create_graph = TRUE)[[1]]), 3)
  gB2 <- torch::autograd_grad(torch::torch_logdet(H2)$sum(), B)[[1]]
  expect_lt(maxabs(gB, gB2), 1e-10)
  # the same blocks from vmap(hessian(f_i))
  # tensor first: `0.5 * wi` would turn 0.5 into a [1] tensor and the output into shape [1]
  fi <- function(x, wi) torch::nnf_softplus(torch::torch_matmul(B$detach(), x))$sum() + wi * (x^2)$sum() * 0.5
  Hv <- lumos_vmap(lumos_hessian(fi), in_dims = c(1L, 1L))(Xu$detach()[1:20, ], w[1:20])
  expect_lt(maxabs(Hv, Ht[1:20, , ]), 1e-12)
})

test_that("unit Jacobians match the closed form", {
  skip_if_no_ad()
  C <- f64(matrix(rnorm(8), 2, 4))
  fn <- function(X) torch::torch_tanh(torch::torch_matmul(X, C$t()))
  J <- lumos_unit_jacobian(fn)(X)
  expect_equal(J$shape, c(5L, 2L, 4L))
  expect_lt(maxabs(J, (1 - fn(X)^2)$unsqueeze(3) * C$unsqueeze(1)), 1e-12)
})

test_that("levels are closed after an error", {
  skip_if_no_ad()
  expect_error(lumos_with_vmap(2L, function(lv) stop("boom")), "boom")
  expect_error(lumos_grad(function(x) stop("boom"))(x0), "boom")
  expect_error(lumos_jvp(function(x) stop("boom"), x0, x0), "boom")
  expect_error(lumos_grad(function(x) x * 2)(x0), "scalar")
  expect_equal(.Call(lumos:::C_lumos_depth), 0L)
  expect_lt(maxabs(lumos_grad(f)(x0), g_true(x0)), 1e-12)
})

test_that("constant outputs and linear Hessians return exact zeros instead of crashing", {
  skip_if_no_ad()
  c0 <- f64(3.5)
  c_vec <- f64(c(1.0, 2.0, 3.0))
  a_lin <- f64(c(2.0, -1.0, 0.5, 4.0))
  v <- f64(c(1, 0, -1, 2))
  z4 <- torch::torch_zeros(4L, dtype = torch::torch_float64())
  z44 <- torch::torch_zeros(c(4L, 4L), dtype = torch::torch_float64())

  expect_lt(maxabs(lumos_grad(function(x) c0)(x0), z4), 1e-14)
  expect_lt(maxabs(lumos_jvp(function(x) c_vec, x0, v)$jvp, torch::torch_zeros(3L, dtype = torch::torch_float64())), 1e-14)
  expect_lt(maxabs(lumos_vjp(function(x) c_vec, x0)$vjp_fn(f64(c(1, 1, 1))), z4), 1e-14)
  expect_lt(maxabs(lumos_jacfwd(function(x) c_vec)(x0), torch::torch_zeros(c(3L, 4L), dtype = torch::torch_float64())), 1e-14)
  expect_lt(maxabs(lumos_jacrev(function(x) c_vec)(x0), torch::torch_zeros(c(3L, 4L), dtype = torch::torch_float64())), 1e-14)
  expect_lt(maxabs(lumos_hessian(function(x) (a_lin * x)$sum())(x0), z44), 1e-14)
})

test_that("nested forward-mode AD (jvp of jvp and jacfwd of jacfwd) matches closed form", {
  skip_if_no_ad()
  v1 <- f64(c(1, -0.5, 0.25, 2))
  v2 <- f64(c(-0.3, 1.2, 0.7, -1))
  # d/dt2 (d/dt1 f(x + t1 v1 + t2 v2)) = v2^T H(x) v1
  dd <- lumos_jvp(function(z) lumos_jvp(f, z, v1)$jvp, x0, v2)$jvp
  ref_dd <- (v2 * torch::torch_matmul(H_true(x0), v1))$sum()
  expect_lt(abs(as.numeric(dd) - as.numeric(ref_dd)), 1e-11)

  # jacfwd(jacfwd(f)) == H_true(x0)
  H_ff <- lumos_jacfwd(lumos_jacfwd(f))(x0)
  expect_lt(maxabs(H_ff, H_true(x0)), 1e-11)
})

test_that("negative dims, NULL in_dims, multi-output jvp/vmap, 1D unit_jacobian, and with_no_grad unit_hessian", {
  skip_if_no_ad()
  M <- f64(matrix(c(1, 2, 3, 4), 2))
  Z <- f64(matrix(1:6, 3, 2))
  # Negative in_dims and NULL unbatched dim
  g_neg <- lumos_vmap(function(z, M) torch::torch_matmul(M, z), in_dims = list(-2L, NULL), out_dims = -1L)
  out_neg <- g_neg(Z, M)
  expect_equal(out_neg$shape, c(2L, 3L))
  expect_lt(maxabs(out_neg, torch::torch_matmul(M, Z$t())), 1e-12)

  # in_dims length mismatch errors cleanly
  expect_error(lumos_vmap(function(a, b) a + b, in_dims = c(1L, 1L, 1L))(Z, Z), "length")

  # Multi-output jvp
  v <- f64(c(1, 0, -1, 2))
  r_multi <- lumos_jvp(function(x) list(a = F(x), b = (x^2)$sum()), x0, v)
  expect_lt(maxabs(r_multi$jvp$a, torch::torch_matmul(J_true(x0), v)), 1e-12)
  expect_lt(abs(as.numeric(r_multi$jvp$b) - as.numeric((2 * x0 * v)$sum())), 1e-12)

  # 1D output [N] for lumos_unit_jacobian
  fn1d <- function(X) (X^2)$sum(2)
  J1d <- lumos_unit_jacobian(fn1d)(X)
  expect_equal(J1d$shape, c(5L, 4L))
  expect_lt(maxabs(J1d, 2 * X), 1e-12)

  # lumos_unit_hessian inside with_no_grad
  fsum_q <- function(X) (X^3)$sum()
  H_ng <- torch::with_no_grad({
    lumos_unit_hessian(fsum_q)(X)
  })
  expect_equal(H_ng$shape, c(5L, 4L, 4L))
  expect_lt(maxabs(H_ng[, 1, 1], 6 * X[, 1]), 1e-12)
})

test_that("has_aux, vector argnums, and vmap chunk_size work accurately", {
  skip_if_no_ad()
  a0 <- f64(c(1.0, -2.0, 0.5))
  b0 <- f64(c(0.3, 1.5, -0.7))

  # 1) has_aux = TRUE in grad and grad_and_value
  f_aux <- function(a, b) {
    s <- (a * b)$sum()
    list(s^2, list(dot = s, norm_a = (a^2)$sum()))
  }
  r_gv <- lumos_grad_and_value(f_aux, argnums = c(1L, 2L), has_aux = TRUE)(a0, b0)
  s_ref <- (a0 * b0)$sum()
  expect_equal(as.numeric(r_gv$value), as.numeric(s_ref^2), tolerance = 1e-12)
  expect_equal(as.numeric(r_gv$aux$dot), as.numeric(s_ref), tolerance = 1e-12)
  expect_lt(maxabs(r_gv$grad[[1L]], s_ref * b0 * 2), 1e-12)
  expect_lt(maxabs(r_gv$grad[[2L]], s_ref * a0 * 2), 1e-12)

  r_g <- lumos_grad(f_aux, argnums = 1L, has_aux = TRUE)(a0, b0)
  expect_lt(maxabs(r_g$grad, s_ref * b0 * 2), 1e-12)
  expect_equal(as.numeric(r_g$aux$norm_a), as.numeric((a0^2)$sum()), tolerance = 1e-12)

  # 2) Vector argnums in jacrev and jacfwd (2-block cross Jacobian)
  g2 <- function(a, b) torch::torch_tanh(a * b + a^2)
  jr <- lumos_jacrev(g2, argnums = c(1L, 2L))(a0, b0)
  jf <- lumos_jacfwd(g2, argnums = c(1L, 2L))(a0, b0)
  expect_length(jr, 2L)
  expect_length(jf, 2L)
  expect_lt(maxabs(jr[[1L]], jf[[1L]]), 1e-12)
  expect_lt(maxabs(jr[[2L]], jf[[2L]]), 1e-12)
  expect_lt(maxabs(jr[[1L]], lumos_jacrev(g2, argnums = 1L)(a0, b0)), 1e-12)
  expect_lt(maxabs(jr[[2L]], lumos_jacrev(g2, argnums = 2L)(a0, b0)), 1e-12)

  # 3) lumos_vmap chunk_size matches unchunked on non-divisible batch (B = 7, chunk_size = 3)
  set.seed(14)
  X7 <- f64(matrix(rnorm(28), 7, 4))
  ref_v <- lumos_vmap(lumos_grad(f))(X7)
  chk_v <- lumos_vmap(lumos_grad(f), chunk_size = 3L)(X7)
  expect_lt(maxabs(chk_v, ref_v), 1e-12)

  # chunk_size with named list output and out_dims = -1L
  f_pair <- function(x) list(g = lumos_grad(f)(x), v = f(x))
  ref_p <- lumos_vmap(f_pair, out_dims = list(1L, 1L))(X7)
  chk_p <- lumos_vmap(f_pair, out_dims = list(1L, 1L), chunk_size = 2L)(X7)
  expect_lt(maxabs(chk_p$g, ref_p$g), 1e-12)
  expect_lt(maxabs(chk_p$v, ref_p$v), 1e-12)
})

test_that("3rd-order tensor, 2PL cross-Hessian, bijector Jacobians, and linalg inside vmap", {
  skip_if_no_ad()
  # 1) 3rd-order derivative tensor via jacfwd(hessian(f))
  set.seed(101)
  A3 <- f64(matrix(rnorm(6), 2, 3))
  x3 <- f64(c(0.2, -0.5, 0.7))
  f_t3 <- function(x) torch::torch_tanh(torch::torch_matmul(A3, x))$sum()
  T3 <- lumos_jacfwd(lumos_hessian(f_t3))(x3)
  expect_equal(T3$shape, c(3L, 3L, 3L))
  t3 <- torch::torch_tanh(torch::torch_matmul(A3, x3))
  d3 <- -2 * (1 - t3^2) * (1 - 3 * t3^2)
  T3_ref <- torch::torch_einsum("m,mi,mj,mk->ijk", list(d3, A3, A3, A3))
  expect_lt(maxabs(T3, T3_ref), 1e-11)

  # 2) 2PL IRT cross-Hessian d^2 ell / (d u d theta) via vector argnums
  set.seed(102)
  N <- 30L; J <- 6L
  Y <- f64(matrix(rbinom(N * J, 1, 0.5), N, J))
  u0 <- f64(rnorm(N, sd = 0.5))
  a0 <- f64(runif(J, 0.5, 1.8))
  b0 <- f64(rnorm(J, sd = 0.5))
  ell <- function(u, a, b) {
    eta <- u$unsqueeze(2) * a$unsqueeze(1) - b$unsqueeze(1)
    (Y * eta - torch::nnf_softplus(eta))$sum() - (u^2)$sum() * 0.5
  }
  g_u <- lumos_grad(ell, argnums = 1L)
  H_cross <- lumos_jacrev(g_u, argnums = c(2L, 3L))(u0, a0, b0)
  expect_equal(H_cross[[1L]]$shape, c(N, J))
  expect_equal(H_cross[[2L]]$shape, c(N, J))
  eps <- 1e-6
  da <- torch::torch_zeros_like(a0); da[1] <- eps
  fd_a1 <- (g_u(u0, a0 + da, b0) - g_u(u0, a0 - da, b0)) / (2 * eps)
  expect_lt(maxabs(H_cross[[1L]][, 1], fd_a1), 1e-7)

  # 3) Bijector log-abs-det Jacobians match t_slogdet(lumos_jacrev)
  z4 <- f64(c(-0.8, 0.3, 1.1, -0.2))
  for (bij in list(lumos_bijector_pos, lumos_bijector_unit, lumos_bijector_ordered)) {
    out <- bij(z4)
    J_b <- lumos_jacrev(function(z) bij(z)$x)(z4)
    expect_lt(abs(as.numeric(t_slogdet(J_b)[[2L]]) - as.numeric(out$jac)), 1e-11)
  }
  out_s <- lumos_bijector_simplex(z4)
  J_s <- lumos_jacrev(function(z) lumos_bijector_simplex(z)$x[1:4])(z4)
  expect_lt(abs(as.numeric(t_slogdet(J_s)[[2L]]) - as.numeric(out_s$jac)), 1e-11)

  # 4) New linalg wrappers inside lumos_vmap + lumos_grad
  set.seed(105)
  B <- 4L; d <- 3L
  M <- f64(array(rnorm(B * d * d), c(B, d, d)))
  Am <- torch::torch_matmul(M, M$transpose(2, 3)) + torch::torch_eye(d, dtype = torch::torch_float64())$unsqueeze(1) * 0.5
  rhs <- f64(array(rnorm(B * d * 2), c(B, d, 2)))
  fn_la <- function(Ai, bi) {
    L <- t_cholesky_ex(Ai)[[1L]]
    x <- t_solve_triangular(L, bi, upper = FALSE)
    (x^2)$sum() + t_slogdet(Ai)[[2L]] + t_eigvalsh(Ai)$sum()
  }
  grads <- lumos_vmap(lumos_grad(fn_la, argnums = 1L), in_dims = c(1L, 1L))(Am, rhs)
  expect_equal(grads$shape, c(B, d, d))
  expect_true(all(is.finite(as.numeric(grads))))
})

test_that("vmap randomness, nested 2D vmap, chunk_size edge cases, d=1 unit_hessian, and nested error cleanup", {
  skip_if_no_ad()
  set.seed(106)
  X4 <- f64(matrix(rnorm(12), 4, 3))

  # randomness modes
  expect_error(lumos_vmap(function(x) x + torch::torch_randn_like(x), randomness = "error")(X4))
  r_same <- lumos_vmap(function(x) torch::torch_randn_like(x), randomness = "same")(X4)
  expect_equal(maxabs(r_same[1, ], r_same[2, ]), 0)
  r_diff <- lumos_vmap(function(x) torch::torch_randn_like(x), randomness = "different")(X4)
  expect_gt(maxabs(r_diff[1, ], r_diff[2, ]), 1e-6)

  # nested 2D vmap
  P <- f64(matrix(rnorm(6), 3, 2))
  Q <- f64(matrix(rnorm(8), 4, 2))
  dist2 <- lumos_vmap(function(p) lumos_vmap(function(q) ((p - q)^2)$sum())(Q))(P)
  expect_equal(dist2$shape, c(3L, 4L))
  expect_lt(maxabs(dist2, ((P$unsqueeze(2) - Q$unsqueeze(1))^2)$sum(3)), 1e-12)

  # chunk_size = 1 and chunk_size > B, plus vmap(grad(..., has_aux = TRUE))
  g_ref <- lumos_vmap(lumos_grad(function(x) (x^2)$sum()))(X4)
  expect_lt(maxabs(lumos_vmap(lumos_grad(function(x) (x^2)$sum()), chunk_size = 1L)(X4), g_ref), 1e-14)
  expect_lt(maxabs(lumos_vmap(lumos_grad(function(x) (x^2)$sum()), chunk_size = 99L)(X4), g_ref), 1e-14)
  r_va <- lumos_vmap(lumos_grad(function(x) list((x^3)$sum(), (x^2)$sum()), has_aux = TRUE))(X4)
  expect_lt(maxabs(r_va$grad, 3 * X4^2), 1e-12)
  expect_lt(maxabs(r_va$aux, (X4^2)$sum(2)), 1e-12)

  # unit_hessian with d = 1 and N = 1
  X1 <- f64(matrix(c(-1.0, 0.0, 1.0, 2.0), 4, 1))
  H1 <- lumos_unit_hessian(function(X) torch::nnf_softplus(X)$sum())(X1)
  expect_equal(H1$shape, c(4L, 1L, 1L))
  expect_lt(maxabs(H1$squeeze(3), torch::torch_sigmoid(X1) * (1 - torch::torch_sigmoid(X1))), 1e-12)
  H11 <- lumos_unit_hessian(function(X) (X^4)$sum())(f64(matrix(0.5, 1, 1)))
  expect_equal(H11$shape, c(1L, 1L, 1L))
  expect_lt(abs(as.numeric(H11) - 3.0), 1e-12)

  # Error inside nested vmap(jvp(grad(...))) leaves depth and jvp_nesting clean
  expect_error(
    lumos_vmap(function(v) lumos_jvp(lumos_grad(function(z) stop("nested boom")), f64(c(0.1, 0.2)), v)$jvp)(f64(diag(2))),
    "nested boom"
  )
  expect_equal(.Call(lumos:::C_lumos_depth), 0L)
  expect_equal(lumos:::.lumos_state$jvp_nesting, 0L)
})

test_that("lumos_batched_grad matches a loop of autograd_grad (Hessian rows, with and without create_graph)", {
  skip_if_not_installed("torch")
  x <- torch::torch_tensor(c(0.3, -0.2, 0.5, 1.1), dtype = torch::torch_float64(), requires_grad = TRUE)
  f <- torch::torch_sum(torch::torch_exp(x) * torch::torch_sin(x$flip(1L))) + torch::torch_sum(x^3)
  g <- torch::autograd_grad(f, x, create_graph = TRUE)[[1]]
  E <- torch::torch_eye(4, dtype = torch::torch_float64())[c(1, 3), ]
  hb <- lumos_batched_grad(g, x, E)
  hl <- torch::torch_stack(lapply(1:2, function(b) torch::autograd_grad(g, x, E[b, ], retain_graph = TRUE)[[1]]))
  expect_equal(as.matrix(hb), as.matrix(hl), tolerance = 1e-13)
  # create_graph：結果還能再求導（三階）
  hc <- lumos_batched_grad(g, x, E, create_graph = TRUE)
  t3 <- torch::autograd_grad(torch::torch_sum(hc), x, retain_graph = TRUE)[[1]]
  t3_loop <- Reduce(`+`, lapply(1:2, function(b) {
    h_b <- torch::autograd_grad(g, x, E[b, ], retain_graph = TRUE, create_graph = TRUE)[[1]]
    torch::autograd_grad(torch::torch_sum(h_b), x, retain_graph = TRUE)[[1]]
  }))
  expect_equal(as.numeric(t3), as.numeric(t3_loop), tolerance = 1e-12)
  expect_equal(dim(as.matrix(lumos_batched_grad(g, x, E[1, , drop = FALSE]))), c(1L, 4L))
})
