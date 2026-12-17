# lumos_linpred_fgh(): f, g and the Louis Hessian against torch autograd on the same model

# torch reference: f(psi) with the same eta, the gradient and Hessian by autograd
linpred_ref <- function(y, unit, family, term_psi, term_theta, n_psi, nodes, lw, offset, A, coef, psi,
                        trials = NULL, sigma = NULL) {
  dt <- torch::torch_float64()
  tf <- function(x) torch::torch_tensor(as.numeric(x), dtype = dt)
  n <- length(y)
  Q <- dim(nodes)[1]
  K <- dim(nodes)[2]
  U <- dim(nodes)[3]
  # node values of each row: n x Q x K
  th <- torch::torch_tensor(aperm(nodes[, , unit, drop = FALSE], c(3, 1, 2)), dtype = dt)
  ps <- torch::torch_tensor(psi, dtype = dt, requires_grad = TRUE)
  fval <- function(ps) {
    eta <- tf(offset)$unsqueeze(2)$expand(c(n, Q))
    if (!is.null(A)) for (k in seq_len(K)) eta <- eta + tf(A[, k])$unsqueeze(2) * th[, , k]
    for (t in seq_along(term_theta)) {
      has <- !is.na(term_psi[, t])
      idx <- ifelse(has, term_psi[, t], 1L)
      v <- ps[torch::torch_tensor(idx, dtype = torch::torch_long())] * tf(ifelse(has, coef[, t], 0))
      v <- v$unsqueeze(2)
      if (!is.na(term_theta[t])) v <- v * th[, , term_theta[t]]
      eta <- eta + v
    }
    yy <- tf(y)$unsqueeze(2)
    ll <- switch(family,
      bernoulli_logit = yy * eta - torch::nnf_softplus(eta, threshold = 1e6),
      binomial_logit = yy * eta - tf(trials)$unsqueeze(2) * torch::nnf_softplus(eta, threshold = 1e6) +
        tf(lchoose(trials, y))$unsqueeze(2),
      poisson_log = yy * eta - torch::torch_exp(eta) - tf(lgamma(y + 1))$unsqueeze(2),
      normal = {
        sg <- tf(rep_len(sigma, n))$unsqueeze(2)
        -0.5 * ((yy - eta) / sg)^2 - 0.5 * log(2 * pi) - torch::torch_log(sg)
      }
    )
    Lq <- torch::torch_zeros(U, Q, dtype = dt)$index_add(1L, torch::torch_tensor(unit, dtype = torch::torch_long()), ll)
    torch::torch_logsumexp(torch::torch_tensor(t(lw), dtype = dt) + Lq, dim = 2L)$sum()
  }
  f <- fval(ps)
  g <- torch::autograd_grad(f, ps, create_graph = TRUE)[[1]]
  H <- do.call(rbind, lapply(seq_len(n_psi), function(k) as.numeric(torch::autograd_grad(g[k], ps, retain_graph = TRUE)[[1]])))
  list(f = f$item(), g = as.numeric(g), H = H)
}

check_linpred <- function(case) {
  obj <- do.call(lumos_linpred, case[c("y", "unit", "family", "term_psi", "term_theta", "n_psi", "K", "Q", "trials")])
  got <- lumos_linpred_fgh(obj, case$psi, case$nodes, case$lw, case$offset, case$A, case$coef, case$sigma, need = 2L)
  ref <- do.call(linpred_ref, case[c("y", "unit", "family", "term_psi", "term_theta", "n_psi", "nodes", "lw", "offset",
    "A", "coef", "psi", "trials", "sigma")])
  expect_lt(abs(got$f - ref$f), 1e-10 * (1 + abs(ref$f)))
  expect_lt(max(abs(got$g - ref$g)), 1e-10 * (1 + max(abs(ref$g))))
  expect_lt(max(abs(got$H - ref$H)), 1e-10 * max(abs(ref$H)))
  expect_equal(got$H, t(got$H), tolerance = 1e-12)
  f0 <- lumos_linpred_fgh(obj, case$psi, case$nodes, case$lw, case$offset, case$A, case$coef, case$sigma, need = 0L)
  expect_identical(names(f0), "f")
  expect_equal(f0$f, got$f, tolerance = 1e-14)
  # need = 3: tr_j = sum_ab Ainv_ab dH_ab / dpsi_j, against central differences of H
  P <- length(case$psi)
  M <- crossprod(matrix(stats::rnorm(P * P), P)) / P + diag(P)
  Ainv <- solve(M)
  got3 <- lumos_linpred_fgh(obj, case$psi, case$nodes, case$lw, case$offset, case$A, case$coef, case$sigma,
    need = 3L, Ainv = Ainv)
  expect_equal(got3$H, got$H, tolerance = 1e-14)
  h <- 1e-5
  fd <- vapply(seq_len(P), function(j) {
    e <- replace(numeric(P), j, h)
    Hp <- lumos_linpred_fgh(obj, case$psi + e, case$nodes, case$lw, case$offset, case$A, case$coef, case$sigma)$H
    Hm <- lumos_linpred_fgh(obj, case$psi - e, case$nodes, case$lw, case$offset, case$A, case$coef, case$sigma)$H
    sum(Ainv * (Hp - Hm)) / (2 * h)
  }, numeric(1))
  expect_lt(max(abs(got3$tr - fd)), 1e-6 * (1 + max(abs(fd))))
}

# nodes Q x K x U around unit centres, log weights with the N(0, I) prior of theta and a Gaussian rule
make_nodes <- function(U, K, q1 = 3L) {
  gh <- list(z = c(-1.7320508075688772, 0, 1.7320508075688772), w = c(1 / 6, 2 / 3, 1 / 6))
  if (q1 == 5L) gh <- list(z = c(-2.856970013872806, -1.355626179974266, 0, 1.355626179974266, 2.856970013872806),
    w = c(0.011257411327721, 0.222075922005613, 0.533333333333333, 0.222075922005613, 0.011257411327721))
  g <- as.matrix(expand.grid(rep(list(seq_along(gh$z)), K)))
  Q <- nrow(g)
  nodes <- array(0, c(Q, K, U))
  lw <- matrix(0, Q, U)
  for (u in seq_len(U)) {
    cen <- stats::rnorm(K, 0, 0.4)
    scl <- stats::runif(K, 0.5, 0.9)
    for (k in seq_len(K)) nodes[, k, u] <- cen[k] + scl[k] * gh$z[g[, k]]
    lw[, u] <- rowSums(log(matrix(gh$w[g], Q))) - 0.5 * rowSums(matrix(nodes[, , u], Q)^2) + sum(log(scl))
  }
  list(nodes = nodes, lw = lw, Q = Q)
}

test_that("lumos_linpred_fgh matches torch: bernoulli, random intercept and slope with crossed effects (type c)", {
  skip_if_not_installed("torch")
  set.seed(11)
  N <- 40L; J <- 4L; Tt <- 3L
  d <- expand.grid(person = seq_len(N), item = seq_len(J), occ = seq_len(Tt))
  tt <- c(0, 0.5, 1)
  nd <- make_nodes(N, 2L)
  n <- nrow(d)
  sd1 <- 1.1; sd2 <- 0.6
  psi <- c(0.3, stats::rnorm(J, 0, 0.5), stats::rnorm(Tt, 0, 0.3))   # gam, b, tau
  case <- list(
    y = stats::rbinom(n, 1, 0.5), unit = d$person, family = "bernoulli_logit",
    term_psi = cbind(1L, 1L + d$item, 1L + J + d$occ), term_theta = c(NA, NA, NA), n_psi = 1L + J + Tt,
    K = 2L, Q = nd$Q, nodes = nd$nodes, lw = nd$lw, offset = rep(0.2, n),
    A = cbind(sd1, sd2 * tt[d$occ]), coef = cbind(tt[d$occ], -1, 1), psi = psi, trials = NULL, sigma = NULL)
  check_linpred(case)
})

test_that("lumos_linpred_fgh matches torch: 2PL with discriminations in psi (psi x theta terms)", {
  skip_if_not_installed("torch")
  set.seed(12)
  N <- 50L; J <- 5L
  d <- expand.grid(person = seq_len(N), item = seq_len(J))
  nd <- make_nodes(N, 1L, 5L)
  n <- nrow(d)
  psi <- c(stats::runif(J, 0.6, 1.6), stats::rnorm(J, 0, 0.7))   # a_j, d_j
  case <- list(
    y = stats::rbinom(n, 1, 0.5), unit = d$person, family = "bernoulli_logit",
    term_psi = cbind(d$item, J + d$item), term_theta = c(1L, NA), n_psi = 2L * J,
    K = 1L, Q = nd$Q, nodes = nd$nodes, lw = nd$lw, offset = rep(0, n),
    A = NULL, coef = cbind(rep(1, n), rep(1, n)), psi = psi, trials = NULL, sigma = NULL)
  check_linpred(case)
})

test_that("lumos_linpred_fgh matches torch: poisson random slope CCREM with item slopes and missing terms", {
  skip_if_not_installed("torch")
  set.seed(13)
  N <- 30L; J <- 6L
  d <- expand.grid(person = seq_len(N), item = seq_len(J))
  d <- d[stats::runif(nrow(d)) < 0.8, ]   # unbalanced
  x <- stats::rnorm(nrow(d))
  nd <- make_nodes(N, 2L)
  n <- nrow(d)
  slope_psi <- ifelse(d$item <= 4L, J + d$item, NA)   # items 5, 6 have no random slope
  psi <- c(stats::rnorm(J, 0, 0.3), stats::rnorm(J, 0, 0.2))
  case <- list(
    y = stats::rpois(n, 2), unit = d$person, family = "poisson_log",
    term_psi = cbind(d$item, slope_psi), term_theta = c(NA, NA), n_psi = 2L * J,
    K = 2L, Q = nd$Q, nodes = nd$nodes, lw = nd$lw, offset = rep(0.1, n),
    A = cbind(0.5, 0.3 * x), coef = cbind(1, x), psi = psi, trials = NULL, sigma = NULL)
  check_linpred(case)
})

test_that("lumos_linpred_fgh matches torch: binomial with K = 3 and a psi x theta term", {
  skip_if_not_installed("torch")
  set.seed(14)
  N <- 20L; J <- 3L
  d <- expand.grid(person = seq_len(N), item = seq_len(J))
  nd <- make_nodes(N, 3L)
  n <- nrow(d)
  tr <- sample(2:6, n, replace = TRUE)
  psi <- c(stats::rnorm(J, 0, 0.4), stats::runif(J, 0.5, 1.2))
  case <- list(
    y = stats::rbinom(n, tr, 0.4), unit = d$person, family = "binomial_logit",
    term_psi = cbind(d$item, J + d$item), term_theta = c(NA, 3L), n_psi = 2L * J,
    K = 3L, Q = nd$Q, nodes = nd$nodes, lw = nd$lw, offset = rep(0, n),
    A = matrix(rep(c(0.7, 0.4, 0), each = n), n), coef = cbind(rep(-1, n), rep(1, n)), psi = psi, trials = tr, sigma = NULL)
  check_linpred(case)
})

test_that("lumos_linpred_fgh matches torch: normal with row-specific sigma", {
  skip_if_not_installed("torch")
  set.seed(15)
  N <- 25L; J <- 4L
  d <- expand.grid(person = seq_len(N), item = seq_len(J))
  nd <- make_nodes(N, 1L, 5L)
  n <- nrow(d)
  psi <- stats::rnorm(J)
  case <- list(
    y = stats::rnorm(n), unit = d$person, family = "normal",
    term_psi = cbind(d$item), term_theta = NA_integer_, n_psi = J,
    K = 1L, Q = nd$Q, nodes = nd$nodes, lw = nd$lw, offset = rep(0, n),
    A = cbind(rep(0.8, n)), coef = cbind(rep(1, n)), psi = psi, trials = NULL, sigma = stats::runif(n, 0.5, 1.5))
  check_linpred(case)
})

test_that("lumos_linpred() refuses out-of-range indices", {
  expect_error(lumos_linpred(c(0, 1), c(1, 1), term_psi = cbind(c(1L, 3L)), term_theta = NA, n_psi = 2L, K = 1L, Q = 3L),
    "out of 1..n_psi")
  expect_error(lumos_linpred(c(0, 1), c(1, 1), term_psi = cbind(c(1L, 2L)), term_theta = 2L, n_psi = 2L, K = 1L, Q = 3L),
    "out of 1..K")
})

test_that("the vector kernels agree with plain R for every family, tail length and extreme eta", {
  set.seed(5)
  N <- 12L
  J <- 4L
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  n <- nrow(g)
  for (fam in c("bernoulli_logit", "binomial_logit", "poisson_log", "normal")) {
    for (Q in c(1L, 3L, 4L, 7L, 16L)) {
      for (scale in c(1, if (fam == "poisson_log") 3 else 40)) {
        nn <- if (fam == "binomial_logit") rep(6, n) else rep(1, n)
        y <- switch(fam, bernoulli_logit = rbinom(n, 1L, 0.5), binomial_logit = rbinom(n, 6L, 0.5),
          poisson_log = rpois(n, 2), normal = rnorm(n))
        ob <- lumos_linpred(y, g$person, fam, cbind(g$item), 1L, J, 1L, Q,
          trials = if (fam == "binomial_logit") nn else NULL)
        th <- matrix(rnorm(Q * N), Q)
        lw <- matrix(rnorm(Q * N), Q)
        off <- rnorm(n, 0, scale)
        psi <- rnorm(J)
        r <- lumos_linpred_fgh(ob, psi, array(th, c(Q, 1L, N)), lw, off, NULL, matrix(1, n, 1L),
          sigma = if (fam == "normal") 1.3 else NULL, need = 1L)
        eta <- off + psi[g$item] * t(th)[g$person, , drop = FALSE]
        ll <- switch(fam, bernoulli_logit = , binomial_logit = dbinom(y, nn, plogis(eta), log = TRUE),
          poisson_log = dpois(y, exp(eta), log = TRUE), normal = dnorm(y, eta, 1.3, log = TRUE))
        # plogis() rounds to 1 for large eta, so the logit families are written out
        if (fam %in% c("bernoulli_logit", "binomial_logit")) {
          ll <- lchoose(nn, y) + y * plogis(eta, log.p = TRUE) + (nn - y) * plogis(-eta, log.p = TRUE)
        }
        res <- switch(fam, bernoulli_logit = , binomial_logit = y - nn * plogis(eta), poisson_log = y - exp(eta),
          normal = (y - eta) / 1.3^2)
        lu <- lw + t(rowsum(matrix(ll, n), g$person))
        mx <- apply(lu, 2L, max)
        w <- exp(sweep(lu, 2L, mx))
        f <- sum(mx + log(colSums(w)))
        w <- sweep(w, 2L, colSums(w), "/")
        gr <- as.numeric(rowsum(rowSums(t(w)[g$person, , drop = FALSE] * t(th)[g$person, , drop = FALSE] * res), g$item))
        expect_equal(r$f, f, tolerance = 1e-12)
        expect_equal(as.numeric(r$g), gr, tolerance = 1e-10)
      }
    }
  }
})

test_that("lumos_linpred_theta(): value and derivatives agree with plain R and finite differences", {
  set.seed(8)
  N <- 7L
  J <- 5L
  K <- 3L
  Q <- 11L
  U <- N + 2L # two units without rows
  g <- expand.grid(person = seq_len(N), item = seq_len(J))[sample(N * J), ]
  n <- nrow(g)
  for (fam in c("bernoulli_logit", "binomial_logit", "poisson_log", "normal")) {
    nn <- if (fam == "binomial_logit") rep(4, n) else rep(1, n)
    y <- switch(fam, bernoulli_logit = rbinom(n, 1L, 0.5), binomial_logit = rbinom(n, 4L, 0.5),
      poisson_log = rpois(n, 2), normal = rnorm(n))
    sg <- if (fam == "normal") runif(n, 0.8, 1.5) else NULL
    ob <- lumos_linpred(y, g$person, fam, n_psi = 0L, K = K, Q = Q, trials = if (fam == "binomial_logit") nn else NULL)
    nd <- array(rnorm(Q * K * U), c(Q, K, U))
    lw <- matrix(rnorm(Q * U), Q)
    off <- rnorm(n)
    A <- matrix(rnorm(n * K), n)
    A[sample(n * K, 10L)] <- 0
    f_r <- function(off, A, nd) vapply(seq_len(U), function(u) {
      i <- which(g$person == u)
      l <- lw[, u]
      for (r in i) {
        eta <- off[r] + as.numeric(matrix(nd[, , u], Q) %*% A[r, ])
        l <- l + switch(fam, bernoulli_logit = , binomial_logit = dbinom(y[r], nn[r], plogis(eta), log = TRUE),
          poisson_log = dpois(y[r], exp(eta), log = TRUE), normal = dnorm(y[r], eta, sg[r], log = TRUE))
      }
      max(l) + log(sum(exp(l - max(l))))
    }, numeric(1))
    r <- lumos_linpred_theta(ob, nd, lw, off, A, sigma = sg, need = 2L)
    expect_equal(r$ll, f_r(off, A, nd), tolerance = 1e-12)
    expect_equal(colSums(r$w), rep(1, U), tolerance = 1e-14)
    expect_identical(lumos_linpred_theta(ob, nd, lw, off, A, sigma = sg, need = 0L)$ll, r$ll)
    h <- 1e-5
    fd <- function(x, i, f) {
      up <- dn <- x
      up[i] <- up[i] + h
      dn[i] <- dn[i] - h
      (sum(f(up)) - sum(f(dn))) / (2 * h)
    }
    i_o <- sample(n, 5L)
    expect_equal(r$go[i_o], vapply(i_o, function(i) fd(off, i, function(v) f_r(v, A, nd)), 1), tolerance = 1e-7)
    i_A <- sample(n * K, 8L)
    expect_equal(r$gA[i_A], vapply(i_A, function(i) fd(A, i, function(v) f_r(off, v, nd)), 1), tolerance = 1e-7)
    i_n <- sample(Q * K * U, 12L)
    expect_equal(r$gn[i_n], vapply(i_n, function(i) fd(nd, i, function(v) f_r(off, A, v)), 1), tolerance = 1e-6)
  }
})

test_that("grouped rows: softmax and Bernoulli responses in one unit agree with plain R and finite differences", {
  set.seed(9)
  N <- 5L
  K <- 2L
  for (Q in c(1L, 4L, 11L)) {
    # per person: responses with 3, 1 and 4 predictors, rows shuffled
    tpl <- rep(1:3, c(3L, 1L, 4L))
    d <- data.frame(unit = rep(seq_len(N), each = 8L), resp = rep(tpl, N))
    d$grp <- (d$unit - 1L) * 3L + d$resp
    d$y <- 0
    for (gg in unique(d$grp)) {
      i <- which(d$grp == gg)
      pk <- sample(0:length(i), 1L)
      if (pk > 0L) d$y[i[pk]] <- 1
    }
    d <- d[sample(nrow(d)), ]
    n <- nrow(d)
    ob <- lumos_linpred(d$y, d$unit, "bernoulli_logit", n_psi = 0L, K = K, Q = Q, group = d$grp)
    nd <- array(rnorm(Q * K * N), c(Q, K, N))
    lw <- matrix(rnorm(Q * N), Q)
    off <- rnorm(n, 0, 2)
    off[1:2] <- c(60, -800)
    A <- matrix(rnorm(n * K), n)
    f_r <- function(off, A, nd) vapply(seq_len(N), function(u) {
      l <- lw[, u]
      for (gg in unique(d$grp[d$unit == u])) {
        i <- which(d$grp == gg)
        z <- cbind(0, sapply(i, function(r) off[r] + as.numeric(matrix(nd[, , u], Q) %*% A[r, ])) |> matrix(nrow = Q))
        pk <- if (any(d$y[i] == 1)) which(d$y[i] == 1) + 1L else 1L
        mx <- apply(z, 1L, max)
        l <- l + z[, pk] - mx - log(rowSums(exp(z - mx)))
      }
      max(l) + log(sum(exp(l - max(l))))
    }, numeric(1))
    r <- lumos_linpred_theta(ob, nd, lw, off, A, need = 2L)
    expect_equal(r$ll, f_r(off, A, nd), tolerance = 1e-12)
    fd <- function(x, i, f) {
      up <- dn <- x
      up[i] <- up[i] + 1e-5
      dn[i] <- dn[i] - 1e-5
      (sum(f(up)) - sum(f(dn))) / 2e-5
    }
    expect_equal(r$go, vapply(seq_len(n), function(i) fd(off, i, function(v) f_r(v, A, nd)), 1), tolerance = 1e-6)
    expect_equal(as.numeric(r$gA), vapply(seq_len(n * K), function(i) fd(A, i, function(v) f_r(off, v, nd)), 1), tolerance = 1e-6)
    expect_equal(r$gn, vapply(seq_len(Q * K * N), function(i) fd(nd, i, function(v) f_r(off, A, v)), 1), tolerance = 1e-6)
  }
  expect_error(lumos_linpred(c(1, 1), c(1, 1), "bernoulli_logit", n_psi = 0L, K = 1L, Q = 2L, group = c(1, 1)), "more than one")
  expect_error(lumos_linpred(c(1, 0), c(1, 2), "bernoulli_logit", n_psi = 0L, K = 1L, Q = 2L, group = c(1, 1)), "several units")
})
