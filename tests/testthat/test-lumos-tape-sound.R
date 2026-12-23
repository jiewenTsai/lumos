# The tape must replay what the function does, or stop with an error: never return another number in silence.
# Each case below once gave a wrong value or a late error (review of 2026-12-24).
skip_if_no_tape <- function() {
  skip_if_not(torch::torch_is_installed(), "torch not installed")
  skip_if_not(lumos_ad_available(), "lumos built without the function transforms or against another torch")
}
f64s <- function(x, rg = FALSE) torch::torch_tensor(x, dtype = torch::torch_float64(), requires_grad = rg)$clone()

test_that("reading an input-dependent value in R stops the recording, whatever the conversion", {
  skip_if_no_tape()
  x <- f64s(c(1, 2))
  reads <- list(
    item = function(x) if (x$sum()$item() > 0) x * 2 else x * -3,
    as.numeric = function(x) if (as.numeric(x$sum()) > 0) x * 2 else x * -3,
    as.double = function(x) if (as.double(x$sum()) > 0) x * 2 else x * -3,
    as.integer = function(x) if (as.integer(x$sum()) > 0L) x * 2 else x * -3,
    as.logical = function(x) if (as.logical(x$sum() > 0)) x * 2 else x * -3,
    as_array = function(x) if (torch::as_array(x)[1] > 0) x * 2 else x * -3,
    as.array = function(x) if (as.array(x)[1] > 0) x * 2 else x * -3,
    as.matrix = function(x) if (as.matrix(x$unsqueeze(1))[1, 1] > 0) x * 2 else x * -3,
    detached = function(x) if (as.numeric(x$detach()$sum()$cpu()) > 0) x * 2 else x * -3
  )
  for (nm in names(reads)) {
    expect_error(lumos_tape(reads[[nm]], list(x)), "input-dependent tensor was read in R", info = nm)
    expect_error(lumos_tape(reads[[nm]], list(x), check = FALSE), "input-dependent tensor was read in R", info = nm)
  }
  # the methods of torch are back in place afterwards, and a constant may be read
  expect_equal(as.numeric(x), c(1, 2))
  k <- f64s(c(3, 4))
  tp <- lumos_tape(function(x) if (as.numeric(k$sum()) > 0) x * 2 else x * -3, list(x))
  expect_equal(as.numeric(tp(f64s(c(-1, -2)))), c(-2, -4))
  # after a recording that failed, the next one works
  expect_error(lumos_tape(function(x) stop("boom"), list(x)), "boom")
  expect_equal(as.numeric(lumos_tape(function(x) x * 2, list(x))(x)), c(2, 4))
})

test_that("unary minus and the _like factories follow the shape of the replay", {
  skip_if_no_tape()
  u3 <- f64s(c(1, 2, 3), TRUE)
  fs <- list(
    neg = function(u) -u,
    one_minus = function(u) 1 - u + (-u)$exp(),
    zeros_like = function(u) torch::torch_zeros_like(u) + u,
    ones_like = function(u) torch::torch_ones_like(u) * u,
    full_like = function(u) torch::torch_full_like(u, 2.5) * u,
    like_written = function(u) {
      z <- torch::torch_zeros_like(u)
      z$add_(u)
      z$mul_(2)
      z + u
    }
  )
  for (nm in names(fs)) {
    tp <- lumos_tape(fs[[nm]], list(u3))
    for (n in c(1L, 3L, 5L)) {
      un <- f64s(seq(0.5, by = 0.75, length.out = n), TRUE)
      expect_equal(as.numeric(tp(un)), as.numeric(fs[[nm]](un)), tolerance = 1e-14, info = paste(nm, n))
      g_tp <- torch::autograd_grad(tp(un)$sum(), un)[[1]]
      g_f <- torch::autograd_grad(fs[[nm]](un)$sum(), un)[[1]]
      expect_equal(as.numeric(g_tp), as.numeric(g_f), tolerance = 1e-14, info = paste(nm, n, "gradient"))
    }
  }
  # the factory is on the tape, not a constant of the recorded length
  expect_true(any(grepl("zeros_like", attr(lumos_tape(fs$neg, list(u3)), "ops"))))
})

test_that("random operators are replayed, not frozen", {
  skip_if_no_tape()
  f <- function(x) x + torch::torch_randn(2, dtype = torch::torch_float64())
  f_like <- function(x) x + torch::torch_randn_like(x)
  x <- f64s(c(0, 0))
  for (h in list(f, f_like)) {
    tp <- lumos_tape(h, list(x))  # the check passes: both runs start from the same generator state
    a <- as.numeric(tp(x))
    b <- as.numeric(tp(x))
    expect_false(isTRUE(all.equal(a, b)))
    # the replay draws what the function draws from the same state
    torch::torch_manual_seed(11)
    e <- as.numeric(h(x))
    torch::torch_manual_seed(11)
    expect_equal(as.numeric(tp(x)), e, tolerance = 1e-14)
  }
  # a draw that nothing uses still moves the generator, as in the function
  f_unused <- function(x) {
    torch::torch_randn(3, dtype = torch::torch_float64())
    x + torch::torch_randn(2, dtype = torch::torch_float64())
  }
  tp <- lumos_tape(f_unused, list(x))
  torch::torch_manual_seed(5)
  e <- as.numeric(f_unused(x))
  torch::torch_manual_seed(5)
  expect_equal(as.numeric(tp(x)), e, tolerance = 1e-14)
})

test_that("a size read in R is caught at the first replay at another shape", {
  skip_if_no_tape()
  f_len <- function(u) u$sum() / length(u)
  f_shape <- function(u) u$sum() / u$shape[1]
  f_fixed <- function(u) (u * torch::torch_ones(dim(u), dtype = torch::torch_float64()))$sum()
  u3 <- f64s(c(1, 2, 3))
  u5 <- f64s(c(1, 2, 3, 4, 5))
  for (f in list(f_len, f_shape)) {
    tp <- lumos_tape(f, list(u3))
    expect_equal(as.numeric(tp(f64s(c(4, 5, 9)))), 6)        # the recorded shape: correct, no extra run of f
    expect_error(tp(u5), "differs from `f` at input shapes \\[5\\] \\(recorded at \\[3\\]\\)")
    expect_error(tp(u5), "differs from `f`")                  # and again: a failed shape is never accepted
    expect_error(lumos_tape(f, list(u3), check_inputs = list(list(u5))), "check failed at check_inputs\\[\\[1\\]\\]")
  }
  tp <- lumos_tape(f_fixed, list(u3))
  expect_error(tp(u5), "replay fails at input shapes \\[5\\]")
  # a function that follows the shape passes, and f runs once per new shape only
  n_f <- 0L
  f_ok <- function(u) {
    n_f <<- n_f + 1L
    u$mean() - u$pow(2)$sum()
  }
  tp <- lumos_tape(f_ok, list(u3), check_inputs = list(list(f64s(c(1, 2)))))
  expect_identical(attr(tp, "checked"), c("inputs", "second point", "check_inputs[[1]]"))
  n0 <- n_f
  expect_equal(as.numeric(tp(f64s(c(3, 4)))), as.numeric(f_ok(f64s(c(3, 4)))))  # shape [2] was in check_inputs
  expect_identical(n_f, n0 + 1L)
  expect_equal(as.numeric(tp(u5)), 3 - 55)   # first time at [5]: f runs once more
  expect_identical(n_f, n0 + 2L)
  tp(u5)
  tp(u5 * 2)
  expect_identical(n_f, n0 + 2L)
  # check = FALSE: no comparison, at the recording or later (documented)
  expect_equal(as.numeric(lumos_tape(f_len, list(u3), check = FALSE)(u5)), 5)
})

test_that("the second point catches a value of the inputs kept as a constant", {
  skip_if_no_tape()
  # state outside the arguments that changes between calls: nothing is read from a tensor, the tape keeps the 2
  kept <- 2
  g <- function(x) {
    y <- x * kept
    kept <<- kept + 1
    y
  }
  expect_error(lumos_tape(g, list(f64s(c(1, 2)))), "check failed")
  # the second point is the inputs moved a little, with their shapes, dtypes and requires_grad
  x <- f64s(c(1, 2, 3), TRUE)
  i <- torch::torch_tensor(c(1L, 2L))
  p2 <- lumos:::tape_second_point(list(x, i, f64s(numeric(0))))
  expect_true(p2[[1]]$requires_grad)
  expect_equal(dim(p2[[1]]), 3L)
  d <- abs(as.numeric(p2[[1]]) - c(1, 2, 3))
  expect_true(all(d > 0 & d < 0.01))
  expect_identical(as.integer(p2[[2]]), 1:2)
  expect_null(lumos:::tape_second_point(list(i)))
})

test_that("a write into a constant that another constant shares is an error, with or without the check", {
  skip_if_no_tape()
  fA <- function(x) {
    B <- torch::torch_zeros(3, dtype = torch::torch_float64())
    V <- B$view(3)
    y1 <- x + B
    V$add_(x)
    y2 <- x + B
    y1 + y2
  }
  x <- f64s(c(1, 2, 3))
  expect_equal(as.numeric(fA(x)), c(3, 6, 9))
  expect_error(lumos_tape(fA, list(x), check = FALSE), "writes into a constant that shares memory")
  expect_error(lumos_tape(fA, list(x), check = TRUE), "writes into a constant that shares memory")
  # the other order (read through the alias after the write) was already refused
  fB <- function(x) {
    B <- torch::torch_zeros(3, dtype = torch::torch_float64())
    V <- B$view(3)
    V$add_(x)
    x + B
  }
  expect_error(lumos_tape(fB, list(x), check = FALSE), "shares memory")
  # writing into the constant itself, read before and after, replays correctly
  fC <- function(x) {
    B <- torch::torch_zeros(3, dtype = torch::torch_float64())
    y1 <- x + B
    B$add_(x)
    y1 + x + B
  }
  tp <- lumos_tape(fC, list(x))
  x2 <- f64s(c(-1, 0.5, 4))
  expect_equal(as.numeric(tp(x2)), as.numeric(fC(x2)), tolerance = 1e-14)
  expect_equal(as.numeric(tp(x2)), as.numeric(fC(x2)), tolerance = 1e-14)  # replays do not see each other's write
})

test_that("the graph export has the inputs, the constants and an edge for every tensor read", {
  skip_if_no_tape()
  tp <- lumos_tape(function(x, y) (x * y + x * f64s(c(5, 6)))$sum(), list(f64s(c(1, 2)), f64s(c(3, 4))))
  ops <- attr(tp, "ops")
  expect_length(ops, 4L)
  g <- lumos:::tape_parse_ops(ops)
  expect_setequal(g$nodes$kind, c("op", "input", "const"))
  expect_identical(sum(g$nodes$kind == "op"), 4L)
  expect_identical(sum(g$nodes$kind == "input"), 2L)
  expect_identical(sum(g$nodes$kind == "const"), 1L)
  # x * y, x * const, their sum, the total: 2 + 2 + 2 + 1 tensors read
  expect_identical(nrow(g$edges), 7L)
  expect_true(all(g$edges$from %in% g$nodes$id) && all(g$edges$to %in% g$nodes$id))
  expect_identical(sum(g$edges$from == "in_0"), 2L)
  expect_identical(g$nodes$label[g$nodes$id == "op_1"], "1: aten::mul.Tensor")
  mm <- lumos_tape_mermaid(tp)
  expect_identical(length(gregexpr("-->", mm, fixed = TRUE)[[1]]), 7L)
  expect_match(mm, "in_0([\"input 1\"]):::inp", fixed = TRUE)
  expect_match(mm, "in_0 -->|0| op_1", fixed = TRUE)
  expect_match(mm, "op_3 -->", fixed = TRUE)
  dot <- lumos_tape_dot(tp)
  expect_identical(length(gregexpr(" -> ", dot, fixed = TRUE)[[1]]), 7L)
  # written arguments, lists and missing list entries are read too
  g2 <- lumos:::tape_parse_ops(c("aten::add_.Tensor | t!:3c t:0i other -> 4", "aten::cat | list:4:1i other -> 5",
    "aten::index.Tensor | t:5 list:-1:2i -> 6"))
  expect_identical(g2$edges$from, c("const_3", "in_0", "op_1", "in_1", "op_2", "in_2"))
  expect_error(lumos:::tape_parse_ops("not an operator line"), "cannot read the operator line")
})
