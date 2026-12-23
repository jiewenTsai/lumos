# The two guards of R/aaa_tensor.R
ns <- asNamespace("lumos")
in_ns <- function(expr) eval(expr, new.env(parent = ns))
d64 <- torch::torch_float64()

test_that("arithmetic inside the package keeps float64", {
  e <- new.env(parent = ns)
  e$s <- torch::torch_tensor(3, dtype = d64)$sum()
  e$y <- torch::torch_tensor(c(1, 3), dtype = d64)
  for (op in c("+", "-", "*", "/", "^")) {
    r <- eval(call(op, 0.5, quote(s)), e)
    expect_identical(r$dtype$.type(), "Double")
    expect_identical(length(r$shape), 0L)
    expect_identical(as.numeric(r), get(op)(0.5, 3))
  }
  expect_identical(as.numeric(eval(quote(0.1 * y), e)), 0.1 * c(1, 3))
  expect_identical(as.numeric(eval(quote(y * c(0.1, 0.3)), e)), c(1, 3) * c(0.1, 0.3))
  expect_identical(as.numeric(eval(quote(-y), e)), c(-1, -3))
  expect_identical(eval(quote(2 * 3 + 1 / 4 - 2^3), e), 2 * 3 + 1 / 4 - 2^3)
  l <- torch::torch_tensor(3L)
  e$l <- l
  expect_identical(eval(quote(2 * l), e)$dtype$.type(), (2 * l)$dtype$.type())
})

test_that("tensors made inside the package own their memory and are float64", {
  x <- local({ set.seed(3); rnorm(40) })
  a <- in_ns(bquote(torch_tensor(matrix(.(x), 40))))
  b <- in_ns(bquote(torch_tensor(matrix(.(x), 1), requires_grad = TRUE)))
  expect_identical(a$dtype$.type(), "Double")
  expect_true(b$requires_grad)
  for (i in 1:3) gc()
  z <- lapply(1:20000, \(i) matrix(0, 40))
  expect_equal(as.numeric(a$sum()), sum(x), tolerance = 1e-12)
  expect_equal(as.numeric(b$sum()), sum(x), tolerance = 1e-12)
  expect_identical(in_ns(quote(torch_tensor(1:3)))$dtype$.type(), "Long")
})

test_that("lumos_tensor() is the same way in for code outside the package", {
  x <- local({ set.seed(4); rnorm(40) })
  a <- lumos_tensor(matrix(x, 40))
  b <- lumos_tensor(array(x, c(1, 40, 1)), requires_grad = TRUE)
  for (i in 1:3) gc()
  z <- lapply(1:20000, \(i) matrix(0, 40))
  expect_identical(a$dtype$.type(), "Double")
  expect_true(b$requires_grad)
  expect_equal(as.numeric(a$sum()), sum(x), tolerance = 1e-12)
  expect_equal(as.numeric(b$sum()), sum(x), tolerance = 1e-12)
  expect_identical(lumos_tensor(1:3)$dtype$.type(), "Long")
  expect_identical(lumos_tensor(x, dtype = torch::torch_float32())$dtype$.type(), "Float")
})

test_that("no function of the package calls torch::torch_tensor() directly", {
  direct <- function(e) {
    if (is.function(e)) return(direct(body(e)) || direct(as.list(formals(e))))
    if (is.call(e)) {
      if (identical(e[[1L]], quote(`::`)) && identical(e[[3L]], quote(torch_tensor))) return(TRUE)
      return(any(vapply(as.list(e), \(k) !missing(k) && direct(k), logical(1))))
    }
    if (is.list(e) || is.pairlist(e)) return(any(vapply(as.list(e), \(k) !missing(k) && direct(k), logical(1))))
    FALSE
  }
  nm <- setdiff(ls(ns, all.names = TRUE), c("torch_tensor", "tensor_num"))
  fn <- Filter(\(k) is.function(get(k, ns)) && identical(environment(get(k, ns)), ns), nm)
  bad <- Filter(\(k) direct(get(k, ns)), fn)
  expect_identical(bad, character())
})
