# The reference chain of lumos_layer_score(): counts of visits, and exactness when it starts at a draw of the target
test_that("um_imh_visits counts every state of the chain once per step", {
  v <- lumos:::um_imh_visits(c(0, 5, -Inf, 5), c(0.5, 0.5, 0.5))
  expect_equal(v$visits, c(1, 2, 0, 1))
  expect_equal(v$accept, 2 / 3)
})

test_that("a chain that starts at a draw of the target is unbiased at any length, and only then", {
  set.seed(1)
  # target N(0, 1), proposal N(0.5, 1.5^2), chains of 3 steps: E[x^2] = 1
  run <- function(start) {
    x <- c(start, rnorm(3, 0.5, 1.5))
    v <- lumos:::um_imh_visits(dnorm(x, log = TRUE) - dnorm(x, 0.5, 1.5, log = TRUE), runif(3))
    sum(v$visits * x^2) / sum(v$visits)
  }
  a <- replicate(20000, run(rnorm(1)))
  expect_lt(abs(mean(a) - 1) / (sd(a) / sqrt(length(a))), 4)
  b <- replicate(20000, run(3))
  expect_gt(mean(b), 2)
})
