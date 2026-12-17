test_that("lumos_sobol() gives the Joe-Kuo sequence (reference: scipy.stats.qmc.Sobol, point 1001)", {
  u <- lumos_sobol(1024L, 64L, scramble = FALSE)
  expect_identical(dim(u), c(1024L, 64L))
  expect_equal(u[1001L, c(1L, 2L, 3L, 7L, 21L, 64L)],
    c(0.2197265625, 0.0966796875, 0.5185546875, 0.0458984375, 0.5224609375, 0.4462890625), tolerance = 1e-15)
})

test_that("Owen scrambling keeps the net, is fixed by the seed and leaves the R RNG alone", {
  set.seed(1)
  s0 <- .Random.seed
  u <- lumos_sobol(256L, 8L, seed = 3L)
  expect_identical(.Random.seed, s0)
  expect_true(all(u > 0 & u < 1))
  expect_identical(u, lumos_sobol(256L, 8L, seed = 3L))
  expect_false(identical(u, lumos_sobol(256L, 8L, seed = 4L)))
  expect_true(all(apply(u, 2L, function(x) all(tabulate(floor(x * 256) + 1, 256L) == 1L))))
  # dimensions 1 and 2 form a (0, 8, 2)-net: every elementary interval holds one point
  for (k in 0:8) {
    cell <- floor(u[, 1L] * 2^k) * 2^(8 - k) + floor(u[, 2L] * 2^(8 - k))
    expect_true(all(tabulate(cell + 1, 256L) == 1L))
  }
})

test_that("lumos_sobol() rejects bad sizes", {
  expect_error(lumos_sobol(0L, 2L), "positive")
  expect_error(lumos_sobol(8L, 65L), "1..64")
})
