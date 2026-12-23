# CVI 的設定：預設值只有一處，每個設定都真的有作用，jaba_fit(maxit = ) 對 CVI 有作用

cvi_config_model <- function() {
  set.seed(20261224)
  N <- 40L
  R <- 12L
  r1 <- ((seq_len(N) - 1L) %% R) + 1L
  rater <- cbind(r1, (r1 %% R) + 1L)
  y <- matrix(rbinom(N * 2L, 1L, plogis(0.2 + rnorm(N)[row(rater)] + rnorm(R)[rater])), N, 2L)
  list(
    d = 1L, points = 5L, psi = "u_r",
    data = list(y = lumos::lumos_tensor(y), r = torch::torch_tensor(rater, dtype = torch::torch_long())$clone()),
    par = list(b0 = lumos::lumos_tensor(0.0), lsd_th = lumos::lumos_tensor(0.0), lsd_r = lumos::lumos_tensor(0.0),
      u_r = lumos::lumos_tensor(rep(0, R))),
    lj = function(par, u, dat) {
      th <- u$squeeze(3L)
      ur <- lumos::lumos_index_select(par$u_r, 1L, dat$r$reshape(-1L))$reshape(c(-1L, 2L))
      eta <- par$b0 + th$unsqueeze(3L) + ur$unsqueeze(2L)
      ll <- (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(3L)
      ll - 0.5 * (th / par$lsd_th$exp())$pow(2) - par$lsd_th - 0.5 * log(2 * pi)
    },
    prior = function(par) {
      (0.5 * (par$u_r / par$lsd_r$exp())$pow(2) + par$lsd_r + 0.5 * log(2 * pi))$sum() +
        0.5 * (par$b0 / 5)$pow(2) + 0.5 * par$lsd_th$pow(2) + 0.5 * par$lsd_r$pow(2)
    },
    psi_nz_pattern = list(q = R, i = seq_len(R), j = (seq_len(R) %% R) + 1L)
  )
}

test_that("CVI defaults live in one place and lumos_setup() keeps only what the user gave", {
  defs <- lumos:::cvi_defaults()
  # um_cvi_solve() 的引數預設值和 cvi_defaults() 是同一組數字
  fm <- formals(lumos:::um_cvi_solve)
  for (nm in c("S", "max_rounds", "inner_maxit", "damp", "tol_p", "tol_L", "se_eps")) {
    expect_equal(eval(fm[[nm]]), defs[[nm]], info = nm)
  }
  # 不阻尼、內層門檻 1e-4：和接通這些參數之前的實際行為相同
  expect_identical(defs$damp, 1.0)
  expect_identical(defs$tol_L, 1e-4)

  skip_if_no_torch()
  mod <- cvi_config_model()
  expect_identical(lumos::lumos_setup(mod, psi_method = "cvi")$cvi, list())
  expect_identical(lumos::lumos_setup(mod, psi_method = "cvi", cvi = list(S = 8L))$cvi, list(S = 8L))
  # 打錯名稱、不合理的數值都要報錯，不能安靜地被忽略
  expect_error(lumos::lumos_setup(mod, psi_method = "cvi", cvi = list(maxrounds = 3L)), "unknown CVI setting `maxrounds`")
  expect_error(lumos::lumos_setup(mod, psi_method = "cvi", cvi = list(damp = 0)), "`damp` must be a single number > 0 and <= 1")
  expect_error(lumos::lumos_setup(mod, psi_method = "cvi", cvi = list(tol_L = -1)), "`tol_L`")
  expect_error(lumos::lumos_cvi(mod, damp = 2), "`damp`")
})

test_that("every CVI setting changes the fit, and maxit caps the outer rounds", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  skip_if_not_installed("Matrix")
  mod <- cvi_config_model()
  run <- function(..., maxit = NULL, warm_start = "cold") {
    st <- lumos::lumos_setup(mod, psi_method = "cvi", cvi = c(list(warm_start = warm_start), list(...)), seed = 11L)
    args <- list(st, se = FALSE, threads = 1L)
    if (!is.null(maxit)) args$maxit <- maxit
    suppressWarnings(do.call(lumos::lumos_fit, args))
  }
  outer_rounds <- function(f) length(f$records$cvi$elbo_hist) - 1L
  base <- run()
  expect_equal(base$convergence, 0L)
  expect_gt(outer_rounds(base), 3L)

  # max_rounds：小於 15 也有效（以前會被拉回 15）
  f2 <- run(max_rounds = 2L)
  expect_lte(outer_rounds(f2), 2L)
  expect_equal(f2$convergence, 1L)
  # maxit：沒給 max_rounds 時是外層輪數的上限。給了 max_rounds 就照 max_rounds
  expect_lte(outer_rounds(run(maxit = 2L)), 2L)
  expect_identical(outer_rounds(run(maxit = 500L)), outer_rounds(base))
  expect_identical(outer_rounds(run(max_rounds = 20L, maxit = 2L)), outer_rounds(base))

  # damp、inner_maxit、tol_L：設成別的值，計算量或結果要不一樣
  cnt <- function(f) as.numeric(f$counts[c("fg_both", "fgh")])
  f_damp <- run(damp = 0.3)
  expect_false(isTRUE(all.equal(cnt(f_damp), cnt(base))) && isTRUE(all.equal(f_damp$value, base$value, tolerance = 1e-12)))
  f_in <- run(inner_maxit = 1L)
  expect_false(isTRUE(all.equal(cnt(f_in), cnt(base))) && isTRUE(all.equal(f_in$value, base$value, tolerance = 1e-12)))
  f_tl <- run(tol_L = 0.5)
  expect_lt(cnt(f_tl)[2L], cnt(base)[2L])
  # 設定不同，收斂到的地方仍然相同（寬鬆的 tol_L 例外，它只保證不同）
  expect_equal(f_damp$value, base$value, tolerance = 1e-2)
})

test_that("confint(), vcov(natural = TRUE) and the default profile interval give numbers, not NA", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  skip_if_not_installed("Matrix")
  mod <- cvi_config_model()
  f <- suppressWarnings(lumos::lumos_cvi(mod, se = TRUE, threads = 1L, seed = 11L))
  sm <- summary(f)

  # confint()：和 summary() 的 lower、upper 相同，列名和 coef() 相同。以前是整片 NA
  ci <- confint(f)
  expect_false(anyNA(ci))
  expect_identical(rownames(ci), names(coef(f)))
  expect_identical(colnames(ci), c("2.5 %", "97.5 %"))
  expect_equal(unname(ci[, 1L]), sm$lower)
  expect_equal(unname(ci[, 2L]), sm$upper)
  expect_identical(rownames(confint(f, "u_r")), sprintf("u_r[%d]", 1:12))
  expect_identical(rownames(confint(f, c("b0", "u_r[3]"))), c("b0", "u_r[3]"))
  expect_error(confint(f, "nope"), "no parameter named nope")
  expect_lt(diff(confint(f, "b0", level = 0.5)[1L, ]), diff(ci["b0", ]))

  # vcov(natural = TRUE)：外層參數在自然尺度，名稱和 coef() 對得上
  Vn <- vcov(f, natural = TRUE)
  outer <- sm$par[sm$layer == "outer"]
  expect_identical(rownames(Vn), outer)
  expect_equal(unname(sqrt(diag(Vn))), sm$se[sm$layer == "outer"], tolerance = 1e-8)
  expect_identical(vcov(f), f$vcov)

  # 預設的剖面區間兩端都有數字，包住估計值。"b0" 與 "u_r" 以外的名字報錯時列出可用的名稱
  pr <- suppressWarnings(lumos::lumos_profile(f, "b0", threads = 1L))
  expect_true(is.finite(pr$lower) && is.finite(pr$upper))
  expect_lt(pr$lower, pr$estimate)
  expect_gt(pr$upper, pr$estimate)
  expect_error(lumos::lumos_profile(f, "nope"), "one of b0, lsd_th, lsd_r")
  # 格點太窄時下限是 NA，印出來要說原因
  pr_narrow <- suppressWarnings(lumos::lumos_profile(f, "b0", span = 0.5, n_points = 3L, threads = 1L))
  expect_true(is.na(pr_narrow$lower))
  expect_output(print(pr_narrow), "does not reach the cutoff")
})
