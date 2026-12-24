# 集中化 R torch 內部函數與未匯出 R6 類別存取層（TD46 + Phase 4 PO 前置 P-K-4）。
# 套件載入時不觸碰 libtorch：所有符號均於首次呼叫時延遲查詢並快取。
# 若未來 R torch 匯出這些符號，torch_internal_fn() 會自動改走公開匯出路徑。

.torch_internal_cache <- new.env(parent = emptyenv())
# The newest version of the R package torch that the tests of lumos were run with. The C++ engine is not used with a
# newer one (R/zzz.R). It is not an upper bound in DESCRIPTION, because then lumos would not load at all.
.torch_tested <- "0.17.0"

# 單一內部符號查詢入口：先查 torch 是否已匯出，再回退至 utils::getFromNamespace()
torch_internal_fn <- function(name) {
  if (!is.character(name) || length(name) != 1L || is.na(name) || !nzchar(name)) {
    stop("lumos: `name` must be a non-empty length-1 character string", call. = FALSE)
  }
  if (exists(name, envir = .torch_internal_cache, inherits = FALSE)) {
    return(get(name, envir = .torch_internal_cache, inherits = FALSE))
  }
  ns <- asNamespace("torch")
  exports <- getNamespaceExports("torch")
  obj <- if (name %in% exports) {
    getExportedValue("torch", name)
  } else if (exists(name, envir = ns, inherits = FALSE)) {
    utils::getFromNamespace(name, "torch")
  } else {
    # `name` is an object of the torch namespace that torch does not export (see ?torch_internal_fn): another
    # version of torch may not have it
    stop(
      sprintf(
        paste0("lumos: `%s` is not available in the installed torch (%s). lumos reads it from the namespace of ",
          "torch, where it is not an exported function, and was tested with torch %s. ",
          "torch_internal_check() lists everything lumos needs from torch that is missing."),
        name,
        as.character(utils::packageVersion("torch")),
        .torch_tested
      ),
      call. = FALSE
    )
  }
  assign(name, obj, envir = .torch_internal_cache)
  obj
}

# ---- 特殊函數封裝 ----

t_log_ndtr <- function(x) {
  torch_internal_fn("torch_special_log_ndtr")(x)
}

t_ndtr <- function(x) {
  torch_internal_fn("torch_special_ndtr")(x)
}

t_ndtri <- function(x) {
  torch_internal_fn("torch_special_ndtri")(x)
}

t_erfcx <- function(x) {
  torch_internal_fn("torch_special_erfcx")(x)
}

t_xlog1py <- function(x, y) {
  torch_internal_fn("torch_special_xlog1py")(x, y)
}

t_logit <- function(x, eps = NULL) {
  torch_internal_fn("torch_special_logit")(x, eps = eps)
}

t_multigammaln <- function(x, p) {
  torch_internal_fn("torch_special_multigammaln")(x, as.integer(p))
}

t_xlogy <- function(x, y) {
  torch_internal_fn("torch_special_xlogy")(x, y)
}

t_entr <- function(x) {
  torch_internal_fn("torch_special_entr")(x)
}

# 不完全 gamma／beta：lumos 自己註冊的 libtorch 運算子（src/lumos_special.cpp），對每個引數都有梯度。
# libtorch 沒有 betainc，它的 gammainc 對形狀 a 沒有梯度。
# First and second derivatives in every argument, in reverse and in forward mode, and under lumos_vmap(); a third
# derivative that differentiates two or more times in a or b stops with an error (it does not return 0).
lumos_as_tensor <- function(x) if (inherits(x, "torch_tensor")) x else torch_tensor(x, dtype = torch::torch_float64())

t_gammainc <- function(a, x) {
  .Call(C_lumos_gammainc, lumos_as_tensor(a), lumos_as_tensor(x), FALSE)
}

t_gammaincc <- function(a, x) {
  .Call(C_lumos_gammainc, lumos_as_tensor(a), lumos_as_tensor(x), TRUE)
}

t_betainc <- function(a, b, x) {
  .Call(C_lumos_betainc, lumos_as_tensor(a), lumos_as_tensor(b), lumos_as_tensor(x), FALSE)
}
# 1 - I_x(a, b), computed as such (the operator lumos::betaincc): a small value keeps its digits
t_betaincc <- function(a, b, x) {
  .Call(C_lumos_betainc, lumos_as_tensor(a), lumos_as_tensor(b), lumos_as_tensor(x), TRUE)
}

# Student t 的 CDF：P(T <= t)，自由度 df。I_{df/(df+t^2)}(df/2, 1/2) 是兩尾的機率
t_stdtr <- function(df, t) {
  df <- lumos_as_tensor(df)
  t <- lumos_as_tensor(t)
  # t_betainc() 只支援 CPU；這裡先檢查，不然下面的 torch 運算會先丟出和裝置混用有關、看不出原因的錯誤
  for (nm in c("df", "t")) {
    dev <- get(nm)$device
    if (!identical(dev$type, "cpu")) {
      stop("lumos: t_betainc() and t_stdtr() currently support CPU float64 tensors only (other real CPU types are ",
           "computed in float64): argument `", nm, "` is on device '", dev$type,
           if (!is.null(dev$index) && !is.na(dev$index)) paste0(":", dev$index), "'. Move the arguments to the CPU first ($cpu()).",
           call. = FALSE)
    }
  }
  # t^2 >= df: the tail I_{df / (df + t^2)}(df / 2, 1 / 2). t^2 < df: 1/2 + sign(t) / 2 * I_{t^2 / (df + t^2)}(1 / 2, df / 2),
  # accurate near 0 (the first form is 1 minus a number near 1 there). |t| < 1e-5: 1/2 + t f(0) (error O(t^3)). The inputs
  # of the branches not taken are replaced by safe values, so that their gradients (Inf at t = 0) do not give 0 * Inf = NaN
  tiny <- t$abs() < 1e-5
  ts <- torch::torch_where(tiny, torch::torch_ones_like(t), t)
  t2 <- ts * ts
  big <- t2 >= df
  tb <- torch::torch_where(big, ts, torch::torch_ones_like(ts) * (df + 1)$sqrt())
  tail <- 0.5 * t_betainc(df / 2, 0.5, df / (df + tb * tb))
  f_big <- torch::torch_where(tb > 0, 1 - tail, tail)
  tm <- torch::torch_where(big, torch::torch_ones_like(ts) * (0.5 * df)$sqrt(), ts)
  # t > 0: 1/2 + I / 2. t < 0: (1 - I) / 2 with 1 - I from t_betaincc(), not 1/2 - I / 2, which has no digits left
  # once the probability is below 1e-16 (df = 1000, t = -30 gave 0 for 7.7e-142)
  half <- torch::torch_ones_like(df) * 0.5
  ym <- tm * tm / (df + tm * tm)
  f_mid <- torch::torch_where(tm > 0, 0.5 + 0.5 * t_betainc(half, df / 2, ym), 0.5 * t_betaincc(half, df / 2, ym))
  f0 <- (torch::torch_lgamma((df + 1) / 2) - torch::torch_lgamma(df / 2) - 0.5 * (df * pi)$log())$exp()
  torch::torch_where(tiny, 0.5 + t * f0, torch::torch_where(big, f_big, f_mid))
}

# 索引從 1 起算，和 R torch 一樣，但索引的值不回到 R：可以是 lumos_tape() 的輸入（資料）
lumos_index_select <- function(x, dim, index) {
  dim <- as.integer(dim)
  .Call(C_lumos_index_select, x, if (dim > 0L) dim - 1L else dim, lumos_as_long(index))
}

lumos_gather <- function(x, dim, index) {
  dim <- as.integer(dim)
  .Call(C_lumos_gather, x, if (dim > 0L) dim - 1L else dim, lumos_as_long(index))
}
lumos_as_long <- function(i) {
  if (inherits(i, "torch_tensor")) return(i)
  storage.mode(i) <- "integer"  # keeps the dimensions of a matrix or array
  torch_tensor(i, dtype = torch::torch_long())
}

# ---- 線性代數分解封裝 ----

t_cholesky_ex <- function(a, upper = FALSE, check_errors = FALSE) {
  torch_internal_fn("torch_linalg_cholesky_ex")(a, upper = upper, check_errors = check_errors)
}

t_solve_triangular <- function(a, b, upper = FALSE, left = TRUE, unitriangular = FALSE) {
  torch_internal_fn("torch_linalg_solve_triangular")(
    a,
    b,
    upper = upper,
    left = left,
    unitriangular = unitriangular
  )
}

t_slogdet <- function(a) {
  torch_internal_fn("torch_linalg_slogdet")(a)
}

t_eigh <- function(a, UPLO = "L") {
  torch_internal_fn("torch_linalg_eigh")(a, UPLO = UPLO)
}

t_eigvalsh <- function(a, UPLO = "L") {
  torch_internal_fn("torch_linalg_eigvalsh")(a, UPLO = UPLO)
}

t_ldl_factor <- function(x, hermitian = FALSE) {
  torch_internal_fn("torch_linalg_ldl_factor")(x, hermitian = hermitian)
}

t_ldl_solve <- function(ld, pivots, b, hermitian = FALSE) {
  torch_internal_fn("torch_linalg_ldl_solve")(ld, pivots, b, hermitian = hermitian)
}

t_lu_factor <- function(a, pivot = TRUE) {
  torch_internal_fn("torch_linalg_lu_factor")(a, pivot = pivot)
}

t_lu_solve <- function(lu, pivots, b, left = TRUE, adjoint = FALSE) {
  torch_internal_fn("torch_linalg_lu_solve")(
    lu,
    pivots,
    b,
    left = left,
    adjoint = adjoint
  )
}

# ---- 後驗物件 R6 基底類別存取（Phase 4 PO 前置，P-K-4）----

t_distribution_class <- function() {
  torch_internal_fn("Distribution")
}

t_mixture_same_family_class <- function() {
  torch_internal_fn("MixtureSameFamily")
}

# 檢查本機 torch 版本是否具備所有內部函數與後驗 R6 類別介面（對應 P-K-4）
torch_internal_check <- function(test_inherit = TRUE) {
  fn_names <- c(
    "torch_special_log_ndtr",
    "torch_special_ndtr",
    "torch_special_ndtri",
    "torch_special_erfcx",
    "torch_special_xlog1py",
    "torch_special_logit",
    "torch_special_multigammaln",
    "torch_special_xlogy",
    "torch_special_entr",
    "torch_special_gammainc",
    "torch_special_gammaincc",
    "torch_linalg_cholesky_ex",
    "torch_linalg_solve_triangular",
    "torch_linalg_slogdet",
    "torch_linalg_eigh",
    "torch_linalg_eigvalsh",
    "torch_linalg_ldl_factor",
    "torch_linalg_ldl_solve",
    "torch_linalg_lu_factor",
    "torch_linalg_lu_solve"
  )

  missing_fns <- character(0)
  for (nm in fn_names) {
    ok_fn <- tryCatch(
      is.function(torch_internal_fn(nm)),
      error = function(e) FALSE
    )
    if (!ok_fn) {
      missing_fns <- c(missing_fns, nm)
    }
  }

  check_r6 <- function(getter, expected_class, req_methods, req_fields, req_active) {
    cls <- tryCatch(getter(), error = function(e) NULL)
    if (is.null(cls) || !inherits(cls, "R6ClassGenerator")) {
      return(list(ok = FALSE, missing = "R6ClassGenerator"))
    }
    missing <- character(0)
    if (!identical(cls$classname, expected_class)) {
      missing <- c(missing, paste0("classname!=", expected_class))
    }
    if (!isFALSE(cls$lock_objects)) {
      missing <- c(missing, "lock_objects!=FALSE")
    }
    miss_m <- setdiff(req_methods, names(cls$public_methods))
    miss_f <- setdiff(req_fields, names(cls$public_fields))
    miss_a <- setdiff(req_active, names(cls$active))
    if (length(miss_m) > 0L) missing <- c(missing, paste0("method:", miss_m))
    if (length(miss_f) > 0L) missing <- c(missing, paste0("field:", miss_f))
    if (length(miss_a) > 0L) missing <- c(missing, paste0("active:", miss_a))
    list(ok = length(missing) == 0L, missing = missing)
  }

  dist_res <- check_r6(
    getter = t_distribution_class,
    expected_class = "torch_Distribution",
    req_methods = c("initialize", "expand", "sample", "rsample", "log_prob", "cdf", "icdf"),
    req_fields = c(".validate_args", "has_rsample"),
    req_active = c("batch_shape", "event_shape", "support", "mean", "variance", "stddev")
  )

  msf_res <- check_r6(
    getter = t_mixture_same_family_class,
    expected_class = "torch_MixtureSameFamily",
    req_methods = c("initialize", "expand", "cdf", "log_prob", "sample"),
    req_fields = character(0),
    req_active = c("mixture_distribution", "component_distribution")
  )

  inherit_ok <- NA
  inherit_error <- NULL
  lock_objects_error <- NULL

  if (isTRUE(test_inherit) && dist_res$ok && msf_res$ok &&
      requireNamespace("R6", quietly = TRUE) &&
      torch::torch_is_installed()) {
    inherit_res <- tryCatch({
      dt <- torch::torch_float64()
      sub_dist_cls <- R6::R6Class(
        "lumos_TestSubDist",
        inherit = t_distribution_class(),
        lock_objects = FALSE,
        public = list(
          loc = NULL,
          scale = NULL,
          initialize = function(loc, scale) {
            self$loc <- loc
            self$scale <- scale
            super$initialize(batch_shape = loc$shape, event_shape = NULL)
          },
          log_prob = function(value) {
            torch::distr_normal(self$loc, self$scale)$log_prob(value)
          }
        )
      )
      sub_msf_cls <- R6::R6Class(
        "lumos_TestSubMSF",
        inherit = t_mixture_same_family_class(),
        lock_objects = FALSE,
        active = list(
          mean = function() {
            (self$mixture_distribution$probs * self$component_distribution$loc)$sum(-1L)
          }
        )
      )

      loc <- torch_tensor(matrix(c(-1, 1, 0, 2), nrow = 2L, ncol = 2L), dtype = dt)$clone()
      sc <- torch_tensor(matrix(c(0.5, 1.0, 1.0, 0.5), nrow = 2L, ncol = 2L), dtype = dt)$clone()
      pr <- torch_tensor(matrix(c(0.4, 0.6, 0.3, 0.7), nrow = 2L, ncol = 2L, byrow = TRUE), dtype = dt)$clone()
      x0 <- torch_tensor(c(0, 0.5), dtype = dt)$clone()

      sd_obj <- sub_dist_cls$new(loc, sc)
      comp_msf <- torch::distr_mixture_same_family(
        torch::distr_categorical(probs = pr),
        sd_obj
      )
      lp_comp <- comp_msf$log_prob(x0)

      msf_obj <- sub_msf_cls$new(
        torch::distr_categorical(probs = pr),
        torch::distr_normal(loc, sc)
      )
      lp_msf <- msf_obj$log_prob(x0)
      cdf_msf <- msf_obj$cdf(x0)

      ok_all <- inherits(sd_obj, "torch_Distribution") &&
        inherits(msf_obj, "torch_MixtureSameFamily") &&
        inherits(msf_obj, "torch_Distribution") &&
        lp_comp$dtype == dt &&
        lp_msf$dtype == dt &&
        cdf_msf$dtype == dt &&
        all(is.finite(as.numeric(lp_comp))) &&
        all(is.finite(as.numeric(lp_msf))) &&
        all(is.finite(as.numeric(cdf_msf)))

      # 驗證 lock_objects = TRUE 時繼承 MixtureSameFamily 會觸發環境鎖定錯誤
      locked_cls <- R6::R6Class(
        "lumos_TestLockedMSF",
        inherit = t_mixture_same_family_class(),
        lock_objects = TRUE
      )
      lock_err <- tryCatch({
        locked_cls$new(
          torch::distr_categorical(probs = pr),
          torch::distr_normal(loc, sc)
        )
        NULL
      }, error = function(e) conditionMessage(e))

      list(ok = ok_all, err = NULL, lock_err = lock_err)
    }, error = function(e) {
      list(ok = FALSE, err = conditionMessage(e), lock_err = NULL)
    })

    inherit_ok <- isTRUE(inherit_res$ok)
    inherit_error <- inherit_res$err
    lock_objects_error <- inherit_res$lock_err
  }

  overall_ok <- length(missing_fns) == 0L &&
    isTRUE(dist_res$ok) &&
    isTRUE(msf_res$ok) &&
    (!isTRUE(test_inherit) || isTRUE(inherit_ok))

  # one sentence for a caller that only wants to stop or to print: "" when nothing is missing
  parts <- c(
    if (length(missing_fns)) paste0("functions not found in torch: ", paste(missing_fns, collapse = ", ")),
    if (!isTRUE(dist_res$ok)) paste0("torch's Distribution class differs (", paste(dist_res$missing, collapse = ", "), ")"),
    if (!isTRUE(msf_res$ok)) paste0("torch's MixtureSameFamily class differs (", paste(msf_res$missing, collapse = ", "), ")"),
    if (isTRUE(test_inherit) && !isTRUE(inherit_ok)) {
      paste0("a subclass of torch's distributions could not be made or used",
        if (!is.null(inherit_error)) paste0(" (", inherit_error, ")"))
    })
  torch_version <- as.character(utils::packageVersion("torch"))
  msg <- if (overall_ok) "" else paste0("lumos: the installed torch (", torch_version, ") lacks parts of torch that lumos uses ",
    "(tested with torch ", .torch_tested, "): ", paste(parts, collapse = "; "), ".")

  list(
    ok = overall_ok,
    message = msg,
    torch_version = torch_version,
    tested_with = .torch_tested,
    missing_fns = missing_fns,
    dist_ok = dist_res$ok,
    dist_missing = dist_res$missing,
    msf_ok = msf_res$ok,
    msf_missing = msf_res$missing,
    inherit_ok = inherit_ok,
    inherit_error = inherit_error,
    lock_objects_error = lock_objects_error
  )
}
