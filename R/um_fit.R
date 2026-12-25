# exp-advb 流程層原型（2026-12-18）。類似 luz：模式是一個 torch::nn_module，用動詞串起來
#
#   模式 |> lumos_setup(embedding, objective, d) |> lumos_set_hparams(...) |> lumos_fit(data)
#
# 模式只要多一個方法：log_joint(u, batch)。u 是 [n, S, d]，batch 是這 n 個單位的資料，回傳 [n, S]
# 參數用 nn_parameter()，常數用 nn_buffer()，和平常寫 nn_module 一樣
# 引擎需要「把參數當輸入」的呼叫方式。做法：把方法裡的 self 換成一個 list（參數加常數）
# 限制：log_joint 裡只能用 self 上的參數與常數，還不能用子模組（self$sub(...)）

# psi：模組裡屬於 ψ 層（跨單位共用的潛在變項，用 Laplace 積掉）的參數名稱
# 模組可以多一個方法 log_prior()：不屬於單位的對數密度（ψ 的分佈、外層參數的先驗），回傳純量
# backend："auto" 在可用時走 lumos 的 C++（解的、一組節點），否則走 R
# module 也可以是「函數式的模式」：一個 list，有 lj(par, u, dat)、par、data，可以有 prior(par)、d、points、psi
#（jaba.torch 的產生器回傳的就是這種）。這時 d、points、psi 沒給就用它帶的，lumos_fit() 的 data 也可以不給
lumos_setup <- function(module, embedding = c("solved", "learned"), objective = c("mml", "laplace", "elbo", "iwae"),
                       d = NULL, points = NULL, K = NULL, M = 1L, seed = 1L, psi = NULL, backend = c("auto", "r", "cpp"),
                       nodes = c("auto", "grid", "halton"), k_tol = 0.05, k_max = 4096L, k_units = 4096L,
                       refine = c("one_step", "none"), iwvi = list(), hessian = c("auto", "fixed", "exact"),
                       node_scale = 1.3, nz_pattern = NULL, n_class = NULL,
                       psi_method = c("laplace", "cvi"), cvi = list(), chol_pattern = NULL) {
  if (inherits(module, "um_refused")) stop("lumos: the model could not be turned into a function: ", attr(module, "why"), call. = FALSE)
  fm <- um_is_fun_model(module)
  if (!fm && !inherits(module, "nn_module_generator")) stop("lumos: `module` must be an nn_module generator or a list with lj, par and data", call. = FALSE)
  d <- d %||% (if (fm) module$d)
  if (is.null(d)) stop("lumos: give `d`, the number of latent dimensions of a unit", call. = FALSE)
  structure(list(module = module, embedding = match.arg(embedding), objective = match.arg(objective), d = as.integer(d),
    points = as.integer(points %||% (if (fm) module$points) %||% 9L), K = K, M = M, seed = seed, points_given = !is.null(points),
    # MML 的節點：grid 是 Gauss-Hermite 乘積格點（points^d 個）。halton 是每個單位各自平移的 Halton 點集，一組 K 個（預設 256）。
    # auto：3 維以下用格點，4 維以上用 halton（格點的個數隨維度指數成長。實驗記錄 TE277：4 維時 256 個 Halton 節點比 5 點格點的 625 個準）。
    # 使用者自己給 points 時照格點
    nodes = match.arg(nodes), k_tol = k_tol, k_max = as.integer(k_max), k_units = as.integer(k_units),
    # Hessian 用擬合的全部節點。用較少節點只省三成時間，個別參數的標準誤會差到 5%（TE299、TE301、TD254）
    # 學的 embedding 配 K 大於 1 走 IWVI（R/iwvi.R）：每步重抽、小批次。iwvi 可以給 batch、steps、lr、k_mle。
    # refine = "one_step"：擬合後用解的 MML 引擎（各自的 Halton，k_mle 個節點）往 MLE 走 Newton 步，Hessian 用同一批節點（TD255），它的反矩陣當共變異數
    refine = match.arg(refine), iwvi = utils::modifyList(list(batch = 500L, steps = 1000L, lr = 0.05, k_mle = 512L), iwvi),
    # hessian = "auto"（預設）：節點數足夠時（格點 >= 7 點或 Halton K >= 256）採節點固定逐列算法（TE316 格點真值確認高維 Halton 下更準且快 2-3 倍），
    # 節點數少、有 ψ 層或非 C++ 後端時自動用 "exact"。"fixed" 與 "exact" 可顯式指定
    hessian = match.arg(hessian), node_scale = as.numeric(node_scale),
    nz_pattern = nz_pattern %||% (if (fm) module$psi_nz_pattern),
    chol_pattern = chol_pattern %||% (if (fm) module$psi_chol_pattern),
    n_class = as.integer(n_class %||% (if (fm) module$n_class) %||% 1L),
    psi = psi %||% (if (fm) module$psi) %||% character(),
    psi_method = match.arg(psi_method),
    # 只存使用者給的。預設值在 cvi_defaults()，lumos_fit() 擬合時才補（這樣才分得出「沒給」和「給了預設值」）
    cvi = cvi_check_config(cvi),
    backend = match.arg(backend), hparams = list()), class = "um_spec")
}
um_is_fun_model <- function(x) {
  is.list(x) && !inherits(x, "nn_module_generator") && is.list(x$par) &&
    (is.function(x$lj) || is.list(x$lj) || (identical(as.integer(x$d %||% -1L), 0L) && is.function(x$prior)))
}
`%||%` <- function(x, y) if (is.null(x)) y else x
dt64 <- function() torch::torch_float64()
# 模式帶的尺度轉換：transform = list(to_natural, to_unconstrained, names, kinds)。
#   to_natural(par)：未受限尺度的參數 list -> 自然尺度的具名張量 list（報表、抽樣摘要、profile 用）
#   to_unconstrained(fixed)：自然尺度的具名數值 list（NA 是自由）-> 未受限尺度（fixed、profile 的格點用）
#   names、kinds：to_natural() 攤平後每個元素的名稱與種類（"outer" 或 "derived"）
#   shapes、order（可省略）：每個自然尺度變數的形狀，與攤平的順序（"col" 行優先、"row" 列優先）
# 沒有 transform 的模式（手寫的函數式模式、nn_module）就是恆等：報表列未受限尺度的外層參數
um_tr <- function(md) {
  if (!um_is_fun_model(md) || !is.list(md$transform)) return(list())
  md$transform
}

lumos_set_hparams <- function(spec, ...) {
  spec$hparams <- utils::modifyList(spec$hparams, list(...))
  spec
}

# 把 nn_module 的方法變成 lj(par, u, dat)
um_functional <- function(m) {
  f <- m$log_joint
  if (!is.function(f)) stop("lumos: the module needs a method log_joint(u, batch)", call. = FALSE)
  buf <- m$buffers
  function(par, u, dat) {
    e <- new.env(parent = environment(f))
    e$self <- c(par, buf)
    g <- f
    environment(g) <- e
    g(u, dat)
  }
}

# callback：照 luz 的做法，一個具名的函數 list，每個函數收到 ctx（一個環境）
# 掛點：on_fit_begin、on_eval_end（每次算完目標與梯度）、on_fit_end
# ctx 裡有：spec、module、lj、data、n_unit、chunk、stage（"start" 或 "main"）、f、n_eval，結束時還有 fit、engine
lumos_callback <- function(name, ...) structure(list(name = name, hooks = list(...)), class = "lumos_callback")

lumos_callback_log <- function(every = 10L) {
  lumos_callback("log", on_eval_end = function(ctx) {
    if (ctx$n_eval %% every == 0L) cat(sprintf("[%s] eval %d | objective %.4f\n", ctx$stage, ctx$n_eval, ctx$f))
  })
}

# 求積檢查：在估計值上把點數加 extra，算新目標的梯度，走一步 Newton 估計「加點後估計值會移動多少」，除以 SE
# 只換節點表，資料與模式不重建，也不重新擬合。有 ψ 層時看的是外層參數
# 沒有 SE 時（se = FALSE，或訊息矩陣不正定）不再靜默跳過：記下目標值的變化，資訊矩陣不正定時一定提醒（E14：
# 稀疏資料的 MML 把鑑別度估到 10，21 點只準到 0.16，那時正好沒有 SE，檢查什麼都沒說）
# 提醒的門檻：移動超過 warn_se 個 SE，或沒有 SE 時目標值變化超過 warn_f
lumos_callback_quad_check <- function(extra = 2L, warn_se = 0.5, warn_f = 0.05, warn = TRUE, refine = NULL) {
  lumos_callback("quad_check", on_fit_end = function(ctx) {
    sp <- ctx$spec
    if (sp$d == 0L || sp$embedding != "solved" || sp$objective != "mml" || identical(sp$psi_method, "cvi")) return(invisible())
    V <- ctx$vcov_th
    # refine()：list(module, label)，單位內部另外用固定節點積掉的潛在變項，節點加多之後的模式
    fine <- if (is.function(refine)) refine()
    r2 <- ctx$make_more(extra, mod = fine$module)$eval(ctx$fit$par, grad = !is.null(V))
    dval <- r2$f - ctx$fit$value
    why_no_se <- if (is.null(V)) (if (isTRUE(ctx$se_asked)) "not positive definite" else "not computed (se = FALSE)")
    rec <- list(nodes = ctx$node_kind, points = c(ctx$node_count(), ctx$node_count(extra)), value = c(ctx$fit$value, r2$f),
      value_change = dval, se = if (is.null(V)) why_no_se else "ok", shift = NULL, shift_se = NA_real_, shift_maha = NA_real_)
    if (!is.null(V)) {
      # the change of the gradient (as the node doubling does): the optimizer leaves a small gradient of its own
      g1 <- tryCatch(ctx$engine$eval(ctx$fit$par)$g, error = \(e) NULL)
      dg <- if (!is.null(g1) && length(g1) == length(r2$g)) r2$g - g1 else r2$g
      shift <- -as.numeric(V %*% dg)
      dv <- diag(V)
      rec$shift <- shift
      rec$shift_se <- if (any(dv > 0)) max(abs(shift[dv > 0]) / sqrt(dv[dv > 0])) else 0
      # 整個位移向量以共變數為尺度的長度 sqrt(gᵀ V g)。逐參數的最大值比它小 1.5 到 2 倍，一步估計又比真的重新擬合小 10% 到 40%（對抗審查 M3）
      rec$shift_maha <- sqrt(max(sum(dg * as.numeric(V %*% dg)), 0))
    }
    pts <- if (identical(ctx$node_kind, "halton")) sprintf("%d nodes", rec$points[2]) else sprintf("%d points", rec$points[2])
    if (!is.null(fine$label)) {
      rec$refined <- fine$label
      pts <- paste0(pts, " and ", fine$label)
    }
    msg <- if (!is.null(V) && rec$shift_se > warn_se) {
      sprintf("with %s the estimates would move by %.2f SE (objective %+.4f): the integral may need more points", pts, rec$shift_se, dval)
    } else if (identical(why_no_se, "not positive definite")) {
      sprintf(paste0("the information matrix is not positive definite, so the quadrature check cannot measure the move in SE ",
        "(with %s the objective changes by %+.4f). Some parameters may not be identified (a prior, as in MAP, can help), ",
        "and a steep latent effect can need many more points"), pts, dval)
    } else if (is.null(V) && abs(dval) > warn_f) {
      sprintf("with %s the objective changes by %+.4f (no standard errors to scale it): the integral may need more points", pts, dval)
    }
    rec$warned <- !is.null(msg)
    ctx$records$quad_check <- rec
    if (!is.null(msg) && warn) warning("lumos: quadrature check: ", msg, call. = FALSE)
  })
}

# `0.5 * x$sum()`: R torch turns a number on the left into float32, and a 0-dim double then becomes float32 too. Added to
# the objective, such a prior would make the whole objective float32. Convert it, and say once how to write it
um_prior_f64 <- function(f) {
  if (!is.function(f)) return(f)
  told <- FALSE
  function(...) {
    out <- f(...)
    if (inherits(out, "torch_tensor") && out$dtype != dt64()) {
      if (!told) {
        told <<- TRUE
        warning("the prior returned a ", out$dtype$.type(), " tensor (about 7 digits). It is converted to double, but its value is ",
          "already rounded. Write the tensor first: `x$sum() * 0.5`, not `0.5 * x$sum()`", call. = FALSE)
      }
      out <- out$to(dtype = dt64())
    }
    out
  }
}

# 把模組的 log_prior() 變成 prior(par)：回傳要加到目標上的量（負的對數密度）
um_functional_prior <- function(m) {
  f <- m$log_prior
  if (!is.function(f)) return(NULL)
  buf <- m$buffers
  function(par) {
    e <- new.env(parent = environment(f))
    e$self <- c(par, buf)
    g <- f
    environment(g) <- e
    -g()
  }
}

# 多峰檢查（對抗審查 M3）：求積檢查看不到多峰，因為節點只蓋住解到的那一個眾數
# 做法：每個單位從眾數往每一維的正負方向移 spread 再解一次。解到另一個眾數，而且它的 Laplace 質量超過原眾數的 mass 倍，就記下來
# 只用 R 的解法器，不帶圖。紀錄：n_flag（有第二個峰的單位數）、share、max_ratio（第二個峰對原眾數的質量比的最大值）、n_fail（解不出來的塊數）
# 找不到不代表沒有：只試了 2 × 維度 個起點
lumos_callback_mode_check <- function(spread = 2, mass = 1e-3, chunk = 1000L) {
  lumos_callback("mode_check", on_fit_end = function(ctx) {
    lj <- ctx$lj
    if (ctx$spec$d == 0L || !is.function(lj) || ctx$spec$embedding != "solved") return(invisible())
    par <- lapply(ctx$fit$par, \(t) t$detach())
    n <- ctx$n_unit
    d <- ctx$spec$d
    flag <- rep(FALSE, n)
    ratio <- rep(0, n)
    n_fail <- 0L
    lap <- function(e, dat) with_no_grad(lj(par, e$u_hat$unsqueeze(2L), dat)$squeeze(2L) + e$logdet)
    for (a in seq(1L, n, by = chunk)) {
      r <- a:min(n, a + chunk - 1L)
      dat <- lapply(ctx$data, \(t) t$narrow(1L, a, length(r)))
      e0 <- um_solve(lj, par, torch_zeros(c(length(r), d), dtype = dt64()), dat, k = 0L)
      m0 <- lap(e0, dat)
      for (k in seq_len(d)) for (sg in c(-1, 1)) {
        u0 <- e0$u_hat$clone()
        u0[, k] <- u0[, k] + sg * spread
        e1 <- tryCatch(um_solve(lj, par, u0, dat, k = 0L), error = \(e) NULL)
        if (is.null(e1)) {
          n_fail <- n_fail + 1L
          next
        }
        far <- as.logical(((e1$u_hat - e0$u_hat)$abs()$max(dim = 2L)[[1L]] > 0.05)$cpu())
        rt <- exp(pmin(as.numeric(lap(e1, dat) - m0), 50))
        ratio[r] <- pmax(ratio[r], ifelse(far, rt, 0))
        flag[r] <- flag[r] | (far & rt > mass)
      }
    }
    ctx$records$mode_check <- list(n_flag = sum(flag), share = mean(flag), max_ratio = max(ratio), n_fail = n_fail, units = which(flag))
  })
}

# 解的 embedding 的統一擬合。units = TRUE 時另外算每個單位的後驗平均與標準差（含參數不確定性）
# 可用的核心數。Linux 讀 /proc/cpuinfo 算實體核心（超執行緒不算，見實驗記錄 TE305），其餘用 parallel::detectCores(logical = FALSE)
# 再和 parallelly::availableCores()（容器與排程系統給的上限）取小的
um_cores <- function() {
  phys <- tryCatch({
    x <- readLines("/proc/cpuinfo")
    id <- function(key) sub(".*:\\s*", "", grep(paste0("^", key), x, value = TRUE))
    k <- nrow(unique(data.frame(id("physical id"), id("core id"))))
    if (k >= 1L) k else NA_integer_
  }, error = \(e) NA_integer_, warning = \(w) NA_integer_)
  if (is.na(phys)) phys <- parallel::detectCores(logical = FALSE)
  if (is.na(phys)) phys <- 1L
  avail <- if (requireNamespace("parallelly", quietly = TRUE)) as.integer(parallelly::availableCores()) else phys
  max(1L, min(as.integer(phys), avail))
}
# threads：NULL 是自動（um_cores()）。多執行緒是一塊一個執行緒，所以塊的大小不超過 單位數 / 執行緒數
# fixed：具名 list，每個元素是和該參數等長的數值向量（未受限尺度），NA 是自由、其他值是固定在那個值。
#   例：fixed = list(a = c(NA, 0.5, NA)) 把 a 的第 2 個元素固定在 0.5。只給解的 embedding 與 objective = "mml"；ψ 參數不能固定
#   固定的元素標準誤是 0，vcov 維持原本尺寸，Hessian 只含自由元素
# optimizer：外層最佳化器，"lbfgsb"（optim 的 L-BFGS-B，預設）或 "nlminb"（PORT）。只換主擬合，起點與 IWVI 後的修正照舊
lumos_fit <- function(spec, data, chunk = 1000L, maxit = 500L, callbacks = list(), se = FALSE, units = FALSE, threads = NULL, fixed = NULL,
                      optimizer = c("lbfgsb", "nlminb")) {
  optimizer <- match.arg(optimizer)
  threads <- as.integer(threads %||% um_cores())
  if (um_is_fun_model(spec$module)) {
    m <- NULL
    lj <- spec$module$lj
    prior <- um_prior_f64(spec$module$prior)
    par <- lapply(spec$module$par, \(t) t$detach()$to(dtype = dt64())$clone())
    lo_th <- spec$module$lower
    hi_th <- spec$module$upper
    if (missing(data) || is.null(data)) data <- spec$module$data
  } else {
    m <- do.call(spec$module, spec$hparams)
    lj <- um_functional(m)
    prior <- um_prior_f64(um_functional_prior(m))
    par <- lapply(m$parameters, \(t) t$detach()$to(dtype = dt64())$clone())
    lo_th <- NULL
    hi_th <- NULL
  }
  data <- if (length(data) > 0L) lapply(data, \(x) if (inherits(x, "torch_tensor")) x else um_t(x)) else list()
  n <- if (length(data) > 0L) data[[1L]]$shape[1L] else as.integer(spec$module$n_unit %||% 0L)
  chunk_orig <- um_chunk_size(chunk)
  chunk <- chunk_orig
  if (threads > 1L && n > 0L && !(length(spec$psi) && identical(spec$psi_method, "cvi"))) {
    chunk <- max(1L, min(chunk, as.integer(ceiling(n / threads))))
  }
  if (length(data) > 0L) um_check_data(data)
  psi <- spec$psi
  th <- setdiff(names(par), psi)
  if (length(setdiff(psi, names(par)))) stop("lumos: psi names that are not parameters of the module: ", paste(setdiff(psi, names(par)), collapse = ", "), call. = FALSE)
  free <- rep(TRUE, length(lumos_pack(par[th])))
  if (length(fixed)) {
    if (!is.list(fixed) || is.null(names(fixed)) || any(names(fixed) == "")) stop("lumos: fixed must be a named list", call. = FALSE)
    bad <- setdiff(names(fixed), th)
    if (length(bad)) stop("lumos: fixed names that are not outer parameters (psi cannot be fixed): ", paste(bad, collapse = ", "), call. = FALSE)
    if (spec$embedding != "solved") stop("lumos: fixed is available with solved embeddings only", call. = FALSE)
    at <- 0L
    for (nm in th) {
      k <- par[[nm]]$numel()
      if (!is.null(fixed[[nm]])) {
        v <- as.numeric(fixed[[nm]])
        if (length(v) != k) stop("lumos: fixed$", nm, " must have ", k, " values (NA for free elements)", call. = FALSE)
        set <- !is.na(v)
        if (any(!is.finite(v[set]))) stop("lumos: fixed$", nm, " contains non-finite values", call. = FALSE)
        free[at + which(set)] <- FALSE
        cur <- as.numeric(par[[nm]]$reshape(-1L))
        cur[set] <- v[set]
        par[[nm]] <- torch_tensor(cur, dtype = dt64())$clone()$reshape(par[[nm]]$shape)
      }
      at <- at + k
    }
    if (!any(free)) stop("lumos: fixed leaves no free outer parameter", call. = FALSE)
  }
  n_th <- length(free)
  i_free <- which(free)
  if (is.null(lo_th) || length(lo_th) != n_th) lo_th <- rep(-Inf, n_th)
  if (is.null(hi_th) || length(hi_th) != n_th) hi_th <- rep(Inf, n_th)
  if (length(fixed)) {
    x_init <- lumos_pack(par[th])
    if (any(x_init[!free] < lo_th[!free]) || any(x_init[!free] > hi_th[!free])) {
      stop("lumos: fixed parameter value lies outside the parameter bounds [lower, upper]", call. = FALSE)
    }
  }
  # 學的 embedding 配 MML 在任何維度都不合法（需先在跑起點前擋下，避免 d <= 3 白跑 Laplace、d >= 4 靜默改走 IWVI）
  if (spec$embedding == "learned" && spec$objective == "mml") {
    stop("lumos: learned embeddings cannot use objective = \"mml\" (no upper bound with fixed nodes); use embedding = \"solved\" for MML, or objective = \"elbo\" / \"iwae\"", call. = FALSE)
  }
  if (spec$d == 0L && spec$embedding == "learned") {
    stop("lumos: embedding = \"learned\" requires unit-level latent variables (d >= 1)", call. = FALSE)
  }
  node_kind <- if (spec$d == 0L) "none" else if (spec$nodes != "auto") spec$nodes else if (spec$d >= 4L && !isTRUE(spec$points_given)) "halton" else "grid"
  K_now <- as.integer(spec$K %||% (if (node_kind == "halton" && spec$objective == "mml") 256L else 1L))
  # halton 配 MML：一組 K 個節點的重要性加權目標，K 夠大就是邊際概似。這時 points 引數的意思是 K
  halton_mml <- spec$d > 0L && node_kind == "halton" && spec$objective == "mml"
  nodes <- function(obj, points = NULL) {
    if (spec$d == 0L) return(list(M = 1L, K = 1L, d = 0L, objective = "mml"))
    if (halton_mml && obj == "mml") {
      nd <- lumos_nodes(spec$d, "iwae", K = as.integer(points %||% K_now), M = 1L, seed = spec$seed, per_unit = n, kind = "halton",
        scale = spec$node_scale %||% 1.3)
      nd$objective <- "mml"
      return(nd)
    }
    lumos_nodes(spec$d, obj, points = points %||% spec$points, K = K_now, M = spec$M, seed = spec$seed)
  }
  has_um <- requireNamespace("lumos", quietly = TRUE) && isTRUE(lumos_ad_available()) &&
    exists("lumos_unit_marginal_data", envir = asNamespace("lumos"), inherits = FALSE)
  # 多組節點與學的 embedding 需要較新的 lumos（lumos_unit_marginal_data() 有 wm 引數）
  has_family <- has_um && "wm" %in% names(formals(lumos_unit_marginal_data))
  can_cpp <- spec$d > 0L && has_um && (has_family || (spec$embedding == "solved" && nodes(spec$objective)$M == 1L))
  # The C++ engine is not loaded (R/zzz.R has the reason): backend = "cpp" stops with it
  if (spec$d > 0L && spec$backend == "cpp" && !can_cpp && !isTRUE(lumos_ad_available())) {
    stop("lumos: backend = \"cpp\" was asked for and cannot be used: ", .lumos_engine$reason, call. = FALSE)
  }
  if (spec$d > 0L && spec$backend == "cpp" && !can_cpp) stop("lumos: the C++ backend needs a lumos with lumos_unit_marginal_data() (and its wm argument for several node sets or learned embeddings)", call. = FALSE)
  backend <- if (spec$d == 0L) "r" else if (spec$backend == "auto") (if (can_cpp) "cpp" else "r") else spec$backend
  why <- if (spec$d == 0L) {
    "no unit-level latent variable (d = 0)"
  } else if (spec$backend == "auto" && !can_cpp) {
    if (has_um) "this lumos has no C++ engine for several node sets or learned embeddings" else .lumos_engine$reason
  }
  # An engine that was built but does not fit the installed torch: "auto" says so, once in a session (a build without
  # the engine, and LUMOS_NO_AD=1, were chosen by the user and stay silent; fit$backend_why has the reason either way)
  if (spec$d > 0L && spec$backend == "auto" && !can_cpp && isTRUE(.lumos_engine$mismatch) && !isTRUE(.lumos_engine$warned)) {
    .lumos_engine$warned <- TRUE
    warning("lumos: the R engine is used instead of the C++ engine (slower): ", .lumos_engine$reason,
      "\n  Set backend = \"r\" to choose the R engine without this warning.", call. = FALSE)
  }
  # 統一的介面：eval(par, grad) 回傳 f、g（外層參數，向量）、par（ψ 已更新）、H（ψ 的 Hessian）。hess(par) 只在沒有 ψ 時有
  # mod：同一個模式、同樣的參數，但單位內部的積分（例如摺疊掉的特定因素）節點較多的版本，給 quad_check 用
  make <- function(points = NULL, obj = spec$objective, be = backend, nd = NULL, mod = NULL) {
    if (!is.null(mod)) {
      lj <- mod$lj
      data <- lapply(mod$data, \(x) if (inherits(x, "torch_tensor")) x else um_t(x))
      chunk <- max(1L, as.integer(chunk %/% 3L))  # 每個單位的節點多兩倍多，一塊的單位少一些，記憶體才不變大
    }
    force(lj)
    force(data)
    if (spec$d == 0L) {
      eng <- um_engine_d0(lj = lj, data = data, prior = prior, n_unit = n, nz_pattern = spec$nz_pattern)
      if (length(psi)) return(c(um_psi(eng, psi, hess = "exact"), list(th = th, backend = "r")))
      return(list(th = th, psi = psi, backend = "r", hess = function(par) eng$hess(par),
        eval = function(par, grad = TRUE) {
          r <- eng$eval(par, grad = grad)
          list(f = r$f, g = if (grad) lumos_pack(r$g_par), par = par)
        }))
    }
    nd <- nd %||% nodes(obj, points)
    if (be == "cpp") {
      # 每個單位各自的節點（Halton）：一塊的「單位 × 節點」不超過一個上限，記憶體才不隨 K 成長（5 維 K 加到 4096、一塊 167 人時用到 22 GB，TE312）。
      # 多執行緒時上限取小一點，Hessian 也比較快（TE307）
      ck <- chunk
      if (isTRUE(nd$per_unit)) ck <- max(1L, min(chunk, (if (threads > 1L) 32768L else 65536L) %/% as.integer(nd$K * nd$M)))
      rows_opt <- if (length(psi) && identical(spec$hessian, "fixed") && identical(obj, "elbo")) "fixed" else TRUE
      e <- tryCatch(lumos_um_engine(lj, data, spec$d, nd, par, psi = psi, chunk = ck, prior = prior, threads = threads, rows = rows_opt, n_class = spec$n_class %||% 1L), error = \(e) conditionMessage(e))
      if (!is.character(e)) return(c(e, list(th = th)))
      # 明確要 C++ 而做不到：報錯。"auto"：警告一次並說原因（以前安靜改用 R 引擎，慢好幾倍而使用者不知道）
      um_backend_fallback(spec$backend, e)
      why <<- e
      backend <<- "r"
    }
    eng <- um_engine(lj, data, n, spec$d, nd, chunk = chunk, prior = prior)
    if (length(psi)) {
      psi_hess <- if (identical(spec$hessian, "fixed")) "fixed" else "exact"
      return(c(um_psi(eng, psi, hess = psi_hess), list(th = th, backend = "r")))
    }
    list(th = th, psi = psi, backend = "r", state = eng$state, hess = function(par) eng$hess(par), unit_values = eng$unit_values,
      eval = function(par, grad = TRUE) {
        r <- eng$eval(par, grad = grad)
        list(f = r$f, g = if (grad) lumos_pack(r$g_par))
      })
  }
  ctx <- new.env(parent = emptyenv())
  ctx$spec <- spec
  # MML 的 Hessian：spec$hessian == "fixed" 或 "auto" 且節點數足夠時（格點 >= 7 或 Halton >= 256）用節點固定逐列算法，否則用一般算法
  hess_mml <- function(eng, par, k_eff = NULL) {
    n_k <- k_eff %||% (if (halton_mml) K_now else spec$points)
    enough_nodes <- if (halton_mml || (!is.null(k_eff) && node_kind == "halton")) n_k >= 256L else n_k >= 7L
    want_fixed <- identical(spec$hessian, "fixed") || (identical(spec$hessian, "auto") && enough_nodes)
    if (want_fixed && identical(eng$backend, "lumos_cpp")) {
      H <- tryCatch(eng$hess(par, fixed = TRUE), error = \(e) NULL)
      if (!is.null(H)) {
        # lumos 是一塊一塊決定的：全部的塊都用上才記 "fixed"，一塊都沒用上記 "exact"，其餘記 "mixed"
        u <- if (is.function(eng$hess_used)) eng$hess_used()
        ctx$records$hessian <- if (is.null(u) || u[1L] == u[2L]) "fixed" else if (u[1L] == 0) "exact" else "mixed"
        if (!identical(ctx$records$hessian, "fixed") && is.function(eng$hess_why)) {
          wh <- eng$hess_why()
          if (length(wh)) ctx$records$hessian_why <- wh
        }
        return(H)
      }
    }
    ctx$records$hessian <- "exact"
    eng$hess(par)
  }
  # 外層 Hessian 只留自由元素
  hess_free <- function(eng, par, k_eff = NULL) as.matrix(hess_mml(eng, par, k_eff = k_eff))[i_free, i_free, drop = FALSE]
  # 保留 Hessian（不是正定也留），lumos_weak() 用。欄位名 H_source 避免 R $ 部分比對撞到 records$hessian
  keep_H <- function(H, kind) {
    ctx$H <- as.matrix(H)
    ctx$records$H_source <- kind
    ctx$H
  }
  ctx$module <- m
  ctx$lj <- lj
  ctx$data <- data
  ctx$n_unit <- n
  ctx$chunk <- chunk
  ctx$make <- make
  ctx$node_kind <- node_kind
  # 節點加多之後的引擎：格點是每一維加 extra 個點，halton 是 K 加倍（同一個點集的前 K 個不變）
  ctx$make_more <- function(extra, mod = NULL) if (halton_mml) make(2L * K_now, mod = mod) else make(spec$points + extra, mod = mod)
  ctx$node_count <- function(extra = NULL) if (halton_mml) (if (is.null(extra)) K_now else 2L * K_now) else spec$points + (extra %||% 0L)
  ctx$records <- list()
  ctx$se_asked <- isTRUE(se) || isTRUE(units)
  call_cb <- function(hook) for (cb in callbacks) if (is.function(cb$hooks[[hook]])) cb$hooks[[hook]](ctx)
  on_eval <- function(stage) function(f, k) {
    ctx$stage <- stage
    ctx$f <- f
    ctx$n_eval <- k
    call_cb("on_eval_end")
  }
  call_cb("on_fit_begin")
  unit_out <- NULL
  n_class <- max(if (is.null(lj) || is.function(lj)) 1L else length(lj), as.integer(spec$n_class %||% 1L))
  if (spec$d == 0L && units) stop("lumos: units = TRUE requires unit-level latent variables (d >= 1)", call. = FALSE)
  if (n_class > 1L && units) stop("lumos: units = TRUE is not available with latent classes yet", call. = FALSE)
  # 學的 embedding 配潛在類別只有 R 引擎
  if (n_class > 1L && spec$embedding == "learned") {
    if (spec$backend == "cpp") stop("lumos: learned embeddings with latent classes run on the R engine only", call. = FALSE)
    backend <- "r"
    why <- "learned embeddings with latent classes run on the R engine only"
  }
  if (spec$embedding == "solved") {
    eng <- make()
    if (length(psi) && identical(spec$psi_method, "cvi")) {
      defs <- cvi_defaults()
      cp_cfg <- utils::modifyList(defs, spec$cvi %||% list())
      # maxit 是外層最多幾輪的上限：沒有另外給 cvi = list(max_rounds = ) 時，取 maxit 與預設輪數較小的那個
      max_r <- if (!is.null(spec$cvi$max_rounds)) {
        cp_cfg$max_rounds
      } else if (!is.null(maxit) && is.finite(maxit)) {
        min(as.integer(maxit), as.integer(cp_cfg$max_rounds))
      } else {
        cp_cfg$max_rounds
      }
      cr <- um_cvi_solve(
        eng, par, th, psi, stack = um_stack_maker(spec$module, lj, data, par, psi, nodes, spec, n, threads),
        chol_pattern = spec$chol_pattern, nz_pattern = spec$nz_pattern,
        S = cp_cfg$S, max_rounds = max_r,
        inner_maxit = cp_cfg$inner_maxit, damp = cp_cfg$damp,
        tol_p = cp_cfg$tol_p, tol_L = cp_cfg$tol_L,
        warm_start = match.arg(cp_cfg$warm_start, c("auto", "laplace", "coarse", "cold")),
        se = isTRUE(se) || isTRUE(units),
        se_eps = cp_cfg$se_eps, se_side = cp_cfg$se_side,
        lower = lo_th, upper = hi_th, free = free,
        threads = threads, seed = spec$seed %||% 1L, on_eval = on_eval("main")
      )
      fit <- list(par = cr$par, value = cr$value, convergence = cr$convergence, counts = cr$counts)
      ctx$fit <- fit
      ctx$records$cvi <- cr$cvi
      if (!is.null(cr$H)) keep_H(cr$H, "CVI profiled linear response")
      if (!is.null(cr$vcov)) {
        ctx$vcov <- cr$vcov
        ctx$vcov_th <- cr$vcov[seq_len(n_th), seq_len(n_th), drop = FALSE]
        ctx$records$se_kind <- "CVI profiled linear response"
      }
      if (fit$convergence != 0L) warning("lumos: CVI did not reach full convergence within max_rounds", call. = FALSE)
    } else {
    fit <- um_optim_cpp(eng, par, maxit = maxit, on_eval = on_eval("main"), lower = lo_th, upper = hi_th, free = free, optimizer = optimizer)
    # halton 而且使用者沒有給 K：自動加節點。在估計值上把 K 加倍，用梯度差 (g2 - g1) 估計「估計值會移動幾個 SE」（取逐參數最大值，
    # 與 3 維以下 quad_check 一致，並同步記錄聯合長度 shift_maha）。超過 k_tol 就用 2K 接著擬合，直到 k_max
    if (halton_mml && is.null(spec$K)) {
      path <- NULL
      V0 <- NULL
      while (K_now < spec$k_max) {
        if (is.null(V0)) {
          V0 <- tryCatch(if (length(psi)) um_psi_se(eng, fit$par, th, psi, side = "forward", free = free, threads = threads)$vcov else solve(hess_free(eng, fit$par, k_eff = K_now)), error = \(e) NULL)
          if (is.null(V0)) break
          V0 <- um_embed_vcov(V0[seq_along(i_free), seq_along(i_free), drop = FALSE], i_free, n_th)
        }
        g1 <- eng$eval(fit$par)$g
        e2 <- make(2L * K_now)
        g2 <- e2$eval(fit$par)$g
        dg <- g2 - g1
        dg[!free] <- 0
        step_v <- as.numeric(V0 %*% dg)
        dv0 <- diag(V0)
        sh_se <- if (any(dv0 > 0)) max(abs(step_v[dv0 > 0]) / sqrt(dv0[dv0 > 0])) else 0
        mh <- sqrt(max(sum(dg * step_v), 0))
        path <- rbind(path, data.frame(K = K_now, shift = sh_se, shift_maha = mh, value = fit$value))
        if (!is.finite(sh_se) || sh_se <= spec$k_tol) break
        K_now <- 2L * K_now
        eng <- e2
        fit <- um_optim_cpp(eng, fit$par, maxit = maxit, on_eval = on_eval("main"), lower = lo_th, upper = hi_th, free = free, optimizer = optimizer)
      }
      ctx$records$nodes_auto <- list(K = K_now, path = path, reached_max = K_now >= spec$k_max)
      if (K_now >= spec$k_max && !is.null(path) && utils::tail(path$shift, 1L) > spec$k_tol) {
        warning("lumos: the estimates still move by ", signif(utils::tail(path$shift, 1L), 2), " SE when the nodes are doubled at K = ", K_now / 2L, "; raise k_max or give K", call. = FALSE)
      }
    }
    ctx$fit <- fit
    if (fit$convergence != 0L) warning("lumos: the optimiser did not converge (code ", fit$convergence, ")", call. = FALSE)
    if (se || units) {
      # 訊息矩陣不是正定時不給標準誤，擬合結果照樣回傳（第二次審查，缺陷 3）
      pd_inv <- function(H, kind = "mml") {
        H <- keep_H(H, kind)
        ev <- if (all(is.finite(H))) eigen(0.5 * (H + t(H)), symmetric = TRUE, only.values = TRUE)$values else NA_real_
        if (anyNA(ev) || min(ev) <= 1e-10 * max(abs(ev))) {
          warning("lumos: the information matrix is not positive definite (", sum(ev <= 0, na.rm = TRUE), " eigenvalues not above zero); no standard errors", call. = FALSE)
          return(NULL)
        }
        solve(H)
      }
      if (length(psi)) {
        kp <- new.env(parent = emptyenv())
        s <- tryCatch(um_psi_se(eng, fit$par, th, psi, free = free, keep = kp, threads = threads), error = \(e) {
          if (!grepl("not positive definite", conditionMessage(e), fixed = TRUE)) stop(e)
          warning(conditionMessage(e), "; no standard errors", call. = FALSE)
          NULL
        })
        if (!is.null(kp$H)) keep_H(kp$H, "psi layer, forward differences")
        if (!is.null(s)) {
          fit$par <- s$par
          ctx$fit <- fit
          n_psi <- nrow(s$vcov) - length(i_free)
          ctx$vcov <- um_embed_vcov(s$vcov, c(i_free, n_th + seq_len(n_psi)), n_th + n_psi)
        }
      } else if (spec$objective == "mml") {
        ctx$vcov <- um_embed_vcov(pd_inv(hess_free(eng, fit$par)), i_free, n_th)
      } else if (length(fixed)) {
        stop("lumos: fixed with a ", spec$objective, " objective needs the sandwich, which is not done yet", call. = FALSE)
      } else {
        # 只算一次 Hessian，避免重複計算；若顯式要求 hessian = "fixed"（例如 ELBO M > 1），優先走逐列節點固定 Hessian
        H_eval <- if (identical(spec$hessian, "fixed") && identical(eng$backend, "lumos_cpp")) {
          hess_mml(eng, fit$par)
        } else {
          eng$hess(fit$par)
        }
        if (is.null(pd_inv(H_eval, spec$objective))) {
          ctx$vcov <- NULL
        } else {
          # 目標不是邊際概似：三明治（對抗審查 M5）。每個單位的值由 R 引擎給
          er <- if (identical(eng$backend, "r")) eng else make(be = "r")
          ctx$vcov <- um_sandwich(er, fit$par, H_eval, lower = lo_th, upper = hi_th)$vcov
          ctx$records$se_kind <- "sandwich"
        }
      }
      if (length(psi) && spec$objective != "mml") warning("lumos: with a psi layer the standard errors of a ", spec$objective, " objective have no sandwich correction yet", call. = FALSE)
      if (!is.null(ctx$vcov)) ctx$vcov_th <- ctx$vcov[seq_len(n_th), seq_len(n_th), drop = FALSE]
    }
    }
    if (units && is.null(ctx$vcov)) {
      warning("lumos: no unit posteriors without a positive definite information matrix", call. = FALSE)
    } else if (units) {
      if (nodes(spec$objective)$M != 1L) stop("lumos: units = TRUE needs one node set", call. = FALSE)
      # halton：每個單位自己的後驗用 k_units 個節點（只多一趟），參數不確定性那一項沿用擬合的 K。
      # 擬合的節點就是引擎的節點：用到它們的那幾趟（差分的 2P 趟；格點時連同基準那一趟）走 C++ 的 "unit_post"
      nd_fit <- nodes(spec$objective)
      nd_base <- if (halton_mml && spec$k_units > K_now) nodes(spec$objective, spec$k_units) else nd_fit
      vcov_vars <- if (nrow(ctx$vcov) == n_th) th else c(th, psi)
      unit_out <- um_units_total(lj, fit$par, data, spec$d, nd_base, ctx$vcov, vcov_vars,
        chunk = chunk, nodes_jac = nd_fit, lower = lo_th, upper = hi_th, eng = eng, eng_nodes = nd_fit)
    }
  } else {
    if (length(psi)) stop("lumos: the psi layer needs solved embeddings", call. = FALSE)
    # the route follows the objective: iwae is fitted by IWVI (K draws per unit), elbo by the learned-embedding optimizer
    if (spec$objective == "iwae" && K_now <= 1L && n_class == 1L) {
      stop("lumos: learned embeddings with objective = \"iwae\" need K > 1 draws per unit (for example K = 16)", call. = FALSE)
    }
    if (spec$objective == "elbo" && !is.null(spec$K) && spec$K > 1L) {
      warning("lumos: K is not used with objective = \"elbo\" (use objective = \"iwae\" for K importance draws)", call. = FALSE)
    }
    iwvi <- spec$objective == "iwae" && K_now > 1L && n_class == 1L
    if (iwvi) {
      # IWVI 直接從初始參數出發（不跑無正則化的解的 Laplace，避免短測驗二元模式在 Laplace 發生 Heywood 崩潰汙染起點；實驗記錄 TE313/TE317）
      hp <- spec$iwvi
      tr <- um_iwvi(lj, par, data, spec$d, K = K_now, batch = hp$batch, steps = hp$steps, lr = hp$lr, seed = spec$seed, prior = prior,
        lower = lo_th, upper = hi_th)
      fit <- list(par = tr$par, emb = tr$emb, value = NA_real_, convergence = 0L)
      eng <- NULL
      ctx$records$iwvi <- list(K = K_now, batch = tr$batch, steps = tr$steps, refine = spec$refine)
      if (spec$refine == "one_step") {
        mk_nd <- function(k) {
          nd <- lumos_nodes(spec$d, "iwae", K = as.integer(k), M = 1L, seed = spec$seed, per_unit = n, kind = "halton",
            scale = spec$node_scale %||% 1.3)
          nd$objective <- "mml"
          nd
        }
        # 3 維以下（或使用者給了 points）：MML 引擎用格點，和解的路徑同一條規則。4 維以上用各自的 Halton。
        # 節點物件留著：units 用同一個物件，才能交給 C++ 的 "unit_post"
        nd_eng <- if (node_kind == "grid") nodes("mml") else mk_nd(hp$k_mle)
        eng <- make(obj = "mml", nd = nd_eng)
        k_ref <- if (node_kind == "grid") spec$points else as.integer(hp$k_mle)
        # any failure of the Newton steps (Hessian not positive definite, a step that cannot be evaluated or does not
        # decrease): fall back to the outer optimizer below
        os <- tryCatch(um_one_step(eng, list(hess = function(par) hess_mml(eng, par, k_eff = k_ref)), tr$par,
          lower = lo_th, upper = hi_th), error = \(e) NULL)
        if (!is.null(os) && os$left <= 0.1) {
          fit$par <- os$par
          fit$value <- os$value
          if (!is.null(os$H)) keep_H(os$H, "one step to the MLE")
          ctx$vcov <- os$vcov
          ctx$records$se_kind <- "one step to the MLE"
        } else {
          f2 <- um_optim_cpp(eng, tr$par, maxit = maxit, on_eval = on_eval("refine"), lower = lo_th, upper = hi_th)
          fit$par <- f2$par
          fit$value <- f2$value
          fit$convergence <- f2$convergence
          if (f2$convergence != 0L) warning("lumos: the optimiser did not converge (code ", f2$convergence, ")", call. = FALSE)
          H <- keep_H(hess_mml(eng, f2$par, k_eff = k_ref), "MML optimiser after IWVI")
          ev <- if (all(is.finite(H))) eigen(0.5 * (H + t(H)), symmetric = TRUE, only.values = TRUE)$values else NA_real_
          if (anyNA(ev) || min(ev) <= 1e-10 * max(abs(ev))) {
            warning("lumos: the information matrix is not positive definite; no standard errors", call. = FALSE)
          } else {
            ctx$vcov <- solve(0.5 * (H + t(H)))
          }
          ctx$records$se_kind <- "MML optimiser after IWVI"
          ctx$records$iwvi$fallback <- if (is.null(os)) "the Hessian at the IWVI estimate is not positive definite" else sprintf("after %d Newton steps the estimate would still move %.2f SE", os$steps, os$left)
          ctx$records$iwvi$fallback_evals <- f2$counts[[1L]]
        }
        ctx$records$iwvi <- c(ctx$records$iwvi, list(moved = os$moved, left = os$left, newton_steps = os$steps, nodes = node_kind,
          k_mle = if (node_kind == "grid") NA_integer_ else hp$k_mle))
        if (units) {
          if (is.null(ctx$vcov)) {
            warning("lumos: no unit posteriors without a positive definite information matrix", call. = FALSE)
          } else {
            # 格點的值與 K、M、seed 無關，所以和原本另建的格點相同；Halton 的 Jacobian 節點本來就是 K = k_mle 的這一組。
            # 平均與 SD 用 max(k_mle, k_units) 個節點：多於 k_mle 時那一趟另建節點、走 R，其餘（2P 趟差分）走 C++
            nd_j <- nd_eng
            k_u <- max(as.integer(hp$k_mle), spec$k_units)
            nd_u <- if (node_kind == "grid" || k_u == as.integer(hp$k_mle)) nd_eng else mk_nd(k_u)
            unit_out <- um_units_total(lj, fit$par, data, spec$d, nd_u, ctx$vcov, th, chunk = chunk, nodes_jac = nd_j,
              lower = lo_th, upper = hi_th, eng = eng, eng_nodes = nd_eng)
          }
        }
      } else {
        if (se) warning("lumos: standard errors are not computed when refine = \"none\" under IWVI", call. = FALSE)
        if (units) {
          warning("lumos: returning learned variational unit posteriors (parameter uncertainty not included when refine = \"none\")", call. = FALSE)
          unit_out <- list(mean = tr$emb$m$detach(), sd_plugin = tr$emb$ls$detach()$exp(), sd = tr$emb$ls$detach()$exp())
        }
      }
      ctx$fit <- fit
    } else {
    # 學的 ELBO：先試解的 Laplace 當起點；若 Laplace 未收斂或參數跑太遠（Heywood 崩潰），改用原起點 par 與 m = 0
    start_par <- par
    emb <- list(m = torch_zeros(c(n, n_class * spec$d), dtype = dt64()), s = torch_zeros(c(n, n_class * spec$d, spec$d), dtype = dt64()))
    e0 <- make(obj = "laplace", be = "r")
    if (backend == "cpp") e0c <- make(obj = "laplace", be = "cpp")
    f0 <- tryCatch(um_optim_cpp(if (backend == "cpp") e0c else e0, par, maxit = maxit, on_eval = on_eval("start"), lower = lo_th, upper = hi_th),
      error = \(e) NULL)
    if (!is.null(f0) && identical(f0$convergence, 0L) && max(abs(lumos_pack(f0$par) - lumos_pack(par))) < 5) {
      if (backend == "cpp") tryCatch(e0$eval(f0$par, grad = FALSE), error = \(e) NULL)
      start_par <- f0$par
      emb$m <- torch_cat(c(list(e0$state$u), e0$state$uc), dim = 2L)$clone()
    }
    eng <- if (backend == "cpp") tryCatch(lumos_um_engine(lj, data, spec$d, nodes(spec$objective), par, chunk = chunk, prior = prior, threads = threads, embed = "learned"),
      error = \(e) {
        if (grepl("no upper bound", conditionMessage(e), fixed = TRUE)) stop(e)
        why <<- conditionMessage(e)
        NULL
      })
    if (is.null(eng)) {
      if (backend == "cpp") um_backend_fallback(spec$backend, why)
      backend <- "r"
      eng <- um_engine(lj, data, n, spec$d, nodes(spec$objective), embed = "learned", chunk = chunk, prior = prior)
    }
    fit <- um_optim(eng, start_par, emb, maxit = maxit, on_eval = on_eval("main"), lower = lo_th, upper = hi_th, optimizer = optimizer)
    ctx$fit <- fit
    if (fit$convergence != 0L) warning("lumos: the optimiser did not converge (code ", fit$convergence, ")", call. = FALSE)
    if (se) {
      # 線性反應：把每個單位的中心與尺度消掉之後的 Hessian。由 R 引擎用自動微分算
      er <- if (is.function(eng$lr_hess)) eng else um_engine(lj, data, n, spec$d, nodes(spec$objective), embed = "learned", chunk = chunk, prior = prior)
      Hl <- tryCatch(as.matrix(er$lr_hess(fit$par, fit$emb)), error = \(e) {
        warning(conditionMessage(e), "; no standard errors", call. = FALSE)
        NULL
      })
      if (!is.null(Hl)) {
        Hl <- keep_H(Hl, "linear response")
        ev <- if (all(is.finite(Hl))) eigen(Hl, symmetric = TRUE, only.values = TRUE)$values else NA_real_
        if (anyNA(ev)) {
          warning("lumos: the information matrix has non-finite entries; no standard errors", call. = FALSE)
        } else if (min(ev) <= 1e-10 * max(abs(ev))) {
          warning("lumos: the information matrix is not positive definite; no standard errors", call. = FALSE)
        } else {
          ctx$vcov <- solve(Hl)
          ctx$records$se_kind <- "linear response"
        }
      }
    }
    if (units) {
      warning("lumos: returning learned variational unit posteriors (parameter uncertainty not included)", call. = FALSE)
      A_emb <- um_learned(fit$emb$m$detach(), fit$emb$s$detach())$A
      sd_emb <- A_emb$pow(2)$sum(dim = 3L)$clamp(min = 0)$sqrt()
      unit_out <- list(mean = fit$emb$m$detach(), sd_plugin = sd_emb, sd = sd_emb)
    }
    }
  }
  ctx$engine <- eng
  if (!is.null(eng) && is.function(eng$colour_info)) {
    ci <- eng$colour_info()
    if (!is.null(ci)) ctx$records$psi_colour <- ci
  }
  if (!is.null(eng) && is.function(eng$rows_why)) {
    rw <- eng$rows_why()
    if (length(rw)) ctx$records$psi_rows_why <- rw
  }
  call_cb("on_fit_end")
  # 把估計值寫回模組，之後可以照平常的 nn_module 使用
  if (!is.null(m)) with_no_grad(for (nm in names(fit$par)) m$parameters[[nm]]$copy_(fit$par[[nm]]))
  nm_all <- unlist(lapply(c(th, psi), \(k) rep(k, fit$par[[k]]$numel())))
  # 元素名稱：a[1]、a[2]……（只有一個元素時就是名稱本身）
  nm_el <- unlist(lapply(th, \(k) if (fit$par[[k]]$numel() == 1L) k else sprintf("%s[%d]", k, seq_len(fit$par[[k]]$numel()))))
  H_out <- ctx$H
  if (!is.null(H_out) && nrow(H_out) == length(i_free)) dimnames(H_out) <- list(nm_el[i_free], nm_el[i_free])
  if (length(fixed)) {
    ctx$records$fixed <- nm_el[-i_free]
    ctx$records$fixed_mask <- !free
  }
  structure(list(module = m, spec = spec, par = fit$par, emb = fit$emb, value = fit$value, convergence = fit$convergence, counts = fit$counts, backend = backend,
    backend_why = why, engine = eng, records = ctx$records, vcov = ctx$vcov, hessian = H_out,
    se = if (!is.null(ctx$vcov)) stats::setNames(sqrt(diag(ctx$vcov)), nm_all[seq_len(nrow(ctx$vcov))]), units = unit_out,
    data = data, chunk = chunk, chunk_orig = chunk_orig), class = "lumos_fit")
}

# CVI 的 S 組抽樣點疊成一次求值用的引擎。模組要有 prior_stacked(S)，lj 要認得資料欄 draw__（每個單位用第幾組）。
# 不支援時回傳 NULL。環境變數 LUMOS_CVI_NO_STACK 關掉它（只給量測用）
um_stack_maker <- function(module, lj, data, par, psi, nodes, spec, n, threads) {
  if (!is.list(module) || !is.function(module$prior_stacked) || !is.function(lj) || nzchar(Sys.getenv("LUMOS_CVI_NO_STACK"))) return(NULL)
  nd <- nodes(spec$objective)
  if (isTRUE(nd$per_unit) || nd$M != 1L || (spec$n_class %||% 1L) > 1L) return(NULL)
  function(S, points = NULL) {
    if (!is.null(points)) nd <- nodes(spec$objective, min(points, as.integer(spec$points)))
    dat <- lapply(data, \(t) t$`repeat`(c(S, rep(1L, t$ndim - 1L))))
    dat$draw__ <- lumos_tensor(matrix(rep(as.numeric(seq_len(S) - 1L), each = n), ncol = 1L))
    big <- par
    for (v in psi) big[[v]] <- torch_zeros(par[[v]]$numel() * S, dtype = dt64())
    # 一塊的 單位 x 節點 不超過約 6 萬：再大時單次運算已經夠大，疊更多沒有好處，只多用記憶體
    ck <- min(max(256L, 65536L %/% as.integer(nd$K * nd$M)), as.integer(ceiling(n * S / max(1L, threads))))
    lumos_um_engine(lj, dat, spec$d, nd, big, psi = psi, chunk = ck, prior = um_prior_f64(module$prior_stacked(S)), threads = threads)
  }
}

# ---- 自然尺度：點估計、Jacobian、報告 ----
# 外層參數（未受限尺度）→ 自然尺度的函數與它的標示。點估計只要這個函數，不需要 vcov（coef()、summary() 在 se = FALSE 時也用它）
# 模式可以帶 natural(par)：回傳具名的張量 list（外層參數在自然尺度的值，加上算出來的量）。沒有就照參數本身報告
um_nat_core <- function(fit) {
  need_tensors(fit$par)
  md <- fit$spec$module
  psi <- fit$spec$psi
  th <- setdiff(names(fit$par), psi)
  tr <- um_tr(md)
  nat <- if (is.function(tr$to_natural)) tr$to_natural else function(par) par[th]
  x0 <- lumos_pack(fit$par[th])
  at_x <- function(x, keep = NULL) {
    par <- fit$par
    at <- 0L
    for (nm in th) {
      n <- par[[nm]]$numel()
      par[[nm]] <- x$narrow(1L, at + 1L, n)$reshape(par[[nm]]$shape)
      at <- at + n
    }
    out <- nat(par)
    if (is.environment(keep)) {
      keep$shapes <- lapply(out, \(t) t$shape)
      keep$var <- unlist(lapply(names(out), \(nm) rep(nm, out[[nm]]$numel())))
    }
    if (length(out) == 0L) return(torch_zeros(0L, dtype = dt64()))
    torch_cat(lapply(unname(out), \(t) t$reshape(-1L)))
  }
  kp <- new.env(parent = emptyenv())
  est <- as.numeric(with_no_grad(at_x(um_t(x0), keep = kp)))
  nm <- if (length(tr$names) == length(est)) tr$names else {
    unlist(lapply(names(kp$shapes), \(v) {
      n <- prod(as.integer(kp$shapes[[v]]))
      if (n == 1L) v else sprintf("%s[%d]", v, seq_len(n))
    }))
  }
  kind <- if (length(tr$kinds) == length(est)) tr$kinds else rep("outer", length(est))
  # 算出來的量：常數（例如 lkj_corr 相關矩陣的對角 1）與重複的元素（對稱矩陣的另一半）不列。
  # 不必求 Jacobian：沿一個固定方向移一小步，不動的是常數，估計值與變化量都相同的是重複
  keep <- rep(TRUE, length(est))
  if (any(kind == "derived") && length(x0) > 0L) {
    dir <- sin(seq_along(x0) * 1.37 + 0.3)
    moved <- as.numeric(with_no_grad(at_x(um_t(x0 + 1e-3 * dir))))
    ch <- moved - est
    key <- paste(signif(est, 12), signif(ch, 8))
    keep <- !(kind == "derived" & (ch == 0 | duplicated(key)))
  }
  list(md = md, psi = psi, th = th, x0 = x0, k = length(x0), at_x = at_x, est = est, names = nm, kind = kind,
    keep = keep, shapes = kp$shapes, var = kp$var %||% character())
}

# 自然尺度向量 fn(x) 對未受限尺度 x0 的 Jacobian [m, k]：lumos_jacrev()（一次 vmap 的反向傳播）。
# 做不到（fn 裡有不能 vmap 的運算）時逐列反傳
um_jacobian <- function(fn, x0) {
  k <- length(x0)
  J <- tryCatch(lumos_jacrev(fn)(um_t(x0)), error = \(e) NULL)
  if (is.null(J)) {
    x <- um_t(x0)$requires_grad_(TRUE)
    y <- with_enable_grad(fn(x))
    m <- y$numel()
    if (m == 0L || k == 0L) return(matrix(0, m, k))
    if (!y$requires_grad) return(matrix(0, m, k))
    J <- torch_stack(lapply(seq_len(m), \(i) um_grad(y[i], list(x))[[1L]]))
  }
  m <- if (J$dim() == 0L) 1L else as.integer(J$numel() / max(k, 1L))
  matrix(as.numeric(J$detach()$cpu()), m, k)
}

# 自然尺度的點估計，不需要 vcov（se = FALSE 或 Hessian 非正定時 coef()／summary() 也用它）。ψ 層變數照原樣列在後面
um_natural_est <- function(object) {
  nc <- um_nat_core(object)
  out <- data.frame(par = nc$names, layer = nc$kind, estimate = nc$est)[nc$keep, , drop = FALSE]
  if (length(nc$psi)) {
    ep <- lumos_pack(object$par[nc$psi])
    np <- unlist(lapply(nc$psi, \(v) sprintf("%s[%d]", v, seq_len(object$par[[v]]$numel()))))
    out <- rbind(out, data.frame(par = np, layer = "psi", estimate = ep))
  }
  rownames(out) <- NULL
  out
}

# 外層參數在自然尺度的值與共變數，加上 ψ 層變數（照原樣）。var 是每個元素所屬的變數名稱，shape 是每個變數的形狀。給 um_cut() 用
# 沒有共變數（lumos_fit(se = FALSE)）時只給值，vcov 是 NULL
lumos_natural <- function(fit) {
  nc <- um_nat_core(fit)
  psi <- nc$psi
  k <- nc$k
  has_v <- !is.null(fit$vcov)
  J <- if (has_v && k > 0L && length(nc$est) > 0L) um_jacobian(nc$at_x, nc$x0) else matrix(0, length(nc$est), k)
  np <- if (has_v) nrow(fit$vcov) - k else sum(vapply(fit$par[psi], \(t) as.numeric(t$numel()), 0))
  # ψ 層變數接在後面，Jacobian 是單位矩陣
  Jall <- rbind(cbind(J, matrix(0, nrow(J), np)), cbind(matrix(0, np, k), diag(np)))
  est <- c(nc$est, if (np > 0L) lumos_pack(fit$par[psi]))
  shapes <- nc$shapes
  for (nm in psi) shapes[[nm]] <- fit$par[[nm]]$shape
  md <- nc$md
  # 模式帶 transform$shapes、transform$order 時，保留原始多維形狀與攤平順序（呼叫端還原矩陣用）
  tr <- um_tr(md)
  if (is.list(tr$shapes)) {
    for (nm in intersect(names(tr$shapes), names(shapes))) shapes[[nm]] <- tr$shapes[[nm]]
  }
  ord <- if (is.character(tr$order)) tr$order else "row"
  list(est = est, vcov = if (has_v) Jall %*% fit$vcov %*% t(Jall), jacobian = if (has_v) Jall, var = c(nc$var, unlist(lapply(psi, \(nm) rep(nm, fit$par[[nm]]$numel())))), shape = shapes, order = ord)
}

# 自然尺度的報告：估計值、標準誤（delta method，Jacobian 用自動微分）、區間。需要 lumos_fit(se = TRUE)
# 區間：轉換是逐元素的（Jacobian 是對角的）就把未受限尺度的區間端點換過去，否則用 估計值 ± z·SE
lumos_report <- function(fit, level = 0.95) {
  if (is.null(fit$vcov)) stop("lumos: lumos_report() needs lumos_fit(se = TRUE)", call. = FALSE)
  nc <- um_nat_core(fit)
  psi <- nc$psi
  k <- nc$k
  x0 <- nc$x0
  J <- if (k > 0L && length(nc$est) > 0L) um_jacobian(nc$at_x, x0) else matrix(0, length(nc$est), k)
  V <- fit$vcov[seq_len(k), seq_len(k), drop = FALSE]
  est <- nc$est
  se <- sqrt(pmax(diag(J %*% V %*% t(J)), 0))
  z <- stats::qnorm(0.5 + level / 2)
  se_x <- sqrt(diag(V))
  # 逐列檢查：凡 Jacobian 僅依賴單一未受限參數的外層自然尺度輸出，若點估計嚴格介於兩端點之間（單調），即換過去當區間端點；
  # 不會因同一模式裡有 ordered / lkj_corr 就連累所有 exp 尺度參數退回對稱 Wald 區間
  lower <- est - z * se
  upper <- est + z * se
  if (nrow(J) > 0L && k > 0L) {
    nz_cnt <- rowSums(J != 0)
    one_dep <- which(nc$kind == "outer" & nz_cnt == 1L)
    if (length(one_dep) > 0L) {
      # 按所依賴的未受限參數 j 分組，避免重複計算
      j_of <- vapply(one_dep, \(i) which(J[i, ] != 0)[1L], integer(1))
      for (j in unique(j_of)) {
        rows_j <- one_dep[j_of == j]
        e1 <- as.numeric(with_no_grad(nc$at_x(um_t(replace(x0, j, x0[j] - z * se_x[j])))))[rows_j]
        e2 <- as.numeric(with_no_grad(nc$at_x(um_t(replace(x0, j, x0[j] + z * se_x[j])))))[rows_j]
        lo_j <- pmin(e1, e2)
        hi_j <- pmax(e1, e2)
        ok_mono <- !is.na(lo_j) & !is.na(hi_j) & (lo_j <= est[rows_j]) & (est[rows_j] <= hi_j) & (hi_j > lo_j)
        if (any(ok_mono)) {
          lower[rows_j[ok_mono]] <- lo_j[ok_mono]
          upper[rows_j[ok_mono]] <- hi_j[ok_mono]
        }
      }
    }
  }
  out <- data.frame(par = nc$names, layer = nc$kind, estimate = est, se = se, lower = lower, upper = upper)[nc$keep, , drop = FALSE]
  if (length(psi) && nrow(fit$vcov) > k) {
    ep <- lumos_pack(fit$par[psi])
    sp <- sqrt(diag(fit$vcov))[k + seq_along(ep)]
    np <- unlist(lapply(psi, \(v) sprintf("%s[%d]", v, seq_len(fit$par[[v]]$numel()))))
    out <- rbind(out, data.frame(par = np, layer = "psi", estimate = ep, se = sp, lower = ep - z * sp, upper = ep + z * sp))
  } else if (length(psi) && !is.null(fit$records$cvi$psi_sd)) {
    ep <- lumos_pack(fit$par[psi])
    sp <- as.numeric(fit$records$cvi$psi_sd)
    np <- unlist(lapply(psi, \(v) sprintf("%s[%d]", v, seq_len(fit$par[[v]]$numel()))))
    out <- rbind(out, data.frame(par = np, layer = "psi", estimate = ep, se = sp, lower = ep - z * sp, upper = ep + z * sp))
  }
  rownames(out) <- NULL
  out
}

print.lumos_fit <- function(x, digits = 4L, ...) {
  obj_lbl <- if (isTRUE(x$spec$module$bayes) && identical(x$spec$objective, "mml")) "map" else x$spec$objective
  psi_lbl <- if (length(x$spec$psi %||% character()) > 0L) {
    if (identical(x$spec$psi_method, "cvi")) {
      sprintf(", psi = cvi(S = %d)", as.integer(x$records$cvi$S %||% x$spec$cvi$S %||% 16L))
    } else {
      ", psi = laplace"
    }
  } else ""
  cat(sprintf("lumos_fit (%s / %s%s, d = %d, backend = %s): obj = %.4f, conv = %d\n",
    x$spec$embedding, obj_lbl, psi_lbl, x$spec$d, x$backend,
    if (is.finite(x$value)) x$value else NA_real_, as.integer(x$convergence)))
  um_print_methods(x$records$methods)
  tab <- as.data.frame(summary(x))
  print(utils::head(tab, 20L), digits = digits, row.names = FALSE)
  if (nrow(tab) > 20L) cat(sprintf("... (%d more parameters; use summary() or lumos_report())\n", nrow(tab) - 20L))
  if (is.null(x$vcov)) cat("(refit with se = TRUE for standard errors and intervals)\n")
  fl <- um_flat_direction(x)
  if (!is.null(fl)) {
    cat(sprintf(paste0("note: the objective is nearly flat in one direction (smallest eigenvalue of the scaled Hessian %.2g, ",
      "below 0.001). It involves %s. The model may not be identified (for example a free scale of a latent variable ",
      "next to free slopes), and these standard errors are then not to be trusted; see lumos_weak().\n"),
      fl$value, paste(fl$par, collapse = ", ")))
  }
  invisible(x)
}

# 幾乎平的方向：把保留的外層 Hessian 縮放成對角線是 1，最小特徵值低於 tol 就回報那個方向上權重大的參數。
# 縮放之後和參數的單位無關（未縮放的條件數會被共變量的尺度帶著跑）。門檻 1e-3 和 jaba.rtmb 的山脊檢查相同：
# 斜率與潛在變項 SD 都自由的 2PL（不可識別）在 15 個種子上是 -1e-8 到 8e-4，可識別的 2PL 是 0.05 到 0.2
um_flat_direction <- function(fit, tol = 1e-3, top = 5L) {
  H <- fit$hessian
  if (is.null(H) || !is.matrix(H) || nrow(H) < 2L || !all(is.finite(H))) return(NULL)
  H <- 0.5 * (H + t(H))
  d <- diag(H)
  if (any(d <= 0)) return(NULL)
  e <- eigen(H / sqrt(outer(d, d)), symmetric = TRUE)
  i <- which.min(e$values)
  if (e$values[i] >= tol) return(NULL)
  v <- e$vectors[, i]
  nm <- rownames(H) %||% paste0("p", seq_len(nrow(H)))
  j <- order(-abs(v))
  j <- j[v[j]^2 > 0.05]
  if (length(j) == 0L) j <- order(-abs(v))[1L]
  list(value = e$values[i], par = nm[utils::head(j, top)])
}

# 有 vcov：完整報告（估計值、SE、區間）。沒有：自然尺度的點估計，se／lower／upper 為 NA（欄位與有 vcov 時相同）
summary.lumos_fit <- function(object, level = 0.95, ...) {
  if (!is.null(object$vcov)) {
    out <- lumos_report(object, level = level)
  } else {
    out <- um_natural_est(object)
    out$se <- NA_real_
    out$lower <- NA_real_
    out$upper <- NA_real_
  }
  # records$methods：呼叫端（jaba.torch）說明每個潛在變項用的方法與生效的先驗，印在表的前面
  if (length(object$records$methods)) {
    attr(out, "methods") <- object$records$methods
    class(out) <- c("summary.lumos_fit", "data.frame")
  }
  out
}
um_print_methods <- function(x) {
  for (l in x) cat(strwrap(l, width = max(getOption("width"), 60L), indent = 2L, exdent = 4L), sep = "\n")
}
#' @export
print.summary.lumos_fit <- function(x, ...) {
  um_print_methods(attr(x, "methods"))
  print(as.data.frame(x), ...)
  invisible(x)
}
#' @export
as.data.frame.summary.lumos_fit <- function(x, ...) {
  attr(x, "methods") <- NULL
  class(x) <- "data.frame"
  x
}

# natural = TRUE：自然尺度的點估計（不論有沒有 vcov，名稱與長度一致）。FALSE：未受限尺度的參數向量
coef.lumos_fit <- function(object, natural = TRUE, ...) {
  if (isTRUE(natural)) {
    r <- um_natural_est(object)
    return(stats::setNames(r$estimate, r$par))
  }
  est <- lumos_pack(object$par)
  nm <- unlist(lapply(names(object$par), \(v) {
    k <- object$par[[v]]$numel()
    if (k == 1L) v else sprintf("%s[%d]", v, seq_len(k))
  }))
  stats::setNames(est, nm)
}

# natural = FALSE（預設）：擬合用的未受限尺度（log、logit 等轉換之後），列與欄照 coef(natural = FALSE) 的外層參數。
# natural = TRUE：外層參數在自然尺度的共變異（delta method），名稱和 coef() 的外層部分相同
vcov.lumos_fit <- function(object, natural = FALSE, ...) {
  if (is.null(object$vcov)) stop("vcov.lumos_fit: refit with se = TRUE", call. = FALSE)
  if (!isTRUE(natural)) return(object$vcov)
  nc <- um_nat_core(object)
  k <- nc$k
  outer <- nc$keep & nc$kind == "outer"
  J <- if (k > 0L && length(nc$est) > 0L) um_jacobian(nc$at_x, nc$x0) else matrix(0, length(nc$est), k)
  V <- J %*% object$vcov[seq_len(k), seq_len(k), drop = FALSE] %*% t(J)
  V <- V[outer, outer, drop = FALSE]
  dimnames(V) <- list(nc$names[outer], nc$names[outer])
  V
}

# 自然尺度的區間，和 summary() 的 lower、upper 相同（單調轉換的參數是把未受限尺度的端點換過去，不是對稱的 Wald 區間）。
# stats 的預設方法拿 coef()（自然尺度、含共用層）去配 vcov()（未受限尺度、只有外層），名稱對不上，會回一整片 NA
confint.lumos_fit <- function(object, parm = NULL, level = 0.95, ...) {
  if (is.null(object$vcov)) stop("confint.lumos_fit: refit with se = TRUE", call. = FALSE)
  r <- lumos_report(object, level = level)
  out <- cbind(r$lower, r$upper)
  a <- (1 - level) / 2
  dimnames(out) <- list(r$par, sprintf("%s %%", format(100 * c(a, 1 - a), trim = TRUE, digits = 3)))
  if (is.null(parm)) return(out)
  if (is.numeric(parm)) return(out[parm, , drop = FALSE])
  # 可以給整個變數的名稱（"b"）或單一元素（"b[2]"）
  hit <- r$par %in% parm | sub("\\[.*$", "", r$par) %in% parm
  bad <- setdiff(parm, c(r$par, sub("\\[.*$", "", r$par)))
  if (length(bad) > 0L) stop("confint.lumos_fit: no parameter named ", paste(bad, collapse = ", "), call. = FALSE)
  out[hit, , drop = FALSE]
}

# 觀測數。有單位層潛在變項（求積或列舉）時是獨立單位的個數（人數），和 mirt、lavaan、jaba.rtmb 的算法相同，
# BIC() 用的就是它。沒有單位層潛在變項時是有觀測的資料列數（同 lm、lme4）。type = "rows" 一律給列數
nobs.lumos_fit <- function(object, type = c("auto", "units", "rows"), ...) {
  type <- match.arg(type)
  md <- object$spec$module
  rows <- object$nobs %||% md$n_obs
  units <- md$n_unit
  ok <- function(n) !is.null(n) && length(n) == 1L && is.finite(n) && n > 0
  if (type == "auto") type <- if (ok(units)) "units" else "rows"
  n <- if (type == "units") { if (ok(units)) units else rows } else if (ok(rows)) rows else units
  if (!ok(n)) NA_integer_ else as.integer(n)
}

# 只有純 MML（邊際概似、沒有先驗與 Jacobian）的目標值才是對數概似。MAP 含先驗、ELBO／IWAE／Laplace 是近似或下界：
# 照樣回傳但發警告，丟進 AIC()／BIC()／LRT 要自己負責。MAP 的配適物件帶著 loglik（估計值上不含先驗的對數概似，
# jaba.torch 會算）時就用它，不警告
logLik.lumos_fit <- function(object, ...) {
  if (is.null(object$value) || !is.finite(object$value)) {
    warning("logLik: the fit has no finite objective value (e.g. IWVI without the Newton refinement); returning NA", call. = FALSE)
    return(structure(NA_real_, df = NA_integer_, nobs = nobs(object), class = "logLik"))
  }
  md <- object$spec$module
  ll <- object$loglik
  has_ll <- is.numeric(ll) && length(ll) == 1L && is.finite(ll)
  bound <- !identical(object$spec$objective, "mml") || identical(object$spec$psi_method, "cvi")
  if (bound || (isTRUE(md$bayes) && !has_ll)) {
    warning("logLik: fit is penalized (MAP) or variational bound (ELBO/CVI), not pure marginal log-likelihood", call. = FALSE)
  }
  val <- if (has_ll) ll else -as.numeric(object$value)
  df <- length(lumos_pack(object$par[setdiff(names(object$par), object$spec$psi)])) - length(object$records$fixed)
  structure(val, df = df, nobs = nobs(object), class = "logLik")
}

# C++ 引擎跑不了這個模型（通常是 tape 錄不下來）。asked 是使用者給的 backend
um_backend_fallback <- function(asked, reason) {
  if (identical(asked, "cpp")) {
    stop("lumos: backend = \"cpp\" was asked for, but the C++ engine cannot run this model: ", reason, call. = FALSE)
  }
  warning("lumos: the C++ engine cannot run this model, so the R engine is used instead (slower): ", reason,
    "\n  Set backend = \"r\" to choose the R engine without this warning.", call. = FALSE)
}
