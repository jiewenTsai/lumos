# 外層計算（搬移第 1 步，2026-12-14）：只吃閉包、數值向量、矩陣與 control list 的純計算。
# 從上層套件原樣搬來，數值行為不變。

# Hessian 變成複數矩陣時，虛部全為 0 取實部，否則當作算不出來
lumos_real_matrix <- function(h) {
  d <- dim(h)
  if (is.complex(h)) {
    if (any(Im(h) != 0)) return(matrix(NaN, d[1], d[2]))
    h <- Re(h)
  }
  matrix(as.numeric(h), d[1], d[2])
}

# 前向差分 Hessian（對解析梯度差分），對稱化。界展開到參數長度（以前預設長度 1，d > 1 又不給界時出錯）
lumos_fd_hessian_forward <- function(gr, p, g0, lower = -Inf, upper = Inf) {
  d <- length(p)
  lower <- rep_len(lower, d)
  upper <- rep_len(upper, d)
  H <- matrix(0, d, d)
  for (j in seq_len(d)) {
    h <- 1e-4 * max(1, abs(p[j]))
    if (p[j] + h > upper[j]) h <- -h
    e <- numeric(d)
    e[j] <- h
    H[, j] <- (as.numeric(gr(p + e)) - g0) / h
  }
  (H + t(H)) / 2
}

# 對稱矩陣的特徵值取絕對值並設下限，回傳修正後矩陣的反矩陣（不是修正後的矩陣本身）
lumos_pd_inverse <- function(H) {
  e <- eigen(H, symmetric = TRUE)
  v <- abs(e$values)
  v <- pmax(v, 1e-6 * max(1, max(v)))
  e$vectors %*% (t(e$vectors) / v)
}

# BFGS（反 Hessian 形式）加 Armijo 回溯。起點用一次前向差分 Hessian（或 B0）。
# 有界時步長截到界內 95%；已經貼在界上時回傳 convergence = 2，由呼叫者交給 nlminb
lumos_bfgs <- function(par, fn, gr, lower = -Inf, upper = Inf, maxit = 200L, rel_tol = 1e-12, gtol = 1e-8, B0 = NULL) {
  d <- length(par)
  lower <- rep_len(lower, d)
  upper <- rep_len(upper, d)
  n_f <- 0L
  n_g <- 0L
  f_ <- function(p) {
    n_f <<- n_f + 1L
    v <- tryCatch(as.numeric(fn(p)), error = function(e) NaN)
    if (length(v) != 1L) NaN else v
  }
  g_ <- function(p) {
    n_g <<- n_g + 1L
    as.numeric(gr(p))
  }
  out <- function(p, f, it, conv, msg) {
    list(par = p, objective = f, convergence = conv, iterations = it,
      evaluations = c("function" = n_f, gradient = n_g), message = msg, optimizer = "qn", inv_hessian = B)
  }
  B <- NULL
  p <- pmin(pmax(as.numeric(par), lower), upper)
  f <- f_(p)
  if (!is.finite(f)) return(out(p, f, 0L, 1L, "non-finite objective at start"))
  g <- g_(p)
  if (any(!is.finite(g))) return(out(p, f, 0L, 1L, "non-finite gradient at start"))
  B <- if (!is.null(B0) && all(dim(B0) == d) && all(is.finite(B0))) B0 else lumos_pd_inverse(lumos_fd_hessian_forward(g_, p, g, lower, upper))
  small_df <- 0L
  restarted <- FALSE
  for (it in seq_len(maxit)) {
    if (max(abs(g) * pmax(1, abs(p))) <= gtol * max(1, abs(f))) {
      return(out(p, f, it - 1L, 0L, "gradient convergence"))
    }
    s_dir <- -as.numeric(B %*% g)
    if (sum(s_dir * g) >= 0) {
      B <- lumos_pd_inverse(lumos_fd_hessian_forward(g_, p, g, lower, upper))
      s_dir <- -as.numeric(B %*% g)
    }
    a_max <- Inf   # the largest step that stays inside the bounds
    up <- s_dir > 0 & is.finite(upper)
    dn <- s_dir < 0 & is.finite(lower)
    if (any(up)) a_max <- min(a_max, min((upper[up] - p[up]) / s_dir[up]))
    if (any(dn)) a_max <- min(a_max, min((lower[dn] - p[dn]) / s_dir[dn]))
    if (a_max < 1e-8) {
      return(out(p, f, it - 1L, 2L, "bound is active"))
    }
    a <- if (a_max > 1) 1 else 0.95 * a_max   # the full quasi-Newton step unless a bound is nearer

    ok <- FALSE
    slope <- sum(g * s_dir)
    for (ls in 1:30) {
      pn <- p + a * s_dir
      fnw <- f_(pn)
      if (is.finite(fnw) && fnw <= f + 1e-4 * a * slope) {
        ok <- TRUE
        break
      }
      a <- a / 2
    }
    if (!ok) {
      if (restarted) {
        # converged only when the gradient is near the test; otherwise report failure, so the caller can fall back to nlminb
        near <- max(abs(g) * pmax(1, abs(p))) <= 1e3 * gtol * max(1, abs(f))
        return(out(p, f, it - 1L, if (near) 0L else 1L,
          if (near) "line search cannot improve (converged to noise level)" else "line search cannot improve"))
      }
      B <- lumos_pd_inverse(lumos_fd_hessian_forward(g_, p, g, lower, upper))
      restarted <- TRUE
      next
    }
    restarted <- FALSE
    gn <- g_(pn)
    if (any(!is.finite(gn))) return(out(p, f, it, 1L, "non-finite gradient"))
    s <- pn - p
    y <- gn - g
    sy <- sum(s * y)
    if (sy > 1e-12 * sqrt(sum(s^2) * sum(y^2))) {
      Bs <- as.numeric(B %*% y)
      B <- B + ((sy + sum(y * Bs)) / sy^2) * (s %o% s) - (Bs %o% s + s %o% Bs) / sy
    }
    df <- f - fnw
    p <- pn
    f <- fnw
    g <- gn
    small_df <- if (df <= rel_tol * max(1, abs(f))) small_df + 1L else 0L
    if (small_df >= 2L) return(out(p, f, it, 0L, "relative function convergence"))
  }
  out(p, f, maxit, 1L, "iteration limit reached")
}

# 外層最佳化入口。control$optimizer："auto"（預設，2 <= d <= 200 用 lumos_bfgs，否則 nlminb；
# BFGS 沒有收斂或碰界時，從它的點交給 nlminb）、"qn"、"nlminb"。control$inv_hessian 是 BFGS 的起始反 Hessian。
# 其餘 control 欄位交給 nlminb。回傳和 nlminb 同樣的欄位，另加 optimizer
lumos_outer_optimize <- function(par, fn, gr, lower, upper, control = list()) {
  choice <- control$optimizer %||% "auto"
  control$optimizer <- NULL
  choice <- match.arg(choice, c("auto", "qn", "nlminb"))
  d <- length(par)
  use_qn <- switch(choice, qn = TRUE, nlminb = FALSE, auto = d >= 2L && d <= 200L)
  run_nlminb <- function(p0, tag = "nlminb") {
    o <- stats::nlminb(p0, fn, gr, lower = lower, upper = upper, control = control)
    o$optimizer <- tag
    o
  }
  B0 <- control$inv_hessian
  control$inv_hessian <- NULL
  if (!use_qn) return(run_nlminb(par))
  o <- lumos_bfgs(par, fn, gr, lower = lower, upper = upper,
    maxit = control$iter.max %||% 200L, B0 = B0)
  if (o$convergence == 0L) return(o)
  o2 <- run_nlminb(o$par, tag = paste0("qn+nlminb (", o$message, ")"))
  o2$evaluations <- o2$evaluations + o$evaluations
  o2
}

# 數值 Hessian（對梯度做中心差分），每個參數的步長跟著它自己的尺度走。
# numDeriv 對 |x| < 1.8e-5 的參數用絕對步長 1e-4，optimHess（sdreport 對有 random 的模式用它）
# 用絕對步長 1e-3；參數的 SE 遠小於這些步長時，梯度在一步之內就彎了，曲率被低估。
# 實測：GLMM 的 x 乘 1e5，beta1 = 1.45e-5，numDeriv 的 SE 少 6%，sdreport 的 SE 多 6 倍。
# 做法：從 1e-3 * max(|x|, 1) 開始，步長每次除以 10，直到相鄰兩次的曲率差不到 1%，用較小的那個步長。
# 曲率對步長不一定單調（同一例在 100、10、1 個 SE 的步長上先升後降），所以看的是「穩定了沒」。
# 一直不穩定（例如跑向無限遠、曲率幾乎是 0）就用起始步長，免得縮進梯度的數值雜訊裡。
# 起始步長已經不到條件 SE（1 / sqrt(曲率)）的 1/10 時不再縮小：中心差分的截斷誤差相對於曲率約是
# (步長 / 曲率變化的尺度)² / 6（NR 第 5.7 節）；概似接近常態時曲率在一個 SE 之內變化不大，所以誤差不到 0.2%。
# 步長遠大於 SE 時差分低估曲率、高估 SE，但高估後的 SE 通常仍比步長小很多（E44 的 GLMM：高估 6 倍），照樣會縮小。
# 這樣多數參數只要 2 次梯度，不是 4 次（有 Laplace 層時每次梯度都是一次內層最佳化：TPPCM 題目參數
# Laplace、34 個外層參數時一個 Hessian 要幾分鐘）
lumos_fd_hessian_central <- function(gr, x, start = 1e-3, max_shrink = 8, rel_tol = 0.01, se_frac = 0.1) {
  n <- length(x)
  diff_col <- function(k, step_k) {
    e <- replace(numeric(n), k, step_k)
    xp <- x + e
    xm <- x - e
    col <- (as.numeric(gr(xp)) - as.numeric(gr(xm))) / (xp[k] - xm[k])
    list(col = col, curv = abs(col[k]))
  }
  h <- matrix(0, n, n)
  for (k in seq_len(n)) {
    s <- start * max(abs(x[k]), 1)
    first <- diff_col(k, s)
    if (is.finite(first$curv) && first$curv > 0 && s <= se_frac / sqrt(first$curv)) {
      h[, k] <- first$col
      next
    }
    tries <- 0
    while (!is.finite(first$curv) && tries < max_shrink) {
      s <- s / 10
      first <- diff_col(k, s)
      tries <- tries + 1
    }
    prev <- first
    chosen <- first
    for (i in seq_len(max_shrink)) {
      nxt <- diff_col(k, s / 10)
      if (!is.finite(prev$curv) || !is.finite(nxt$curv)) break
      s <- s / 10
      if (abs(nxt$curv - prev$curv) <= rel_tol * max(nxt$curv, prev$curv)) {
        chosen <- nxt
        break
      }
      prev <- nxt
    }
    h[, k] <- chosen$col
  }
  h <- lumos_real_matrix(h)
  (h + t(h)) / 2
}

# 換中心再最佳化的迴圈：refresh(par) 把求積中心換到 par 並回傳中心的位移，reoptimize(par, opt) 從 par 重新最佳化。
# 中心位移與參數移動都小於 tol 就停。回傳 opt，另加 opt$recentre = list(rounds, settled)
lumos_recentre_loop <- function(opt, refresh, reoptimize, rounds, tol = 1e-5) {
  settled <- FALSE
  for (rc_it in seq_len(rounds)) {
    p_prev <- opt$par
    shift <- refresh(p_prev)
    opt <- reoptimize(p_prev, opt)
    if ((!is.finite(shift) || shift < tol) && max(abs(opt$par - p_prev)) < tol) {
      settled <- TRUE
      break
    }
  }
  opt$recentre <- list(rounds = rc_it, settled = settled)
  opt
}

# 特徵值 ev 的矩陣是否正定：最小特徵值大於最大特徵值絕對值的 tol 倍（相對容忍值）
lumos_hess_pd <- function(ev, tol = 1e-10) {
  length(ev) > 0L && all(is.finite(ev)) && min(ev) > tol * max(abs(ev))
}

# 精確 Hessian：eval_fn(p_t) 是 torch 的純量目標函數，對梯度再反傳一次。再用兩個固定方向的中央差分 H v
# （用 gr）逐分量比對，相對差超過 tol 就回傳 NULL 並發 message（前綴 label）。perturb(H) 只給測試用
lumos_exact_hessian <- function(eval_fn, gr, par, tol = 1e-4, label = "lumos_exact_hessian", perturb = NULL, device = NULL) {
  d <- length(par)
  dev <- if (is.null(device)) NULL else lumos_device(device)
  H <- tryCatch({
    p_t <- if (is.null(dev)) {
      torch_tensor(unname(as.numeric(par)), dtype = torch::torch_float64())$clone()$requires_grad_(TRUE)
    } else {
      torch_tensor(unname(as.numeric(par)), dtype = torch::torch_float64(), device = dev)$clone()$requires_grad_(TRUE)
    }
    val <- eval_fn(p_t)
    if (lumos_ad_available()) {
      g_t <- .autograd_grad(val, p_t, create_graph = TRUE)[[1L]]
      eye_d <- torch::torch_eye(d, dtype = p_t$dtype, device = p_t$device)
      H_t <- lumos_with_vmap(d, function(lv) {
        h <- .autograd_grad(g_t, p_t, .add_bdim(eye_d, 0L, lv), retain_graph = FALSE, create_graph = FALSE)[[1L]]
        .rm_bdim(h, lv, d, 0L)
      })
      as.matrix(H_t$detach()$to(device = "cpu"))
    } else {
      g_t <- torch::autograd_grad(val, p_t, create_graph = TRUE)[[1L]]
      do.call(cbind, lapply(seq_len(d), \(j) {
        as.numeric(torch::autograd_grad(g_t[j], p_t, retain_graph = j < d)[[1L]]$to(device = "cpu"))
      }))
    }
  }, error = function(e) e)
  why <- NULL
  if (inherits(H, "error")) {
    why <- conditionMessage(H)
  } else if (!all(is.finite(H))) {
    why <- "non-finite entries"
  } else {
    if (is.function(perturb)) H <- perturb(H)
    h <- 1e-4 * max(1, sqrt(sum(par^2)) / sqrt(d))
    rel <- 0
    for (v in list(sin(seq_len(d) * 2.399963) + 0.1, cos(seq_len(d) * 1.618034) - 0.1)) {
      v <- v / sqrt(sum(v^2))
      hv_fd <- (as.numeric(gr(par + h * v)) - as.numeric(gr(par - h * v))) / (2 * h)
      hv <- as.numeric(H %*% v)
      den <- pmax(as.numeric(abs(H) %*% abs(v)), 1e-8)
      rel <- max(rel, abs(hv - hv_fd) / den)
    }
    if (!is.finite(rel) || rel > tol) why <- sprintf("H v differs from a finite difference by %.2g (relative, per component)", rel)
  }
  if (!is.null(why)) {
    message(sprintf("%s: exact Hessian not usable (%s); standard errors use central differences of the gradient", label, why))
    return(NULL)
  }
  H
}

# 記憶體預算（位元組）：override 不是 NULL 時直接用它；否則取可用記憶體（含位址空間上限）的 1/4，
# 至少 2.5e8，查不到時 4e9
lumos_mem_budget <- function(override = NULL) {
  if (!is.null(override)) return(as.numeric(override))
  avail <- tryCatch({
    if (file.exists("/proc/meminfo")) {
      mi <- readLines("/proc/meminfo")
      kb <- function(lines, key) {
        v <- grep(paste0("^", key, ":"), lines, value = TRUE)
        if (length(v) == 0) NA_real_ else as.numeric(gsub("[^0-9]", "", v)) * 1024
      }
      mem <- kb(mi, "MemAvailable")
      lim <- grep("^Max address space", readLines("/proc/self/limits"), value = TRUE)
      lim_b <- suppressWarnings(as.numeric(strsplit(trimws(sub("^Max address space", "", lim)), "[[:space:]]+")[[1]][1]))
      vm <- kb(readLines("/proc/self/status"), "VmSize")
      as_left <- if (is.finite(lim_b)) lim_b - vm else Inf
      min(mem, as_left, na.rm = TRUE)
    } else if (identical(Sys.info()[["sysname"]], "Darwin")) {
      as.numeric(system2("sysctl", c("-n", "hw.memsize"), stdout = TRUE, stderr = FALSE))
    } else {
      NA_real_
    }
  }, error = function(e) NA_real_, warning = function(w) NA_real_)
  if (!is.finite(avail)) return(4e9)
  max(2.5e8, 0.25 * avail)
}

.lumos_hw_cache <- new.env(parent = emptyenv())

# Windows CUDA 執行 NVRTC（如 special_log_ndtr）時需能在 PATH 找到 torch/lib 下的 nvrtc64_*.dll
.lumos_ensure_cuda_path <- function() {
  if (!identical(.Platform$OS.type, "windows")) return(invisible(FALSE))
  if (isTRUE(.lumos_hw_cache$cuda_path_set)) return(invisible(TRUE))
  lib_dir <- file.path(system.file(package = "torch"), "lib")
  if (nzchar(lib_dir) && dir.exists(lib_dir)) {
    cur <- Sys.getenv("PATH", unset = "")
    norm_lib <- normalizePath(lib_dir, winslash = "\\", mustWork = FALSE)
    parts <- strsplit(cur, ";", fixed = TRUE)[[1L]]
    if (!any(tolower(parts) == tolower(norm_lib))) {
      Sys.setenv(PATH = paste(norm_lib, cur, sep = ";"))
    }
    .lumos_hw_cache$cuda_path_set <- TRUE
    return(invisible(TRUE))
  }
  invisible(FALSE)
}

# 檢查本機 CUDA GPU 是否可用且支援 strict float64（結果快取；Apple MPS 不支援 float64，回傳 FALSE）
lumos_cuda_f64_available <- function() {
  if (exists("cuda_f64", envir = .lumos_hw_cache, inherits = FALSE)) {
    return(get("cuda_f64", envir = .lumos_hw_cache, inherits = FALSE))
  }
  ok <- tryCatch({
    if (!torch::torch_is_installed() || !torch::cuda_is_available()) return(FALSE)
    .lumos_ensure_cuda_path()
    x <- torch_tensor(1.0, dtype = torch::torch_float64(), device = torch::torch_device("cuda"))
    y <- (x + x)$to(device = "cpu")
    isTRUE(x$device$type == "cuda" && x$dtype == torch::torch_float64() && as.numeric(y) == 2.0)
  }, error = function(e) FALSE)
  assign("cuda_f64", isTRUE(ok), envir = .lumos_hw_cache)
  isTRUE(ok)
}

# 選擇或驗證 float64 計算裝置："auto" 優先選支援 float64 的 CUDA GPU，否則回落 "cpu"
lumos_device <- function(device = "auto") {
  if (is.null(device)) return(NULL)
  if (inherits(device, "torch_device")) {
    if (identical(device$type, "cuda")) .lumos_ensure_cuda_path()
    return(device)
  }
  if (!is.character(device) || length(device) != 1L || is.na(device) || !nzchar(device)) {
    stop("lumos: `device` must be NULL, a torch_device, or a length-1 character string", call. = FALSE)
  }
  if (identical(device, "auto")) {
    if (lumos_cuda_f64_available()) return(torch::torch_device("cuda"))
    return(torch::torch_device("cpu"))
  }
  if (identical(device, "cpu")) {
    return(torch::torch_device("cpu"))
  }
  if (grepl("^cuda(:[0-9]+)?$", device)) {
    if (!lumos_cuda_f64_available()) {
      stop("lumos: CUDA float64 device requested but CUDA GPU is not available", call. = FALSE)
    }
    .lumos_ensure_cuda_path()
    return(torch::torch_device(device))
  }
  if (identical(device, "mps")) {
    stop("lumos: Apple MPS does not support strict float64; use device = \"cpu\" or \"auto\"", call. = FALSE)
  }
  torch::torch_device(device)
}

# 依工作負載給出 CPU torch 建議執行緒數：
# - "default"（IRT / GLMM / CCREM / 中小批次）：上限 4 緒，避免 OpenMP 同步反拖慢
# - "dense"（大型稠密矩陣 d >= 500）：上限 16 緒
# - "worker"（平行模擬如 SimDesign 內部的單一 worker）：依 workers 均分實體核心，多 worker 時自然降到 1 緒
lumos_auto_threads <- function(workload = c("default", "dense", "worker"), workers = 1L) {
  workload <- match.arg(workload)
  workers <- max(1L, as.integer(workers))
  n_phys <- tryCatch({
    p <- parallel::detectCores(logical = FALSE)
    if (is.na(p) || p < 1L) parallel::detectCores(logical = TRUE) else p
  }, error = function(e) 1L)
  if (is.na(n_phys) || n_phys < 1L) n_phys <- 1L
  n_phys <- as.integer(n_phys)
  switch(
    workload,
    default = min(4L, n_phys),
    dense = min(16L, n_phys),
    worker = {
      per <- max(1L, as.integer(floor(n_phys / workers)))
      if (workers > 1L) min(2L, per) else min(4L, per)
    }
  )
}

# torch 的執行緒數能不能改了再改回來。有 C++ 引擎時問引擎；沒有時（樁）先當作可以，試一次不成就記下來
lumos_threads_state <- new.env(parent = emptyenv())
lumos_threads_settable <- function() {
  if (is.null(lumos_threads_state$settable)) {
    lumos_threads_state$settable <- if (lumos_ad_available()) isTRUE(.Call(C_lumos_threads_settable)) else TRUE
  }
  lumos_threads_state$settable
}

# 在呼叫者的函數裡設 torch 的執行緒數，離開時用 on.exit 還原（不改全域設定）。
# n 可以是整數、NULL，或 "auto"/"default"/"dense"/"worker"。
# n 是 NULL 或已經是 n 時什麼都不做，所以巢狀呼叫只在最外層設、最外層還原
lumos_local_threads <- function(n, envir = parent.frame()) {
  if (is.null(n)) return(invisible(NULL))
  if (is.character(n) && length(n) == 1L) {
    wl <- if (identical(n, "auto")) "default" else n
    n <- lumos_auto_threads(wl)
  }
  n <- as.integer(n)
  # 有些 libtorch（macOS 的 native 平行後端）執行緒數只能設一次：之後每設一次只在 stderr 印一行警告，而且第一次
  # 設進去的也還原不回來。能不能設先問 C++（讀 at::get_parallel_info()，不動任何設定）；不能設就完全不碰
  if (!lumos_threads_settable()) return(invisible(NULL))
  old <- torch::torch_get_num_threads()
  if (old == n) return(invisible(NULL))
  torch::torch_set_num_threads(n)
  if (torch::torch_get_num_threads() != n) {
    lumos_threads_state$settable <- FALSE   # 沒設進去：以後不再試
    return(invisible(NULL))
  }
  do.call(on.exit, list(as.call(list(quote(torch::torch_set_num_threads), old)), add = TRUE), envir = envir)
  invisible(NULL)
}
