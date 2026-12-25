# Collapsed Variational Inference (CVI) engine for lumos:
#   - Every unit's continuous latent theta_i is eliminated by adaptive quadrature (SEAD) inside C++ lumos_um.
#   - Shared latent block psi gets a graph-following sparse-precision Gaussian q(psi) = N(mu, (L L^T)^{-1})
#     parameterized in AMD fill-reducing order (P Q P^T = L L^T).
#   - Outer loop uses Profiled Projected BFGS on the OA-CVI score equation g_prof(phi) = 0; at each candidate phi,
#     inner (mu, L) equilibrates via L-BFGS-B on mu interleaved with (optionally damped) Opper-Archambeau precision
#     fixed-point updates Q = E_q[nabla^2_psi f_um(phi, psi)] (immune to the S/2 < q fixed-RQMC nullspace singularity).
#   - Standard errors use the exact Profiled / Linear-Response Hessian H_prof = -nabla^2_phi max_{mu,Q} L(phi, mu, Q)
#     for outer parameters, plus marginal posterior SDs of psi directly from (L L^T)^{-1}.

# CVI 的預設值只寫在這裡。lumos_setup() 只存使用者給的，lumos_fit() 和 lumos_cvi() 都從這裡補。
#   S           每次估計期望值用的抽樣點數（對偶 Sobol）
#   max_rounds  外層 projected BFGS 最多幾輪
#   inner_maxit 內層對平均數的 L-BFGS-B 每次最多幾步（暖啟動時第一次上限 15，線搜尋裡上限 12）
#   damp        精度固定點更新的阻尼，1 是不阻尼，小於 1 時新舊精度照比例混合
#   tol_p       外層參數的步長與投影梯度的收斂門檻
#   tol_L       內層精度更新的收斂門檻（Cholesky 對角取 log 後的最大變化）
cvi_defaults <- function() {
  list(S = 16L, max_rounds = 20L, inner_maxit = 25L, damp = 1.0,
       tol_p = 5e-4, tol_L = 1e-4, warm_start = "auto",
       se_eps = 1e-4, se_side = "forward")
}

# 使用者給的 CVI 設定：名稱要認得，數值要合理。回傳只含使用者給的那幾項
cvi_check_config <- function(cvi) {
  cvi <- cvi %||% list()
  if (!is.list(cvi) || (length(cvi) > 0L && is.null(names(cvi)))) stop("lumos: `cvi` must be a named list", call. = FALSE)
  known <- names(cvi_defaults())
  bad <- setdiff(names(cvi), known)
  if (length(bad) > 0L) {
    stop(sprintf("lumos: unknown CVI setting %s; known settings are %s",
      paste(sprintf("`%s`", bad), collapse = ", "), paste(known, collapse = ", ")), call. = FALSE)
  }
  num <- function(nm, lo, hi = Inf, open_lo = FALSE) {
    v <- cvi[[nm]]
    if (is.null(v)) return(invisible())
    ok <- is.numeric(v) && length(v) == 1L && is.finite(v) && (if (open_lo) v > lo else v >= lo) && v <= hi
    if (!ok) stop(sprintf("lumos: CVI setting `%s` must be a single number %s %s%s", nm, if (open_lo) ">" else ">=",
      format(lo), if (is.finite(hi)) sprintf(" and <= %s", format(hi)) else ""), call. = FALSE)
  }
  num("S", 2); num("max_rounds", 0); num("inner_maxit", 1)
  num("damp", 0, 1, open_lo = TRUE); num("tol_p", 0, open_lo = TRUE); num("tol_L", 0, open_lo = TRUE)
  num("se_eps", 0, open_lo = TRUE)
  cvi
}

# Prepare cloned C++ worker handles and integer indexing buffers shared by um_cvi_solve() and lumos_callback_psi_check().
cvi_prepare_workers <- function(eng, cp, S, seed) {
  q <- as.integer(cp$q)
  S <- as.integer(S)
  Z <- cvi_antithetic_Z(q, S, seed = seed)
  workers <- lapply(seq_len(S), \(.) lumos_unit_marginal_clone(eng$um_fn, threads = 1L))
  handles <- lapply(workers, \(fn) attr(fn, "um_live", exact = TRUE)())
  list(
    Z = Z,
    workers = workers,
    handles = handles,
    perm0 = as.integer(cp$perm - 1L),
    inv_perm0 = as.integer(cp$inv_perm - 1L),
    row_idx0 = as.integer(cp$li - 1L),
    col_ptr = as.integer(cp$col_ptr),
    diag_pos = as.integer(cp$diag_pos),
    rflag = as.integer(attr(eng$um_fn, "um_rows_flag", exact = TRUE) %||% 16L)
  )
}

# Marginal posterior SDs of psi in original (unpermuted) order from sparse Cholesky factor L (P Q P^T = L L^T).
cvi_psi_marginal_sd <- function(L_val, cp) {
  q <- as.integer(cp$q)
  if (cp$nnz == q) {
    sd_perm <- 1 / pmax(as.numeric(L_val), 1e-12)
    return(sd_perm[cp$inv_perm])
  }
  if (requireNamespace("Matrix", quietly = TRUE)) {
    Lm <- Matrix::sparseMatrix(i = cp$li, j = cp$lj, x = as.numeric(L_val), dims = c(q, q), triangular = TRUE)
    if (q <= 1000L) {
      Linv <- tryCatch(as.matrix(Matrix::solve(Lm)), error = \(e) NULL)
      if (!is.null(Linv)) {
        sd_perm <- sqrt(pmax(colSums(Linv^2), 0))
        return(sd_perm[cp$inv_perm])
      }
    }
    # Large q > 1000 fallback: fast lower-bound diagonal precision approximation
    sd_perm <- 1 / pmax(as.numeric(L_val[cp$diag_pos]), 1e-12)
    return(sd_perm[cp$inv_perm])
  }
  sd_perm <- 1 / pmax(as.numeric(L_val[cp$diag_pos]), 1e-12)
  sd_perm[cp$inv_perm]
}

# Thin wrapper around the C++ CSC sparse triangular solve L^T delta = Z (core_cvi_batch() calls the same core).
cvi_tri_fwd <- function(col_ptr, row_idx0, L_val, Z) {
  .Call(C_lumos_cvi_tri_fwd, as.integer(col_ptr), as.integer(row_idx0), as.numeric(L_val), as.matrix(Z))
}

# Deterministic antithetic tiled randomly-shifted Sobol normal matrix Z [q, S] (S even).
# Preserves caller's .Random.seed.
cvi_antithetic_Z <- function(q, S, seed = 1L) {
  q <- as.integer(q)
  S <- as.integer(S)
  if (S < 2L || S %% 2L != 0L) stop("lumos: CVI `S` must be an even integer >= 2", call. = FALSE)
  S2 <- S %/% 2L
  has_seed <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  old_seed <- if (has_seed) get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  on.exit({
    if (has_seed) assign(".Random.seed", old_seed, envir = .GlobalEnv)
    else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) rm(".Random.seed", envir = .GlobalEnv)
  }, add = TRUE)
  set.seed(as.integer(seed))
  u <- matrix(0, S2, q)
  col_at <- 0L
  while (col_at < q) {
    d_blk <- min(64L, q - col_at)
    sb <- lumos_sobol(S2, d_blk)
    if (S2 > 1L) sb <- sb[sample.int(S2), , drop = FALSE]
    shift <- stats::runif(d_blk)
    u[, col_at + seq_len(d_blk)] <- pmin(pmax(sweep(sb, 2L, shift, "+") %% 1, 1e-8), 1 - 1e-8)
    col_at <- col_at + d_blk
  }
  zh <- t(stats::qnorm(u))
  # Standardize every coordinate to exact unit variance (mean is already exact 0 by antithetic pairing)
  # so finite-S RQMC tail truncation never causes systematic variance-component shrinkage in OA-CVI.
  s_row <- sqrt(pmax(rowMeans(zh^2), 1e-12))
  zh <- zh / s_row
  cbind(zh, -zh)
}

# Build or validate sparse symbolic Cholesky pattern (CSC lower-triangular in AMD permuted order).
cvi_resolve_chol_pattern <- function(chol_pattern, nz_pattern, q, max_dense_q = 250L) {
  q <- as.integer(q)
  if (!is.null(chol_pattern) && is.list(chol_pattern) && identical(as.integer(chol_pattern$q), q)) {
    return(chol_pattern)
  }
  make_dense <- function(q) {
    li <- unlist(lapply(seq_len(q), \(j) j:q), use.names = FALSE)
    lj <- rep(seq_len(q), times = seq.int(q, 1L, by = -1L))
    col_ptr <- c(0L, cumsum(seq.int(q, 1L, by = -1L)))
    diag_pos <- col_ptr[seq_len(q)] + 1L
    list(
      q = q, perm = seq_len(q), inv_perm = seq_len(q),
      li = as.integer(li), lj = as.integer(lj),
      col_ptr = as.integer(col_ptr), diag_pos = as.integer(diag_pos),
      nnz = as.integer(length(li)), n_edges = as.integer(q * (q - 1L) / 2L),
      fill_in = 0L, dense = TRUE
    )
  }
  make_diag <- function(q) {
    list(
      q = q, perm = seq_len(q), inv_perm = seq_len(q),
      li = seq_len(q), lj = seq_len(q),
      col_ptr = seq.int(0L, q), diag_pos = seq_len(q),
      nnz = q, n_edges = 0L, fill_in = 0L, dense = FALSE
    )
  }
  if (q == 1L) return(make_dense(1L))
  if (!is.null(nz_pattern) && is.list(nz_pattern) && identical(as.integer(nz_pattern$q %||% -1L), q) &&
      !is.null(nz_pattern$i) && !is.null(nz_pattern$j)) {
    ii <- as.integer(nz_pattern$i)
    jj <- as.integer(nz_pattern$j)
    ok <- !is.na(ii) & !is.na(jj) & ii >= 1L & ii <= q & jj >= 1L & jj <= q & ii != jj
    ii <- ii[ok]
    jj <- jj[ok]
    if (length(ii) == 0L) return(make_diag(q))
    lo <- pmin(ii, jj)
    hi <- pmax(ii, jj)
    pk <- (as.numeric(lo) - 1) * q + hi
    keep <- !duplicated(pk)
    lo <- lo[keep]
    hi <- hi[keep]
    n_edges <- length(lo)
    if (requireNamespace("Matrix", quietly = TRUE)) {
      deg <- tabulate(c(lo, hi), nbins = q)
      A <- Matrix::sparseMatrix(
        i = c(seq_len(q), lo), j = c(seq_len(q), hi),
        x = c(as.numeric(deg) + 2, rep(-1, n_edges)),
        dims = c(q, q), symmetric = TRUE
      )
      ch <- Matrix::Cholesky(A, perm = TRUE, LDL = FALSE)
      perm <- as.integer(ch@perm) + 1L
      inv_perm <- integer(q)
      inv_perm[perm] <- seq_len(q)
      Lt <- methods::as(Matrix::expand1(ch, "L"), "TsparseMatrix")
      li <- as.integer(Lt@i) + 1L
      lj <- as.integer(Lt@j) + 1L
      ord <- order(lj, li)
      li <- li[ord]
      lj <- lj[ord]
      col_ptr <- c(0L, cumsum(tabulate(lj, nbins = q)))
      diag_pos <- which(li == lj)
      nnz <- length(li)
      return(list(
        q = q, perm = perm, inv_perm = inv_perm,
        li = li, lj = lj, col_ptr = as.integer(col_ptr), diag_pos = as.integer(diag_pos),
        nnz = as.integer(nnz), n_edges = as.integer(n_edges),
        fill_in = max(0L, as.integer(nnz - q - n_edges)),
        dense = (nnz >= as.integer(q * (q + 1L) / 2L))
      ))
    }
  }
  if (q <= max_dense_q) {
    make_dense(q)
  } else {
    warning(sprintf("lumos: CVI has q = %d shared latent variables without a sparse graph pattern (or Matrix package); falling back to diagonal q(psi)", q),
      call. = FALSE)
    out <- make_diag(q)
    out$fallback <- "diagonal_no_pattern"
    out
  }
}

# Build 1-based sparse extraction pairs (diagonal + moral-graph upper triangle) for C++ sparse H averaging.
cvi_sparse_pairs <- function(nz_pattern, cp) {
  q <- cp$q
  if (isTRUE(cp$dense) || !requireNamespace("Matrix", quietly = TRUE)) return(NULL)
  if (!is.null(nz_pattern) && is.list(nz_pattern) && identical(as.integer(nz_pattern$q %||% -1L), q) &&
      !is.null(nz_pattern$i) && !is.null(nz_pattern$j)) {
    ii <- as.integer(nz_pattern$i)
    jj <- as.integer(nz_pattern$j)
    ok <- !is.na(ii) & !is.na(jj) & ii >= 1L & ii <= q & jj >= 1L & jj <= q & ii != jj
    lo <- pmin(ii[ok], jj[ok])
    hi <- pmax(ii[ok], jj[ok])
    if (length(lo) > 1L) {
      pk <- (as.numeric(lo) - 1) * q + hi
      keep <- !duplicated(pk)
      lo <- lo[keep]
      hi <- hi[keep]
    }
    return(list(i = c(seq_len(q), lo), j = c(seq_len(q), hi)))
  }
  # No nz_pattern given (e.g. diagonal fallback): extract diagonal only
  if (cp$nnz == q) return(list(i = seq_len(q), j = seq_len(q)))
  NULL
}

# Factor precision H (either sparse vector matching nz_pairs, or dense q x q matrix) into L_val at (cp$li, cp$lj).
cvi_factor_precision <- function(H_in, cp, nz_pairs = NULL) {
  q <- cp$q
  if (!is.null(nz_pairs) && is.null(dim(H_in))) {
    # Fast path for pure diagonal precision
    if (length(nz_pairs$i) == q && cp$nnz == q) {
      return(sqrt(pmax(as.numeric(H_in)[cp$perm], 1e-6)))
    }
    A <- Matrix::sparseMatrix(
      i = nz_pairs$i, j = nz_pairs$j, x = as.numeric(H_in),
      dims = c(q, q), symmetric = TRUE
    )
    Ap <- A[cp$perm, cp$perm, drop = FALSE]
    ch <- NULL
    for (jit in c(0, 1e-6, 1e-4, 1e-2, 1e-1, 1.0)) {
      Ap_try <- if (jit == 0) Ap else Ap + Matrix::Diagonal(q, jit)
      ch <- tryCatch(Matrix::Cholesky(Ap_try, perm = FALSE, LDL = FALSE), error = \(e) NULL)
      if (!is.null(ch)) break
    }
    if (is.null(ch)) {
      warning("lumos: CVI precision matrix was not positive definite even after diagonal jitter; falling back to diagonal precision", call. = FALSE)
      d <- pmax(as.numeric(H_in[seq_len(q)])[cp$perm], 1e-4)
      L_val <- numeric(cp$nnz)
      L_val[cp$diag_pos] <- sqrt(d)
      attr(L_val, "fallback") <- "diagonal_non_pd"
      return(L_val)
    }
    Lm <- Matrix::expand1(ch, "L")
    L_val <- as.numeric(Lm[cbind(cp$li, cp$lj)])
    L_val[cp$diag_pos] <- pmax(L_val[cp$diag_pos], 1e-6)
    if (jit > 0) attr(L_val, "jitter") <- jit
    return(L_val)
  }
  # Dense matrix path
  H_sym <- 0.5 * (H_in + t(H_in))
  Hp <- H_sym[cp$perm, cp$perm, drop = FALSE]
  L_d <- NULL
  for (jit in c(0, 1e-6, 1e-4, 1e-2, 1e-1, 1.0)) {
    Hp_try <- if (jit == 0) Hp else Hp + diag(jit, q)
    L_d <- tryCatch(t(chol(Hp_try)), error = \(e) NULL)
    if (!is.null(L_d)) break
  }
  if (is.null(L_d)) {
    warning("lumos: CVI precision matrix was not positive definite even after diagonal jitter; falling back to diagonal precision", call. = FALSE)
    L_d <- diag(sqrt(pmax(diag(Hp), 1e-4)), q)
    L_val <- as.numeric(L_d[cbind(cp$li, cp$lj)])
    attr(L_val, "fallback") <- "diagonal_non_pd"
    return(L_val)
  }
  L_val <- as.numeric(L_d[cbind(cp$li, cp$lj)])
  L_val[cp$diag_pos] <- pmax(L_val[cp$diag_pos], 1e-6)
  if (jit > 0) attr(L_val, "jitter") <- jit
  L_val
}

# 解 (L L') x = g，L 是重排後順序的稀疏下三角
cvi_precision_solve <- function(cp, L_val) {
  L <- Matrix::sparseMatrix(i = cp$li, j = cp$lj, x = as.numeric(L_val), dims = c(cp$q, cp$q), triangular = TRUE)
  Lt <- Matrix::t(L)
  function(g) as.numeric(Matrix::solve(Lt, Matrix::solve(L, g)))
}

# 固定精度時解 q 的平均數。ev(mu) 回傳 f、g（對 mu）。停在 Newton 減量 g' (L L')^-1 g 小於 tol（後驗 SD 單位的平方）。
# 目標沒有下降、或 maxit 步內沒到，就回傳 NULL
cvi_newton_mu <- function(ev, mu, solve_Q, tol, maxit = 8L) {
  r <- ev(mu)
  if (!all(is.finite(r$g)) || r$f >= 1e30) return(NULL)
  for (it in seq_len(maxit)) {
    d <- solve_Q(r$g)
    dec <- sum(d * r$g)
    if (!is.finite(dec) || dec < 0) return(NULL)
    if (dec < tol) return(list(mu = mu, res = r))
    a <- 1
    repeat {
      cand <- mu - a * d
      rc <- ev(cand)
      if (all(is.finite(rc$g)) && rc$f <= r$f + 1e-9 * (1 + abs(r$f))) break
      a <- a * 0.5
      if (a < 0.1) return(NULL)
    }
    mu <- cand
    r <- rc
  }
  NULL
}

# S 組抽樣點疊成一次求值。原本每組各算一次，張量小，時間大多花在 libtorch 每個運算的固定開銷；
# 疊起來時資料重複 S 份、ψ 接成一條長度 q S 的向量，同樣的運算只叫一次。數值和逐組算相同。
#   mk(S, points)：疊好的引擎（lumos_um_engine()；points 不給時和擬合相同），par 裡的 ψ 每個變項是 [長度 x S]，由模組的 prior_stacked 與資料欄 draw__ 支援
#   len：各 ψ 變項的長度
# 回傳 fg(p, X)、hess(p, X, i, j)、info()，X 是 [q, S] 的抽樣點（原本的順序）
cvi_stack <- function(mk, S, len, threads) {
  eng <- mk(S)
  st <- new.env(parent = emptyenv())
  q <- sum(len)
  off <- c(0L, cumsum(len))
  # 第 k 個元素、第 s 組在長向量裡的位置
  pos <- do.call(rbind, lapply(seq_along(len), \(v) outer(seq_len(len[v]), (seq_len(S) - 1L) * len[v], `+`) + off[v] * S))
  long <- function(X) {
    x <- numeric(q * S)
    x[pos] <- X
    lumos_tensor(x)
  }
  at <- function(e, p, X, i, j, fixed, verify) {
    pat <- list(i = as.integer(pos[i, ]), j = as.integer(pos[j, ]))
    r <- lumos_unit_marginal_sparse_hess(e$um_fn, lumos_tensor(p), long(X), pat, fixed = fixed, verify = verify, threads = threads)
    if (!isTRUE(as.logical(r$used_cpr))) return(NULL)
    n <- q * S
    if (is.null(st$at)) st$at <- match((pmin(pat$i, pat$j) - 1) * n + pmax(pat$i, pat$j), (r$i - 1) * n + r$j)
    h <- r$x[st$at]
    dim(h) <- c(length(i), S)
    rowMeans(h)
  }
  check <- function(p, X, i, j) {
    first <- is.null(st$cheap)
    st$cheap <- FALSE
    h <- at(eng, p, X, i, j, FALSE, TRUE)
    if (is.null(h)) return(NULL)
    if (first) st$eng <- tryCatch(mk(S, 7L), error = \(e) NULL)
    hc <- if (!is.null(st$eng)) tryCatch(at(st$eng, p, X, i, j, TRUE, FALSE), error = \(e) NULL)
    gap <- if (is.null(hc)) Inf else cvi_hess_gap(hc, h, i, j)
    st$gap <- c(st$gap, gap)
    st$cheap <- gap <= cvi_gap_limit(q)
    if (!st$cheap) st$eng <- NULL
    if (st$cheap) hc else h
  }
  list(
    fg = function(p, X) {
      r <- eng$um_fn("fg_both", lumos_tensor(p), long(X))
      g <- as.numeric(r[[3L]])[pos]
      dim(g) <- dim(pos)
      list(f = as.numeric(r[[1L]]) / S, gp = as.numeric(r[[2L]]) / S, g = rowMeans(g))
    },
    # 平均 Hessian 在 (i, j)。q 的精度用不到和目標一樣細的節點：便宜的算法用 7 點、節點固定，和精確的（同樣點數、
    # 節點跟著眾數動）合得來才用。check() 在一個點上比，不合就從此用精確的；第一次叫 hess() 時一定先比
    hess = function(p, X, i, j) {
      if (is.null(st$cheap)) return(check(p, X, i, j))
      if (st$cheap) at(st$eng, p, X, i, j, TRUE, FALSE) else at(eng, p, X, i, j, FALSE, FALSE)
    },
    check = function(p, X, i, j) check(p, X, i, j),
    exact = function() st$cheap <- FALSE,
    info = function() list(cheap = isTRUE(st$cheap), gap = st$gap)
  )
}

# 兩個 Hessian 差多少：每個元素除以自己兩個對角元素的幾何平均，所以和各變項的尺度無關（除以全部裡最大的元素時，
# 一個很精確的變項會蓋掉其他變項的誤差）。i、j 含全部的對角元素
cvi_hess_gap <- function(h, ref, i, j) {
  d <- numeric(max(i, j))
  on <- i == j
  d[i[on]] <- abs(ref[on])
  g <- max(abs(h - ref) / sqrt(d[i] * d[j]))
  if (is.finite(g)) g else Inf
}
# 容許的差。q 個變項的精度都差 g 時，變異參數的估計值約差 sqrt(q / 2) g 個 SE（量到：q = 20 時差 3.8e-2 移動 0.11 SE，
# 5.7e-3 移動 0.023 SE；SE 的相對誤差不超過這個大小），所以這裡是 0.002 個 SE
cvi_gap_limit <- function(q) 2e-3 / sqrt(q / 2)

# records$cvi$stacked_why 的一句話。jaba.torch 與 lumos 自己的訊息照用；libtorch 的訊息是張量的形狀和幾十行的呼叫紀錄，
# 使用者用不上
cvi_stack_why <- function(msg) {
  first <- sub("\n.*", "", msg)
  if (grepl("^(jaba|lumos)", first)) first else "the model reads the shared layer in a way that only works for one draw at a time"
}

# Core Opper-Archambeau CVI solver on a C++ lumos_um_engine with psi layer.
um_cvi_solve <- function(eng, par, th, psi, chol_pattern = NULL, nz_pattern = NULL,
                         S = 16L, max_rounds = 20L, inner_maxit = 25L, damp = 1.0,
                         tol_p = 5e-4, tol_L = 1e-4, warm_start = c("auto", "laplace", "coarse", "cold"),
                         se = TRUE, se_eps = 1e-4, se_side = c("forward", "central"),
                         lower = -Inf, upper = Inf, free = NULL, threads = 1L, seed = 1L,
                         on_eval = NULL, stack = NULL, check_end = TRUE) {
  warm_start <- match.arg(warm_start)
  se_side <- match.arg(se_side)
  damp <- max(0.05, min(1.0, as.numeric(damp)))
  inner_maxit <- max(1L, as.integer(inner_maxit))
  max_rounds <- max(0L, as.integer(max_rounds))
  tol_L <- max(1e-7, as.numeric(tol_L))
  # 最後一次與標準誤用的平衡要比擬合時緊（預設 1e-4 時是 5e-5）
  tol_L_fin <- min(5e-5, tol_L)
  if (is.null(eng$um_fn)) stop("lumos: CVI currently requires the C++ unit-marginal backend (d >= 1)", call. = FALSE)
  p0_full <- as.numeric(lumos_pack(par[th]))
  psi0_full <- as.numeric(lumos_pack(par[psi]))
  P <- length(p0_full)
  q <- length(psi0_full)
  if (q < 1L) stop("lumos: CVI requires at least one psi variable", call. = FALSE)
  if (is.null(free)) free <- rep(TRUE, P)
  i_free <- which(free)
  P_free <- length(i_free)
  lo <- if (is.null(lower) || length(lower) == 0L) rep(-Inf, P) else rep_len(as.numeric(lower), P)
  hi <- if (is.null(upper) || length(upper) == 0L) rep(Inf, P) else rep_len(as.numeric(upper), P)
  lo_free <- lo[i_free]
  hi_free <- hi[i_free]

  cp <- cvi_resolve_chol_pattern(chol_pattern, nz_pattern, q)
  nz_pairs <- cvi_sparse_pairs(nz_pattern, cp)
  si0 <- if (!is.null(nz_pairs)) as.integer(nz_pairs$i - 1L)
  sj0 <- if (!is.null(nz_pairs)) as.integer(nz_pairs$j - 1L)
  S <- as.integer(S)
  threads <- as.integer(max(1L, threads %||% 1L))
  const_ent <- 0.5 * q * log(2 * pi * exp(1))

  use_newton <- requireNamespace("Matrix", quietly = TRUE)
  # 逐組求值要 S 個引擎副本，用到才建
  wk_env <- new.env(parent = emptyenv())
  workers_of <- function() {
    if (is.null(wk_env$wk)) wk_env$wk <- cvi_prepare_workers(eng, cp, S, seed = seed)
    wk_env$wk
  }
  row_idx0 <- as.integer(cp$li - 1L)
  col_ptr <- as.integer(cp$col_ptr)
  diag_pos <- as.integer(cp$diag_pos)
  Z <- cvi_antithetic_Z(q, S, seed = seed)

  # 逐組求值的 Hessian：旗標 16 是引擎第一次求值時比過就把節點固定住，0 是精確的
  sep_rows <- as.integer(attr(eng$um_fn, "um_rows_flag", exact = TRUE) %||% 16L)
  sep_gap <- numeric()
  batch_each <- function(p_vec, mu_p, L_v, want_H = 0L, rows = sep_rows) {
    wk <- workers_of()
    .Call(C_lumos_cvi_batch, wk$handles, as.numeric(p_vec), as.numeric(mu_p),
      col_ptr, row_idx0, as.numeric(L_v), wk$perm0, wk$inv_perm0, Z,
      as.integer(want_H), rows, si0, sj0, threads)
  }
  # 疊起來求值：模組支援、而且第一次和逐組求值相同才用（records$cvi$stacked 記下用了沒有與原因）
  stk <- NULL
  stk_why <- if (is.null(stack)) "the model has no stacked form"
  stk_hess <- FALSE
  if (!is.null(stack)) {
    stk <- tryCatch(cvi_stack(stack, S, vapply(par[psi], \(t) as.integer(t$numel()), 1L), threads), error = \(e) {
      stk_why <<- cvi_stack_why(conditionMessage(e))
      NULL
    })
    # 沒有稀疏型樣時全部元素對都要：q 小才划算
    h_i <- if (!is.null(nz_pairs)) nz_pairs$i else if (q <= 24L) row(diag(q))[lower.tri(diag(q), TRUE)]
    h_j <- if (!is.null(nz_pairs)) nz_pairs$j else if (q <= 24L) col(diag(q))[lower.tri(diag(q), TRUE)]
    stk_hess <- !is.null(h_i)
  }
  draws_at <- function(mu_p, L_v) (as.numeric(mu_p) + cvi_tri_fwd(col_ptr, row_idx0, L_v, Z))[cp$inv_perm, , drop = FALSE]
  stk_checked <- FALSE
  call_batch <- function(p_vec, mu_p, L_v, want_H = 0L) {
    if (is.null(stk)) return(batch_each(p_vec, mu_p, L_v, want_H))
    X <- draws_at(mu_p, L_v)
    if (want_H == 0L) {
      msg <- "the stacked evaluation is not finite at the starting values"
      r <- tryCatch(stk$fg(p_vec, X), error = \(e) {
        msg <<- cvi_stack_why(conditionMessage(e))
        NULL
      })
      if (is.null(r) || !is.finite(r$f)) {
        if (stk_checked) return(list())
        # 第一次就不行：逐組求值算得出來時，是疊的寫法不適用；兩種都算不出來時是這一點的問題，下次再試
        ref <- batch_each(p_vec, mu_p, L_v)
        if (length(ref) >= 3L && is.finite(ref[[1L]])) {
          stk <<- NULL
          stk_why <<- msg
        }
        return(ref)
      }
      out <- list(r$f, r$gp, r$g[cp$perm])
      if (!stk_checked) {
        ref <- batch_each(p_vec, mu_p, L_v)
        gap <- if (length(ref) < 3L) Inf else max(mapply(\(a, b) max(abs(a - b)) / (1 + max(abs(b))), out, ref[1:3]))
        if (gap > 1e-7) {
          stk <<- NULL
          stk_why <<- sprintf("the stacked evaluation differs from the separate one (%.1e)", gap)
          return(ref)
        }
        stk_checked <<- TRUE
        wk_env$wk <- NULL
      }
      return(out)
    }
    if (stk_hess) {
      h <- tryCatch(stk$hess(p_vec, X, h_i, h_j), error = \(e) NULL)
      if (!is.null(h) && all(is.finite(h))) {
        if (!is.null(nz_pairs)) return(list(NA_real_, h))
        H <- matrix(0, q, q)
        H[cbind(h_i, h_j)] <- h
        H[cbind(h_j, h_i)] <- h
        return(list(NA_real_, H))
      }
      stk_hess <<- FALSE
    }
    batch_each(p_vec, mu_p, L_v, want_H)
  }
  # 便宜的 Hessian 在這一點還合不合。不合時從此用精確的，回傳 FALSE（呼叫的人要重新平衡 q）。q 的精度就是這個 Hessian，
  # 目標、對外層參數的梯度、標準誤都跟著它，所以不能只憑起點那一次比對就說收斂。NA：精確的在這一點算不出來，沒辦法比
  hess_holds <- function(p_vec, mu_p, L_v) {
    if (!is.null(stk) && stk_hess) {
      if (!stk$info()$cheap) return(TRUE)
      tryCatch(stk$check(p_vec, draws_at(mu_p, L_v), h_i, h_j), error = \(e) stk$exact())
      return(stk$info()$cheap)
    }
    if (sep_rows != 16L) return(TRUE)
    h <- lapply(c(16L, 0L), \(r) batch_each(p_vec, mu_p, L_v, 1L, rows = r))
    if (length(h[[2L]]) < 2L) return(NA)
    ij <- if (!is.null(nz_pairs)) nz_pairs else list(i = as.vector(row(h[[2L]][[2L]])), j = as.vector(col(h[[2L]][[2L]])))
    gap <- if (length(h[[1L]]) < 2L) Inf else cvi_hess_gap(as.vector(h[[1L]][[2L]]), as.vector(h[[2L]][[2L]]), ij$i, ij$j)
    sep_gap <<- c(sep_gap, gap)
    if (gap <= cvi_gap_limit(q)) return(TRUE)
    sep_rows <<- 0L
    FALSE
  }

  # Stage 1: Warm start
  # 自動：量到 q 約 360 時兩種起點一樣快，再大 Laplace 的稠密 Hessian 較慢（q = 960 時 84 對 21 秒）
  if (identical(warm_start, "auto")) warm_start <- if (!is.null(stk) && q > 360L && S > 16L) "coarse" else if (q <= 1000L) "laplace" else "cold"
  use_lap <- identical(warm_start, "laplace")
  p_cur <- p0_full
  mu_cur <- psi0_full[cp$perm]
  H_cur <- NULL
  B_inv_init <- NULL
  lap_time <- 0
  if (use_lap) {
    t_l0 <- proc.time()[3]
    f_lap <- tryCatch(
      um_optim_cpp(eng, par, maxit = 200L, lower = lo, upper = hi, free = free, optimizer = "lbfgsb"),
      error = \(e) NULL
    )
    if (!is.null(f_lap) && is.finite(f_lap$value)) {
      p_cur <- as.numeric(lumos_pack(f_lap$par[th]))
      mu_cur <- as.numeric(lumos_pack(f_lap$par[psi]))[cp$perm]
      r_h <- tryCatch(eng$eval(f_lap$par, grad = FALSE), error = \(e) NULL)
      if (!is.null(r_h) && !is.null(r_h$H)) {
        H_d <- as.matrix(r_h$H$cpu())
        H_d <- 0.5 * (H_d + t(H_d))
        H_cur <- if (!is.null(nz_pairs)) as.numeric(H_d[cbind(nz_pairs$i, nz_pairs$j)]) else H_d
      }
      # For compact outer dimension (P_free <= 12), seed BFGS inverse Hessian directly from Laplace outer vcov
      if (P_free > 0L && P_free <= 12L) {
        s_lap <- tryCatch(um_psi_se(eng, f_lap$par, th, psi, side = "forward", free = free, threads = threads), error = \(e) NULL)
        if (!is.null(s_lap) && !is.null(s_lap$vcov) && nrow(s_lap$vcov) >= P_free) {
          V_l <- s_lap$vcov[seq_len(P_free), seq_len(P_free), drop = FALSE]
          V_l <- 0.5 * (V_l + t(V_l))
          ev_l <- tryCatch(eigen(V_l, symmetric = TRUE, only.values = TRUE)$values, error = \(e) NA_real_)
          if (!anyNA(ev_l) && min(ev_l) > 1e-10 * max(abs(ev_l))) B_inv_init <- V_l
        }
      }
    }
    lap_time <- proc.time()[3] - t_l0
  }
  # 少量抽樣點的 CVI 當起點：ψ 很多時 Laplace 的稠密 Hessian 比 CVI 本身還貴
  L_start <- NULL
  if (identical(warm_start, "coarse") && S > 16L && !is.null(stk)) {
    t_l0 <- proc.time()[3]
    r0 <- tryCatch(suppressWarnings(um_cvi_solve(eng, par, th, psi, chol_pattern = cp, nz_pattern = nz_pattern, S = 16L, max_rounds = max_rounds,
      inner_maxit = inner_maxit, damp = damp, tol_p = max(tol_p, 5e-3), tol_L = max(tol_L, 1e-3), warm_start = "cold", se = FALSE,
      lower = lo, upper = hi, free = free, threads = threads, seed = seed, stack = stack, check_end = FALSE)), error = \(e) NULL)
    if (!is.null(r0) && is.finite(r0$value)) {
      p_cur <- as.numeric(lumos_pack(r0$par[th]))
      mu_cur <- r0$cvi$mu_perm
      H_cur <- r0$cvi$H_psi
      L_start <- r0$cvi$L_val
      B_inv_init <- r0$B_inv
      use_lap <- TRUE  # 起點已經在附近，後面的迭代數比照 Laplace 起點
    }
    lap_time <- proc.time()[3] - t_l0
  }
  if (is.null(H_cur)) {
    # Fast cold-start initial precision: single C++ fgh at (p_cur, mu_cur)
    r_h0 <- eng$um_fn("fgh", lumos_tensor(p_cur), lumos_tensor(mu_cur[cp$inv_perm]))
    H_d <- as.matrix(r_h0[[3L]]$cpu())
    H_d <- 0.5 * (H_d + t(H_d))
    H_cur <- if (!is.null(nz_pairs)) as.numeric(H_d[cbind(nz_pairs$i, nz_pairs$j)]) else H_d
  }
  L_cur <- L_start %||% cvi_factor_precision(H_cur, cp, nz_pairs)

  # Stage 2: Profiled Outer Quasi-Newton (Projected BFGS) on the OA-CVI score equation g_prof(phi) = 0.
  # At fixed phi, inner (mu, L) equilibrates rapidly (contraction ~0.15, 2-3 OA steps), avoiding the
  # slow joint EM contraction (rho ~0.98 on sparse crossed variance components).
  # Hand-written because the profiled value is not consistent with its gradient (it can still fall where the gradient is
  # zero), so line searches on the value stall. From the Laplace start on 12 data sets (salamander-like 20 x 20 and 40 x 40,
  # ring 200 x 200, 2PL with crossed raters) this loop converged on all in 2-6 evaluations; optim(L-BFGS-B) got max|g|
  # below 2.5e-3 on at most 4 (7-78 evaluations) and nlminb() on at most 3 (4-57), with or without scaling. L-BFGS-B is not reentrant either: with the
  # inner optim() on mu nested in it, R crashes.
  n_fg <- 0L
  n_fgh <- 0L
  elbo_hist <- numeric(0)
  converged <- FALSE

  expand_p <- function(pf) {
    pv <- p_cur
    if (P_free > 0L) pv[i_free] <- pf
    pv
  }

  proj_grad <- function(pf, gf) {
    if (P_free == 0L) return(numeric(0))
    gp <- gf
    at_lo <- is.finite(lo_free) & (pf <= lo_free + 1e-12) & (gp > 0)
    at_hi <- is.finite(hi_free) & (pf >= hi_free - 1e-12) & (gp < 0)
    gp[at_lo | at_hi] <- 0
    gp
  }

  # Equilibrate (mu, L) at fixed outer parameter pv via inner L-BFGS-B on mu + up to n_lr OA precision updates
  equilibrate_q <- function(pv, mu_start, L_start, H_start = NULL, n_lr = 3L,
                            maxit_mu = 12L, factr_mu = 1e6, tol_L_in = 1e-4, count = TRUE) {
    solve_mu <- function(ms, Lu, mit = maxit_mu) {
      c_mu <- new.env(parent = emptyenv())
      ev_mu <- function(mp) {
        if (!is.null(c_mu$x) && identical(mp, c_mu$x)) return(c_mu$res)
        r <- call_batch(pv, mp, Lu, want_H = 0L)
        if (count) n_fg <<- n_fg + 1L
        if (length(r) < 3L || !is.finite(r[[1L]])) {
          res <- list(f = 1e30, g = rep(0, q), gp = rep(NA_real_, P))
        } else {
          res <- list(f = r[[1L]], g = r[[3L]], gp = r[[2L]])
        }
        c_mu$x <- mp
        c_mu$res <- res
        res
      }
      # 先走 Newton 步：Lu Lu' 就是平均 Hessian（或上一輪的），通常 2 到 3 步就到。走不通才交給 L-BFGS-B
      nw <- if (use_newton) cvi_newton_mu(ev_mu, ms, cvi_precision_solve(cp, Lu), tol = if (factr_mu < 1e6) 1e-14 else 1e-11)
      if (!is.null(nw)) return(list(mu = nw$mu, f_um = nw$res$f, gp = nw$res$gp))
      om <- stats::optim(ms, fn = \(m) ev_mu(m)$f, gr = \(m) ev_mu(m)$g,
                         method = "L-BFGS-B", control = list(maxit = mit, factr = factr_mu, lmm = 8L))
      r_end <- ev_mu(om$par)
      list(mu = om$par, f_um = r_end$f, gp = r_end$gp)
    }
    Lu <- L_start
    Hu <- H_start
    sc <- solve_mu(mu_start, Lu)
    if (!all(is.finite(sc$gp))) return(list(ok = FALSE, f = 1e30, gp = rep(NA_real_, P), mu = sc$mu, L = Lu, H = Hu))
    for (k in seq_len(n_lr)) {
      rh <- call_batch(pv, sc$mu, Lu, want_H = 1L)
      if (count) n_fgh <<- n_fgh + 1L
      if (length(rh) < 2L) break
      Hu <- if (!is.null(Hu) && damp < 1.0 && identical(dim(Hu), dim(rh[[2L]])) && length(Hu) == length(rh[[2L]])) {
        damp * rh[[2L]] + (1.0 - damp) * Hu
      } else {
        rh[[2L]]
      }
      Ln <- cvi_factor_precision(Hu, cp, nz_pairs)
      dL_k <- max(abs(log(pmax(Ln[diag_pos], 1e-12)) - log(pmax(Lu[diag_pos], 1e-12))))
      Lu <- Ln
      sc <- solve_mu(sc$mu, Lu)
      if (!all(is.finite(sc$gp))) return(list(ok = FALSE, f = 1e30, gp = rep(NA_real_, P), mu = sc$mu, L = Lu, H = Hu))
      if (dL_k < tol_L_in) break
    }
    f_elbo <- sc$f_um + sum(log(pmax(Lu[diag_pos], 1e-12))) - const_ent
    list(ok = TRUE, f = f_elbo, gp = sc$gp, mu = sc$mu, L = Lu, H = Hu)
  }

  r_cur <- equilibrate_q(p_cur, mu_cur, L_cur, H_cur, n_lr = if (use_lap) 3L else 4L,
                         maxit_mu = min(inner_maxit, if (use_lap) 15L else inner_maxit), tol_L_in = tol_L)
  mu_cur <- r_cur$mu
  L_cur <- r_cur$L
  if (!is.null(r_cur$H)) H_cur <- r_cur$H
  elbo_hist <- c(elbo_hist, -r_cur$f)
  if (is.function(on_eval)) on_eval(r_cur$f, n_fg)

  B_inv <- NULL
  if (P_free > 0L) {
    g_cur <- proj_grad(p_cur[i_free], r_cur$gp[i_free])
    tol_g <- max(5e-4, tol_p)
    has_B <- !is.null(B_inv_init)
    B_inv <- if (has_B) B_inv_init else diag(min(0.25, 0.3 / max(1, max(abs(g_cur)))), P_free)
    n_outer <- max_rounds
  }
  p_chk <- p_cur
  # 換成精確的 Hessian 之後，在現在的外層參數上重新平衡 q，梯度也重算。FALSE：平衡不了
  resettle <- function() {
    r <- equilibrate_q(p_cur, mu_cur, L_cur, NULL, n_lr = 4L, maxit_mu = 15L, tol_L_in = tol_L)
    if (!isTRUE(r$ok)) {
      if (P_free > 0L) g_cur <<- rep(Inf, P_free)
      return(FALSE)
    }
    r_cur <<- r
    mu_cur <<- r$mu
    L_cur <<- r$L
    if (!is.null(r$H)) H_cur <<- r$H
    if (P_free > 0L) g_cur <<- proj_grad(p_cur[i_free], r$gp[i_free])
    TRUE
  }

  # 收斂之後在終點再比一次便宜的 Hessian；不合就用精確的接著做
  repeat {
    converged <- P_free == 0L && isTRUE(r_cur$ok)
    if (P_free > 0L) {
      for (it in seq_len(n_outer)) {
        gn_inf <- max(abs(g_cur))
        if (gn_inf < tol_g) {
          converged <- TRUE
          break
        }
        # 走遠了：便宜的 Hessian 在新的位置再比一次，不合就在原地改用精確的重新平衡
        if (max(abs(p_cur - p_chk)) > 0.5) {
          p_chk <- p_cur
          if (isFALSE(hess_holds(p_cur, mu_cur, L_cur))) {
            # 這次平衡不另外算一輪，不然會少走一輪，停在還沒收斂的地方
            if (!resettle()) break
            gn_inf <- max(abs(g_cur))
            if (gn_inf < tol_g) {
              converged <- TRUE
              break
            }
          }
        }
        # 停在界限上、梯度往外推的參數這一步不動，其他參數的步也不含它的份（否則整步被擋，停在起點）
        held <- abs(g_cur) == 0 & r_cur$gp[i_free] != 0
        step <- -as.numeric(B_inv %*% g_cur)
        if (any(held) && !all(held)) {
          B_f <- B_inv[!held, !held, drop = FALSE] - B_inv[!held, held, drop = FALSE] %*% solve(B_inv[held, held, drop = FALSE], B_inv[held, !held, drop = FALSE])
          step[] <- 0
          step[!held] <- -as.numeric(B_f %*% g_cur[!held])
        }
        # Ensure descent alignment with projected gradient
        if (!all(is.finite(step)) || sum(step * g_cur) >= 0) {
          sc0 <- min(0.2, 0.25 / max(1, gn_inf))
          B_inv <- diag(sc0, P_free)
          has_B <- FALSE
          step <- -sc0 * g_cur
        }
        # Trust-region step cap
        max_s <- max(abs(step))
        if (max_s > 0.8) step <- step * (0.8 / max_s)

        gn2_cur <- sqrt(sum(g_cur^2))
        accepted <- FALSE
        for (alpha in c(1.0, 0.5, 0.25, 0.125, 0.05)) {
          pf_try <- pmin(pmax(p_cur[i_free] + alpha * step, lo_free), hi_free)
          if (max(abs(pf_try - p_cur[i_free])) < 1e-12) next
          pv_try <- expand_p(pf_try)
          r_try <- equilibrate_q(pv_try, mu_cur, L_cur, H_cur, n_lr = 3L, maxit_mu = min(12L, inner_maxit), tol_L_in = tol_L)
          if (!isTRUE(r_try$ok)) next
          g_try <- proj_grad(pf_try, r_try$gp[i_free])
          gn2_try <- sqrt(sum(g_try^2))
          if (gn2_try <= 0.995 * gn2_cur || max(abs(g_try)) < tol_g || (alpha <= 0.05 && gn2_try <= 1.25 * gn2_cur)) {
            s_v <- pf_try - p_cur[i_free]
            y_v <- g_try - g_cur
            sy <- sum(s_v * y_v)
            sn <- sqrt(sum(s_v^2))
            yn <- sqrt(sum(y_v^2))
            if (sy > 1e-10 * sn * yn) {
              if (!has_B) {
                # Nocedal-Wright initial scaling before first BFGS update
                B_inv <- diag(sy / max(yn^2, 1e-12), P_free)
                has_B <- TRUE
              }
              rho <- 1.0 / sy
              V_m <- diag(P_free) - rho * tcrossprod(s_v, y_v)
              B_inv <- V_m %*% B_inv %*% t(V_m) + rho * tcrossprod(s_v)
              B_inv <- 0.5 * (B_inv + t(B_inv))
            }
            p_cur <- pv_try
            mu_cur <- r_try$mu
            L_cur <- r_try$L
            if (!is.null(r_try$H)) H_cur <- r_try$H
            r_cur <- r_try
            g_cur <- g_try
            elbo_hist <- c(elbo_hist, -r_cur$f)
            if (is.function(on_eval)) on_eval(r_cur$f, n_fg)
            accepted <- TRUE
            if (max(abs(s_v)) < tol_p && max(abs(g_cur)) < 5 * tol_g) converged <- TRUE
            break
          }
        }
        if (converged) break
        if (!accepted) {
          if (max(abs(g_cur)) < 5e-3) converged <- TRUE
          break
        }
      }
      if (!converged && max(abs(g_cur)) < tol_g) converged <- TRUE
    }

    # Final tight equilibration at converged p_cur for accurate ELBO & Profiled SE base point
    r_fin <- equilibrate_q(p_cur, mu_cur, L_cur, H_cur, n_lr = 4L, maxit_mu = 15L, factr_mu = 1e5, tol_L_in = tol_L_fin)
    if (isTRUE(r_fin$ok)) {
      mu_cur <- r_fin$mu
      L_cur <- r_fin$L
      if (!is.null(r_fin$H)) H_cur <- r_fin$H
      r_cur <- r_fin
    }
    holds <- !check_end || hess_holds(p_cur, mu_cur, L_cur)
    if (isTRUE(holds)) break
    if (is.na(holds) || !resettle()) {
      converged <- FALSE
      break
    }
  }
  f_final <- r_cur$f

  # Stage 3: Exact Profiled / Linear-Response SE at converged (p_cur, mu_cur, L_cur)
  # Always warm-start each perturbation from the FIXED converged (mu_cur, L_cur) without mutating them.
  profile_grad <- function(p_try) {
    rt <- equilibrate_q(p_try, mu_cur, L_cur, H_cur, n_lr = 4L, maxit_mu = 12L, factr_mu = 1e5, tol_L_in = tol_L_fin, count = FALSE)
    rt$gp[i_free]
  }

  H_prof <- NULL
  vcov_out <- NULL
  if (isTRUE(se) && P_free > 0L) {
    g0 <- r_cur$gp[i_free]
    H_prof <- matrix(0, P_free, P_free)
    for (j in seq_len(P_free)) {
      idx <- i_free[j]
      h <- se_eps * max(1, abs(p_cur[idx]))
      if (identical(se_side, "central") && (p_cur[idx] - h >= lo[idx]) && (p_cur[idx] + h <= hi[idx])) {
        pp <- p_cur; pp[idx] <- pp[idx] + h
        pm <- p_cur; pm[idx] <- pm[idx] - h
        H_prof[, j] <- (profile_grad(pp) - profile_grad(pm)) / (2 * h)
      } else {
        dir <- if (p_cur[idx] + h <= hi[idx]) 1 else -1
        pp <- p_cur; pp[idx] <- pp[idx] + dir * h
        H_prof[, j] <- (profile_grad(pp) - g0) / (dir * h)
      }
    }
    H_prof <- 0.5 * (H_prof + t(H_prof))
    ev <- if (all(is.finite(H_prof))) eigen(H_prof, symmetric = TRUE, only.values = TRUE)$values else NA_real_
    if (!anyNA(ev) && min(ev) > 1e-10 * max(abs(ev))) {
      vcov_free <- solve(H_prof)
      vcov_out <- um_embed_vcov(vcov_free, i_free, P)
    } else {
      warning("lumos: CVI profiled information matrix is not positive definite; no standard errors", call. = FALSE)
    }
  }

  # Unpack final parameters back to torch tensor list
  par_out <- par
  par_out[th] <- lumos_unpack(p_cur, eng$like_p)
  psi_mean_orig <- mu_cur[cp$inv_perm]
  psi_sd_orig <- cvi_psi_marginal_sd(L_cur, cp)
  par_out[psi] <- lumos_unpack(psi_mean_orig, eng$like_s)

  list(
    par = par_out,
    value = as.numeric(f_final),
    grad = as.numeric(r_cur$gp),
    B_inv = B_inv,
    convergence = if (converged) 0L else 1L,
    counts = c(fg_both = n_fg, fgh = n_fgh, rounds = length(elbo_hist)),
    H = H_prof,
    vcov = vcov_out,
    cvi = list(
      S = S,
      seed = as.integer(seed),
      rounds = length(elbo_hist),
      converged = converged,
      elbo = -as.numeric(f_final),
      elbo_hist = elbo_hist,
      warm_start = if (!is.null(L_start)) "coarse" else if (use_lap) "laplace" else "cold",
      laplace_time = lap_time,
      psi_mean = psi_mean_orig,
      psi_sd = psi_sd_orig,
      mu_perm = mu_cur,
      L_val = L_cur,
      H_psi = H_cur,
      pattern = cp,
      nz_pairs = nz_pairs,
      fallback = attr(L_cur, "fallback") %||% cp$fallback %||% NULL,
      jitter = attr(L_cur, "jitter") %||% 0,
      stacked = !is.null(stk) && stk_checked,
      stacked_why = stk_why,
      hessian = if (!is.null(stk) && stk_hess) stk$info() else list(cheap = sep_rows != 0L, gap = sep_gap),
      se_kind = if (!is.null(vcov_out)) "CVI profiled linear response"
    )
  )
}

# Convenience top-level entry point: fits a model with Collapsed Variational Inference (CVI).
# S、max_rounds 等沒給（NULL）時用 spec 裡已有的設定，再沒有就用 cvi_defaults()
lumos_cvi <- function(spec, data = NULL, S = NULL, max_rounds = NULL, inner_maxit = NULL, damp = NULL,
                      tol_p = NULL, tol_L = NULL, warm_start = NULL, se = TRUE, se_eps = NULL,
                      se_side = NULL, chunk = 1000L, threads = NULL,
                      fixed = NULL, callbacks = list(), seed = NULL) {
  if (!inherits(spec, "um_spec")) {
    spec <- lumos_setup(spec, psi_method = "cvi")
  } else {
    spec$psi_method <- "cvi"
  }
  given <- Filter(Negate(is.null), list(S = S, max_rounds = max_rounds, inner_maxit = inner_maxit, damp = damp,
    tol_p = tol_p, tol_L = tol_L, warm_start = warm_start, se_eps = se_eps, se_side = se_side))
  spec$cvi <- cvi_check_config(utils::modifyList(spec$cvi %||% list(), given))
  if (!is.null(seed)) spec$seed <- as.integer(seed)
  lumos_fit(spec, data = data, chunk = chunk, callbacks = callbacks, se = se, threads = threads, fixed = fixed)
}

# Callback symmetric to lumos_callback_quad_check():
# - On a CVI fit: doubles S -> S_mult * S with fresh antithetic Sobol draws, re-solves mu, estimates 1-step
#   Newton displacement in SE units (monitors RQMC Monte Carlo error on the shared layer).
# - On a Laplace fit (d >= 1 with psi): evaluates CVI gradient at (phi_Lap, psi_Lap, L_Lap) with S draws,
#   re-solves mu, estimates 1-step Newton displacement from Laplace toward CVI in SE units (`psi_check2`).
lumos_callback_psi_check <- function(S_mult = 2L, S = 16L, warn_se = 0.5, warn_f = 0.05, warn = TRUE) {
  lumos_callback("psi_check", on_fit_end = function(ctx) {
    sp <- ctx$spec
    if (sp$d == 0L || length(sp$psi) == 0L || is.null(ctx$engine$um_fn)) return(invisible())
    eng <- ctx$engine
    th <- eng$th
    psi <- sp$psi
    V <- ctx$vcov_th
    p_hat <- as.numeric(lumos_pack(ctx$fit$par[th]))
    psi_hat <- as.numeric(lumos_pack(ctx$fit$par[psi]))
    P <- length(p_hat)
    q <- length(psi_hat)
    threads <- as.integer(max(1L, attr(eng$um_fn, "um_threads", exact = TRUE) %||% 1L))
    rflag <- as.integer(attr(eng$um_fn, "um_rows_flag", exact = TRUE) %||% 16L)

    is_cvi <- identical(sp$psi_method, "cvi") && !is.null(ctx$records$cvi)
    if (is_cvi) {
      cr <- ctx$records$cvi
      cp <- cr$pattern
      S_base <- as.integer(cr$S)
      S_new <- as.integer(max(S_base + 2L, round(S_base * S_mult)))
      if (S_new %% 2L != 0L) S_new <- S_new + 1L
      mu_p <- cr$mu_perm
      L_v <- cr$L_val
      seed_new <- as.integer((cr$seed %||% sp$seed %||% 1L) + 997L)
    } else {
      cp <- cvi_resolve_chol_pattern(sp$chol_pattern, sp$nz_pattern, q)
      nz_pairs <- cvi_sparse_pairs(sp$nz_pattern, cp)
      S_base <- 0L
      S_new <- as.integer(S)
      if (S_new %% 2L != 0L) S_new <- S_new + 1L
      mu_p <- psi_hat[cp$perm]
      r_h <- eng$eval(ctx$fit$par, grad = FALSE)
      H_d <- as.matrix(r_h$H$cpu())
      H_d <- 0.5 * (H_d + t(H_d))
      H_in <- if (!is.null(nz_pairs)) as.numeric(H_d[cbind(nz_pairs$i, nz_pairs$j)]) else H_d
      L_v <- cvi_factor_precision(H_in, cp, nz_pairs)
      seed_new <- as.integer((sp$seed %||% 1L) + 997L)
    }

    wk_new <- cvi_prepare_workers(eng, cp, S_new, seed = seed_new)
    perm0 <- wk_new$perm0; inv_perm0 <- wk_new$inv_perm0; row_idx0 <- wk_new$row_idx0
    col_ptr <- wk_new$col_ptr; diag_pos <- wk_new$diag_pos
    logdet_L <- sum(log(pmax(L_v[diag_pos], 1e-12)))
    const_ent <- 0.5 * q * log(2 * pi * exp(1))
    Z_new <- wk_new$Z; workers <- wk_new$workers; handles <- wk_new$handles
    ev_mu <- function(mp) {
      .Call(C_lumos_cvi_batch, handles, p_hat, mp, col_ptr, row_idx0, L_v,
            perm0, inv_perm0, Z_new, 0L, rflag, NULL, NULL, threads)
    }
    # Re-center mu under the new draw set (10 L-BFGS-B steps from mu_p)
    c_m <- new.env(parent = emptyenv())
    ev_wrap <- function(mp) {
      if (!is.null(c_m$x) && identical(mp, c_m$x)) return(c_m$res)
      r <- ev_mu(mp)
      res <- if (length(r) < 3L || !is.finite(r[[1L]])) list(f = 1e30, g = rep(0, q), gp = rep(NA_real_, P))
             else list(f = r[[1L]] + logdet_L - const_ent, g = r[[3L]], gp = r[[2L]])
      c_m$x <- mp; c_m$res <- res; res
    }
    om <- stats::optim(mu_p, fn = \(m) ev_wrap(m)$f, gr = \(m) ev_wrap(m)$g,
                       method = "L-BFGS-B", control = list(maxit = 15L, factr = 1e6))
    r2 <- ev_wrap(om$par)
    f_new <- r2$f
    dval <- f_new - ctx$fit$value

    # Reference gradient at current fit (so optimizer residual cancels)
    g1 <- if (is_cvi) {
      Z_old <- cvi_antithetic_Z(q, S_base, seed = cr$seed %||% sp$seed %||% 1L)
      w_old <- workers[seq_len(S_base)]
      h_old <- handles[seq_len(S_base)]
      r1 <- .Call(C_lumos_cvi_batch, h_old, p_hat, mu_p, col_ptr, row_idx0, L_v,
                  perm0, inv_perm0, Z_old, 0L, rflag, NULL, NULL, threads)
      if (length(r1) >= 3L) r1[[2L]] else rep(0, P)
    } else {
      tryCatch(eng$eval(ctx$fit$par, grad = TRUE)$g, error = \(e) rep(0, P))
    }
    dg <- r2$gp - g1
    if (!is.null(ctx$records$fixed_mask)) dg[ctx$records$fixed_mask] <- 0

    rec <- list(
      mode = if (is_cvi) "cvi_double_S" else "laplace_to_cvi",
      S = c(S_base, S_new),
      value = c(ctx$fit$value, f_new),
      value_change = dval,
      shift = NULL,
      shift_se = NA_real_,
      shift_maha = NA_real_
    )
    if (!is.null(V) && all(is.finite(dg))) {
      shift <- -as.numeric(V %*% dg)
      dv <- diag(V)
      rec$shift <- shift
      rec$shift_se <- if (any(dv > 0)) max(abs(shift[dv > 0]) / sqrt(dv[dv > 0])) else 0
      rec$shift_maha <- sqrt(max(sum(dg * as.numeric(V %*% dg)), 0))
    }
    msg <- if (!is.null(V) && is.finite(rec$shift_se) && rec$shift_se > warn_se) {
      if (is_cvi) sprintf("with S = %d draws the outer estimates would move by %.2f SE (objective %+.4f): consider larger S", S_new, rec$shift_se, dval)
      else sprintf("CVI (%d draws) shifts Laplace estimates by %.2f SE (objective %+.4f): consider psi_method = \"cvi\"", S_new, rec$shift_se, dval)
    } else if (is.null(V) && is.finite(dval) && abs(dval) > warn_f) {
      sprintf("with S = %d draws the objective changes by %+.4f (no standard errors to scale it)", S_new, dval)
    }
    rec$warned <- !is.null(msg)
    ctx$records$psi_check <- rec
    if (!is.null(msg) && warn) warning("lumos: psi check: ", msg, call. = FALSE)
  })
}
