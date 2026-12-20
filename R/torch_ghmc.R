# Generalized HMC（GHMC，部分動量更新）與 MEADS 調參（2026-12-21）
#
# GHMC（Horowitz 1991）：每次只走 n_leapfrog（預設 1）步 leapfrog，像 MALA 一樣便宜；但動量不重抽，只部分更新
#   p <- alpha * p + sqrt(1 - alpha^2) * N(0, M)，所以軌跡會延續，像長軌跡的 HMC。拒絕時動量反向（p <- -p），
#   這樣核才對目標分配可逆地不變。
# 接受與否預設是一般的 Metropolis：每步重抽一個均勻值（MADL 的「基礎 MCMC」）。
#   persistent = TRUE 改用 Neal（2020）的持續均勻值（MEADS 論文 Algorithm 1）：每條鏈記一個 u（在 (-1, 1) 上），
#   每步 u <- ((u + 1 + delta) mod 2) - 1，|u| < r 就接受，接受後 u <- u / r；delta = (1 - 保留係數^2) / 2。
#   u 一直保持均勻分配，所以一樣正確（論證要用 MCMC 的不變性理論，略超出 MADL）；好處是接受與拒絕會各自聚在一起，
#   動量反向的次數變少。
# 調參：
#   adapt = "dual_averaging"：所有鏈共用一個步長，用 dual averaging 追目標接受率；alpha = exp(-eps)
#     （在 MAP 共變異數白化的座標裡，後驗尺度約為 1，動量大約延續 1 / eps 步、走一個標準差的距離）。
#   adapt = "meads"（Hoffman & Sountsov 2022，Algorithm 3；已對照論文原文）：鏈分成 K = n_folds 組。
#     第 t 次疊代跳過第 (t mod K) 組不更新；其餘每一組 k 的參數只用鄰組 k - 1（mod K）上一步的狀態估計：
#       s = 鄰組位置的跨鏈標準差（對角預條件）；
#       eps = min(1, 0.5 / sqrt(lambda_max(預條件後梯度的二階動差)))；
#       gamma = max(1 / t, 1 / sqrt(lambda_max(預條件後位置的共變異數)))；動量保留 exp(-eps * gamma)
#       （論文的 alpha = 1 - exp(-2 eps gamma) 是「重抽的比例」，sqrt(1 - alpha) = exp(-eps gamma) 就是這裡的保留係數）。
#     每 K 次疊代把鏈隨機重分組。lambda_max 用 tr(A^2) / tr(A) 估（論文 Algorithm 2：tr(A^2) 只用不同鏈的
#     Gram 矩陣元素，去掉對角），不必做特徵分解。
#     與論文不同的兩處：(1) 接受預設用一般 Metropolis（persistent = TRUE 才同論文）；(2) 暖身後用全部鏈估一組參數、
#     固定不變（論文一直調）。
# 所有鏈同步成一個 [C, D] 的 float64 張量；eps、alpha 是每條鏈一個值的 [C] 張量，s 是 [C, D]。

#' Preconditioned batched generalized HMC (GHMC) with dual-averaging or MEADS adaptation
#'
#' Generalized HMC (Horowitz 1991) takes one leapfrog step per iteration (as cheap as MALA) but only partly
#' refreshes the momentum, so trajectories persist across iterations as in long-trajectory HMC; a rejection
#' reverses the momentum. With `adapt = "meads"` the chains are
#' split into folds and each fold's diagonal preconditioner, step size and damping are estimated from a
#' neighboring fold, one fold skipping its update each iteration (Hoffman and Sountsov 2022); with `adapt = "dual_averaging"` one step size is tuned for a
#' target acceptance rate.
#'
#' @inheritParams lumos_batched_mala
#' @param step_size Initial step size (used by `adapt = "dual_averaging"`).
#' @param target_accept Target acceptance rate for `adapt = "dual_averaging"` (default `0.8`).
#' @param n_leapfrog Leapfrog steps per iteration (default `1L`).
#' @param adapt `"dual_averaging"` (default) or `"meads"`.
#' @param n_folds Number of chain folds for `adapt = "meads"` (default `4L`; needs at least 2 chains per fold).
#' @param damping Momentum damping per unit time for `adapt = "dual_averaging"` (default `1`): the momentum
#'   is multiplied by `exp(-damping * step_size)` before its partial refresh.
#' @param persistent Logical: use Neal's (2020) persistent uniform value for the accept/reject decision, as in
#'   the MEADS paper (default `FALSE`: a fresh uniform value each iteration).
#' @return A list of class `"lumos_mcmc"` with `draws` (`[n_samples, n_chains, D]`), `summary`,
#'   `accept_rate`, `step_size`, `damping`, `elapsed`, and `method` (`"ghmc"` or `"meads"`).
#' @export
lumos_ghmc <- function(log_prob_fn = NULL, init, n_chains = 32L, n_warmup = 200L, n_samples = 200L,
                       step_size = 0.5, target_accept = 0.8, n_leapfrog = 1L, adapt = c("dual_averaging", "meads"),
                       n_folds = 4L, damping = 1, persistent = FALSE, precond = NULL, init_sd = 0.2, par_names = NULL, seed = 1L,
                       device = NULL, val_grad_fn = NULL, trace = FALSE) {
  adapt <- match.arg(adapt)
  if (is.null(log_prob_fn) && is.null(val_grad_fn)) {
    stop("lumos_ghmc: supply either `log_prob_fn` or `val_grad_fn`", call. = FALSE)
  }
  old_rng <- torch::torch_get_rng_state()
  on.exit(torch::torch_set_rng_state(old_rng), add = TRUE)
  torch::torch_manual_seed(as.integer(seed))
  dev <- if (is.null(device)) lumos_device("cpu") else lumos_device(device)
  f64 <- torch::torch_float64()
  n_warmup <- as.integer(n_warmup)
  n_samples <- as.integer(n_samples)
  n_leapfrog <- as.integer(n_leapfrog)
  n_folds <- as.integer(n_folds)

  D <- if (is.matrix(init) || (inherits(init, "torch_tensor") && init$ndim == 2L)) ncol(init) else length(init)
  pc <- mcmc_make_precond(D, precond, dev)
  to_z <- function(w) if (pc$mode == "full") torch::torch_matmul(w, pc$L$t()) else w * pc$scale$unsqueeze(1L)
  to_w <- function(z_t) {
    if (pc$mode == "full") torch::linalg_solve_triangular(pc$L, z_t$t(), upper = FALSE)$t() else z_t / pc$scale$unsqueeze(1L)
  }
  eval_w <- function(w) {
    vg <- mcmc_eval_val_grad(log_prob_fn, to_z(w), val_grad_fn = val_grad_fn)
    gw <- if (pc$mode == "full") torch::torch_matmul(vg$grad, pc$L) else vg$grad * pc$scale$unsqueeze(1L)
    list(lp = vg$lp, grad = gw)
  }

  w <- mcmc_init_whitened(init, n_chains, init_sd, pc, to_w, dev)
  C <- w$shape[1L]
  if (adapt == "meads" && C < 2L * n_folds) {
    stop(sprintf("lumos_ghmc: adapt = \"meads\" needs at least %d chains (2 per fold); got %d", 2L * n_folds, C), call. = FALSE)
  }
  cur <- eval_w(w)
  init_fix <- mcmc_sanitize_init(w, cur, init, init_sd, to_w, eval_w, dev)
  w <- init_fix$w
  cur <- init_fix$cur

  # 每條鏈的參數：對角預條件 s（逆質量的平方根）、步長 eps、動量保留 alpha
  s <- torch::torch_ones(c(C, D), dtype = f64, device = dev)
  eps <- torch::torch_full(C, step_size, dtype = f64, device = dev)
  alpha <- torch::torch_exp(-damping * eps)
  p <- torch::torch_randn(c(C, D), dtype = f64, device = dev) / s
  u <- if (isTRUE(persistent)) torch::torch_rand(C, dtype = f64, device = dev) * 2 - 1

  # tr(A^2) / tr(A)，A = E[x x^T]（X 是 [n, D]，每列一條鏈）。論文 Algorithm 2：S = X X^T，
  # tr(A) 估成 tr(S) / n，tr(A^2) 估成不同鏈之間 S 元素平方的平均（去掉對角，才是不偏的）
  lam_max <- function(X) {
    n <- X$shape[1L]
    S <- torch::torch_matmul(X, X$t())
    l1 <- S$diagonal()$sum() / n
    l2 <- (S$pow(2)$sum() - S$diagonal()$pow(2)$sum()) / (n * (n - 1))
    as.numeric((l2 / torch::torch_clamp(l1, min = 1e-300))$item())
  }
  # 用 rows 那些鏈的位置與梯度估 MEADS 的參數；t 是疊代次數（阻尼的下限 1 / t）
  meads_par <- function(rows, t) {
    W <- w[rows, ]
    G <- cur$grad[rows, ]
    ok <- torch::torch_isfinite(cur$lp[rows]) & torch::torch_isfinite(G)$all(dim = 2L)
    if (as.integer(ok$sum()$item()) >= 2L) {
      W <- W[ok, ]
      G <- G[ok, ]
    }
    sd_w <- torch::torch_clamp(W$std(dim = 1L), min = 1e-3, max = 1e3)
    lg <- lam_max(G * sd_w$unsqueeze(1L))
    lx <- lam_max((W - W$mean(dim = 1L, keepdim = TRUE)) / sd_w$unsqueeze(1L))
    e <- min(1, 0.5 / sqrt(max(lg, 1e-12)))
    g <- max(1 / t, 1 / sqrt(max(lx, 1e-12)))
    list(s = sd_w, eps = e, alpha = exp(-e * g))
  }
  set_par <- function(idx, mp) {
    # 預條件換了，動量照比例換尺度，分配維持 N(0, diag(1 / s^2))
    p[idx, ] <<- p[idx, ] * s[idx, ] / mp$s$unsqueeze(1L)
    s[idx, ] <<- mp$s$unsqueeze(1L)$expand(c(length(idx), D))
    eps[idx] <<- mp$eps
    alpha[idx] <<- mp$alpha
  }
  folds <- NULL
  # 疊代 t 開始前：每 K 次重分組；跳過的那一組回傳成 skip，其餘各組用鄰組設參數
  meads_schedule <- function(t) {
    if ((t - 1L) %% n_folds == 0L) {
      perm <- as.integer(torch::torch_randperm(C, dtype = torch::torch_long(), device = "cpu")) + 1L
      folds <<- split(perm, rep(seq_len(n_folds), length.out = C))
    }
    skip <- (t %% n_folds) + 1L
    for (k in setdiff(seq_len(n_folds), skip)) set_par(folds[[k]], meads_par(folds[[((k - 2L) %% n_folds) + 1L]], t))
    folds[[skip]]
  }

  # dual averaging（adapt = "dual_averaging"）
  log_eps <- log(step_size)
  mu_da <- log(2 * step_size)
  log_eps_bar <- log_eps
  H_da <- 0
  m_da <- 0L
  gamma_da <- 0.05; t0_da <- 10; kappa_da <- 0.75

  draws <- array(NA_real_, dim = c(n_samples, C, D))
  acc_hist <- numeric(n_warmup + n_samples)
  n_tot <- n_warmup + n_samples
  t0 <- proc.time()[["elapsed"]]
  kin <- function(pp) 0.5 * (pp * s)$pow(2)$sum(dim = 2L)
  for (it in seq_len(n_tot)) {
    # MEADS 暖身：設好各組參數，跳過的那一組這次不動
    active <- NULL
    if (adapt == "meads" && it <= n_warmup) {
      skip_rows <- meads_schedule(it)
      active <- torch::torch_ones(C, dtype = torch::torch_bool(), device = dev)
      active[skip_rows] <- FALSE
    }
    p_old <- p
    u_old <- u
    # 1. 部分動量更新
    xi <- torch::torch_randn(c(C, D), dtype = f64, device = dev)
    a_col <- alpha$unsqueeze(2L)
    p <- a_col * p + torch::torch_sqrt(1 - a_col$pow(2)) * xi / s
    # 2. leapfrog（逆質量 diag(s^2)）
    e_col <- eps$unsqueeze(2L)
    w_new <- w
    p_new <- p + 0.5 * e_col * cur$grad
    for (l in seq_len(n_leapfrog)) {
      w_new <- w_new + e_col * s$pow(2) * p_new
      prop <- eval_w(w_new)
      p_new <- p_new + (if (l < n_leapfrog) 1 else 0.5) * e_col * prop$grad
    }
    # 3. Metropolis 接受；拒絕時動量反向
    log_r <- (prop$lp - kin(p_new)) - (cur$lp - kin(p))
    prop_ok <- torch::torch_isfinite(prop$lp) & torch::torch_isfinite(prop$grad)$all(dim = 2L) & !torch::torch_isnan(log_r)
    log_r <- torch::torch_where(prop_ok, log_r, torch::torch_full_like(log_r, -Inf))
    if (isTRUE(persistent)) {
      delta <- (1 - alpha$pow(2)) / 2
      u <- torch::torch_remainder(u + 1 + delta, 2) - 1
      accept <- torch::torch_log(torch::torch_abs(u)) < log_r
      if (!is.null(active)) accept <- accept & active
      u <- torch::torch_where(accept, u * torch::torch_exp(-torch::torch_clamp(log_r, max = 700)), u)
      if (!is.null(active)) u <- torch::torch_where(active, u, u_old)
    } else {
      accept <- torch::torch_log(torch::torch_rand(C, dtype = f64, device = dev)) < log_r
      if (!is.null(active)) accept <- accept & active
    }
    acc_col <- accept$unsqueeze(2L)
    w <- torch::torch_where(acc_col, w_new, w)
    p <- torch::torch_where(acc_col, p_new, -p)
    if (!is.null(active)) p <- torch::torch_where(active$unsqueeze(2L), p, p_old)
    cur$lp <- torch::torch_where(accept, prop$lp, cur$lp)
    cur$grad <- torch::torch_where(acc_col, prop$grad, cur$grad)
    acc_prob <- torch::torch_exp(torch::torch_clamp(log_r, max = 0))
    mean_acc <- as.numeric((if (is.null(active)) acc_prob$mean() else acc_prob[active]$mean())$item())
    acc_hist[it] <- mean_acc

    if (it <= n_warmup) {
      if (adapt == "meads") {
        # 暖身結束：全部鏈共用一組，用全部鏈估，之後固定
        if (it == n_warmup) set_par(seq_len(C), meads_par(seq_len(C), it))
      } else {
        m_da <- m_da + 1L
        eta_da <- 1 / (m_da + t0_da)
        H_da <- (1 - eta_da) * H_da + eta_da * (target_accept - mean_acc)
        log_eps <- mu_da - (sqrt(m_da) / gamma_da) * H_da
        log_eps <- min(max(log_eps, log(1e-5)), log(5.0))
        w_bar <- m_da^(-kappa_da)
        log_eps_bar <- w_bar * log_eps + (1 - w_bar) * log_eps_bar
        if (it == n_warmup) log_eps <- log_eps_bar
        eps <- torch::torch_full(C, exp(log_eps), dtype = f64, device = dev)
        alpha <- torch::torch_exp(-damping * eps)
      }
    } else {
      draws[it - n_warmup, , ] <- as.matrix(to_z(w)$to(device = "cpu"))
    }
    if (isTRUE(trace) && (it %% 50L == 0L || it == n_tot)) {
      message(sprintf("lumos_ghmc (%s): iter %d/%d  eps=%.4f  alpha=%.3f  acc=%.2f", adapt, it, n_tot,
        as.numeric(eps$mean()$item()), as.numeric(alpha$mean()$item()), mean_acc))
    }
  }
  elapsed <- proc.time()[["elapsed"]] - t0
  structure(list(
    draws = draws,
    summary = mcmc_diagnostics(draws, par_names = par_names),
    accept_rate = mean(acc_hist[(n_warmup + 1L):n_tot]),
    step_size = as.numeric(eps$mean()$item()),
    damping = as.numeric((-torch::torch_log(alpha) / eps)$mean()$item()),
    elapsed = elapsed,
    n_chains = C,
    n_samples = n_samples,
    method = if (adapt == "meads") "meads" else "ghmc"
  ), class = "lumos_mcmc")
}
