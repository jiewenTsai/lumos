# exp-advb ψ 層原型（2026-12-18）。ψ 是跨單位共用的潛在變項（例如當成隨機效果的題目參數）
#
# g(θ, ψ) = 引擎的目標（各單位的負邊際對數概似相加）加先驗項。ψ 用 Laplace 積掉：
#   obj(θ) = g(θ, ψ̂) + ½ log|H| − (q / 2) log 2π，ψ̂ = argmin_ψ g，H = ∂²g/∂ψ²
# 導數全部用自動微分，逐塊算。|H| 是各塊相加之後才取行列式，所以分三趟：
#   第 1 趟：累加 H，取 W = H⁻¹
#   第 2 趟：每塊算 y + ½⟨W, H_塊⟩ 對 θ 與 ψ 的梯度（log|H| 的微分是 tr(H⁻¹ dH)，可以逐塊加）
#   第 3 趟：ψ̂ 隨 θ 移動的那一項，−(∂²g/∂θ∂ψ) H⁻¹ ∂_ψ(½ log|H|)，是一個 Hessian 乘向量
# psi：par 裡屬於 ψ 的名稱

# hess = "exact"：H 是 g 的真正二階導數，每塊對 ψ 的每個元素各做一次穿過整張圖（解眾數、求積）的反向
# hess = "fixed"：節點固定時的 H，= −Σ_單位 { E[曲率] + Cov[梯度] }，期望與共變數是對節點取（權重是後驗權重）
#   反向只穿過 lj 本身，不穿過解眾數與求積。節點仍留在圖裡，所以三階導數照樣由自動微分給
#   這是 lumos 的 fixed_hess 的做法。lumos 的 rows_hess 另外利用「一列資料只讀少數幾個 ψ」，那要切計算圖，這裡沒有
um_psi <- function(eng, psi, hess = c("exact", "fixed")) {
  hess <- match.arg(hess)
  flat <- function(g) torch_cat(lapply(g, \(t) t$reshape(-1L)))
  rows <- function(g, x, graph) torch_stack(lapply(seq_len(g$shape[1L]), \(i) flat(um_grad(g[i], x, graph = graph))))
  # 固定節點的 H（一塊）。x：節點 [n, S, d]。graph = TRUE 時結果留在圖裡
  # 支援單組節點（M = 1，MML）、多組單點（M > 1, K = 1，ELBO：各節點無跨節點 logsumexp 共變異）與多組多點（IWAE）
  fixed_h <- function(p, cx, x, graph) {
    ps <- p[psi]
    q <- sum(vapply(ps, \(t) t$numel(), 0))
    dl <- torch_zeros(q, dtype = dt64())$requires_grad_(TRUE)
    pd <- p
    at <- 0L
    for (nm in psi) {
      k <- ps[[nm]]$numel()
      pd[[nm]] <- ps[[nm]] + dl$narrow(1L, at + 1L, k)$reshape(ps[[nm]]$shape)
      at <- at + k
    }
    nd <- eng$nodes
    M_sets <- as.integer(nd$M %||% 1L)
    K_set <- as.integer(nd$K %||% 1L)
    ell <- cx$ell(pd, x)
    n_c <- ell$shape[1L]
    if (M_sets > 1L && K_set == 1L) {
      # ELBO (K = 1, M > 1)：目標是對 M 個節點的線性加權平均，跨節點共變異項恆為 0
      pk <- nd$wm$unsqueeze(1L)$expand(c(n_c, M_sets))
      gs <- um_grad((ell * pk)$sum(), list(dl), graph = TRUE)[[1L]]
      return(-rows(gs, list(dl), graph))
    }
    w <- torch_ones_like(ell)$requires_grad_(TRUE)
    g <- um_grad((ell * w)$sum(), list(dl), graph = TRUE)[[1L]]
    G <- torch_stack(lapply(seq_len(q), \(i) um_grad(g[i], list(w), graph = graph)[[1L]]), dim = 3L)
    if (M_sets == 1L) {
      pk <- nnf_softmax(cx$ell(p, x) + cx$lw, dim = 2L)
      if (!graph) pk <- pk$detach()
      gb <- (pk$unsqueeze(3L) * G)$sum(dim = 2L)
      cov <- torch_einsum("ns,nsa,nsb->ab", list(pk, G, G)) - torch_matmul(gb$t(), gb)
      gs <- um_grad((ell * pk)$sum(), list(dl), graph = TRUE)[[1L]]
      return(-(rows(gs, list(dl), graph) + cov))
    }
    # 多組 IWAE (M > 1, K > 1)：各組內做 softmax，再以 wm 加權
    S3 <- (cx$ell(p, x) + cx$lw)$view(c(n_c, M_sets, K_set))
    pi3 <- nnf_softmax(S3, dim = 3L)
    if (!graph) pi3 <- pi3$detach()
    wm_v <- nd$wm$view(c(1L, M_sets, 1L))
    pk <- (pi3 * wm_v)$reshape(c(n_c, M_sets * K_set))
    G4 <- G$view(c(n_c, M_sets, K_set, q))
    gb3 <- (pi3$unsqueeze(4L) * G4)$sum(dim = 3L)
    cov <- torch_einsum("nmk,nmka,nmkb->ab", list(pi3 * wm_v, G4, G4)) -
      torch_einsum("nma,nmb->ab", list(gb3 * wm_v, gb3))
    gs <- um_grad((ell * pk)$sum(), list(dl), graph = TRUE)[[1L]]
    -(rows(gs, list(dl), graph) + cov)
  }
  # 值、對 ψ 的梯度、H（d = 0 時優先走 lumos C++ Hessian，q = 900 僅 ~0.15 s）
  gh <- function(par) {
    if (is.function(eng$fgh_psi)) return(eng$fgh_psi(par, psi))
    eng$pass(par, function(y, p, cx) {
      ps <- unname(p[psi])
      g <- flat(um_grad(y, ps, graph = TRUE))
      H <- if (hess == "exact" || is.null(cx)) rows(g, ps, FALSE) else fixed_h(p, cx, cx$x()$detach(), FALSE)
      list(f = y, g = g, H = H)
    })
  }
  put <- function(par, x) {
    out <- lumos_unpack(x, par[psi])
    par[psi] <- out
    par
  }
  # 內層：對 ψ 做有回溯的 Newton；H 非正定時以特徵值絕對值修正確保為下降方向
  inner <- function(par, tol = 1e-8, max_iter = 50L) {
    r <- gh(par)
    for (it in seq_len(max_iter)) {
      H <- 0.5 * (r$H + r$H$t())
      ch <- linalg_cholesky_ex(H)
      step <- if (as.integer(ch$info$item()) == 0L) {
        -as.numeric(torch_cholesky_solve(r$g$unsqueeze(2L), ch$L)$squeeze(2L))
      } else {
        eg <- linalg_eigh(H)
        lam <- eg[[1L]]$abs()$clamp(min = 1e-6)
        -as.numeric(torch_matmul(eg[[2L]], torch_matmul(eg[[2L]]$t(), r$g$unsqueeze(2L)) / lam$unsqueeze(2L))$squeeze(2L))
      }
      x <- lumos_pack(par[psi])
      al <- 1
      repeat {
        cand <- put(par, x + al * step)
        rc <- tryCatch(gh(cand), error = \(e) NULL)
        if (!is.null(rc) && is.finite(as.numeric(rc$f$item())) && as.numeric(rc$f$item()) <= as.numeric(r$f$item()) + 1e-10 * max(1, abs(as.numeric(r$f$item())))) break
        al <- al * 0.5
        if (al < 1e-6) stop("lumos: the inner solve for psi could not decrease the objective", call. = FALSE)
      }
      par <- cand
      r <- rc
      if (max(abs(al * step)) < tol) break
    }
    g_end <- as.numeric(r$g$abs()$max()$item())
    h_sc <- 1 + as.numeric(r$H$abs()$max()$item())
    if (!is.finite(g_end) || g_end > 1e-4 * h_sc) {
      stop(sprintf("lumos: the inner solve for psi did not converge in %d steps (max |gradient| %.2e)", max_iter, g_end), call. = FALSE)
    }
    list(par = par, r = r, iter = it)
  }
  # 外層目標與對 θ 的梯度。par 裡的 ψ 當起點
  eval <- function(par, grad = TRUE) {
    s <- inner(par)
    par <- s$par
    H <- 0.5 * (s$r$H + s$r$H$t())
    ch <- linalg_cholesky_ex(H)
    if (as.integer(ch$info$item()) != 0L) stop("lumos: the psi Hessian is not positive definite", call. = FALSE)
    q <- H$shape[1L]
    f <- as.numeric(s$r$f$item()) + as.numeric(ch$L$diag()$log()$sum()$item()) - 0.5 * q * log(2 * pi)
    out <- list(f = f, par = par, H = H, inner_iter = s$iter, g_psi_max = as.numeric(s$r$g$abs()$max()$item()))
    if (!grad) return(out)
    W <- torch_cholesky_inverse(ch$L)
    if (is.function(eng$laplace_grad)) {
      g_fast <- tryCatch(eng$laplace_grad(par, psi, W), error = \(e) NULL)
      if (!is.null(g_fast) && all(is.finite(g_fast))) {
        out$g <- g_fast
        return(out)
      }
    }
    th <- setdiff(names(par), psi)
    a <- eng$pass(par, function(y, p, cx) {
      ps <- unname(p[psi])
      Hc <- if (hess == "exact" || is.null(cx)) rows(flat(um_grad(y, ps, graph = TRUE)), ps, TRUE) else fixed_h(p, cx, cx$x(), TRUE)
      ht <- (W * Hc)$sum() * 0.5
      # one backward pass over the Hessian graph for both blocks (the psi block of y is subtracted: its gradient is 0
      # at the inner optimum only up to the solve tolerance)
      gy <- um_grad(y, ps)
      a2 <- um_grad(y + ht, c(unname(p[th]), ps))
      nt <- length(th)
      list(th = flat(a2[seq_len(nt)]), ps = flat(Map(`-`, a2[nt + seq_along(ps)], gy)))
    })
    v <- torch_matmul(W, a$ps)
    b <- eng$pass(par, function(y, p, cx) {
      g <- flat(um_grad(y, unname(p[psi]), graph = TRUE))
      list(th = flat(um_grad((g * v)$sum(), unname(p[th]))))
    })
    out$g <- as.numeric(a$th - b$th)
    out
  }
  list(eval = eval, inner = inner, gh = gh, psi = psi, hess = hess, colour_info = eng$colour_info)
}


# exp-advb：擬合之後的量（2026-12-18）。不依賴後端：ψ 層的物件只要有 eval(par) 回傳 f、g、par、H
#
# um_psi_se()：ψ 層的標準誤
#   外層參數 θ：Laplace 目標對 θ 的 Hessian，用解析梯度的中央差分（目標裡有 ½ log|H|，全用自動微分要四階導數。
#     TMB 的 sdreport 也是對梯度做差分）。2 × (θ 的個數) 次求值
#   ψ：Var(ψ̂) ≈ H⁻¹ + J V_θ Jᵀ，J = dψ̂/dθ，直接用同一批求值回傳的 ψ̂ 做差分，不用多算
# 回傳的 vcov 是 (θ, ψ) 的聯合共變數，順序是 lumos_pack(par[c(th, psi)])
# side："forward"（預設，使用者 2026-12-19 決定）是前向差分，P + 1 次求值，誤差是步長的一次方。"central" 是中央差分，2P + 1 次求值。實驗記錄 TE284：兩者的標準誤相差約 1e-4，前向的時間是一半
# free：只對自由的外層元素差分（剖面概似用）。keep：給一個 environment 時把外層 Hessian 存在 keep$H，不是正定也存（弱識別診斷用）
um_psi_se <- function(lay, par, th, psi, h = 1e-4, side = c("forward", "central"), free = NULL, keep = NULL, threads = NULL) {
  side <- match.arg(side)
  # 引擎內部外層參數的順序是 setdiff(names(par), psi)。th 的順序不同時差分出來的矩陣列與行對不上（對抗審查 M5）
  if (!identical(th, setdiff(names(par), psi))) stop("lumos: th must be setdiff(names(par), psi), in that order", call. = FALSE)
  x <- lumos_pack(par[th])
  r0 <- lay$eval(par)
  par <- r0$par
  base <- if (side == "forward") list(g = r0$g, s = lumos_pack(par[psi]))
  if (is.null(free)) free <- rep(TRUE, length(x))
  P <- length(x)
  q_psi <- length(lumos_pack(par[psi]))
  Hh <- matrix(0, P, P)
  J <- matrix(0, q_psi, P)
  idx_f <- which(free)
  thr <- as.integer(threads %||% 1L)
  use_batch <- length(idx_f) >= 2L && thr > 1L && is.function(lay$um_fn) && is.function(lay$clone)
  if (use_batch) {
    hi_v <- h * (1 + abs(x[idx_f]))
    if (side == "forward") {
      par_mat <- matrix(rep(x, each = length(idx_f)), nrow = length(idx_f), ncol = P)
      par_mat[cbind(seq_along(idx_f), idx_f)] <- x[idx_f] + hi_v
      bt <- lumos_eval_batch(lay, par_mat, grad = TRUE, threads = thr, par = par)
      if (!all(bt$ok)) stop("lumos: um_psi_se batch evaluation failed at a perturbed parameter point", call. = FALSE)
      for (k in seq_along(idx_f)) {
        i <- idx_f[k]
        Hh[, i] <- (bt$g[k, ] - base$g) / hi_v[k]
        J[, i] <- (bt$psi[k, ] - base$s) / hi_v[k]
      }
    } else {
      m <- length(idx_f)
      par_mat <- matrix(rep(x, each = 2L * m), nrow = 2L * m, ncol = P)
      par_mat[cbind(seq_len(m), idx_f)] <- x[idx_f] + hi_v
      par_mat[cbind(m + seq_len(m), idx_f)] <- x[idx_f] - hi_v
      bt <- lumos_eval_batch(lay, par_mat, grad = TRUE, threads = thr, par = par)
      if (!all(bt$ok)) stop("lumos: um_psi_se batch evaluation failed at a perturbed parameter point", call. = FALSE)
      for (k in seq_along(idx_f)) {
        i <- idx_f[k]
        Hh[, i] <- (bt$g[k, ] - bt$g[m + k, ]) / (2 * hi_v[k])
        J[, i] <- (bt$psi[k, ] - bt$psi[m + k, ]) / (2 * hi_v[k])
      }
    }
  } else {
    at <- function(xx) {
      cur <- par
      cur[th] <- lumos_unpack(xx, par[th])
      r <- lay$eval(cur)
      list(g = r$g, s = lumos_pack(r$par[psi]))
    }
    for (i in idx_f) {
      hi <- h * (1 + abs(x[i]))
      up <- at(replace(x, i, x[i] + hi))
      if (side == "forward") {
        Hh[, i] <- (up$g - base$g) / hi
        J[, i] <- (up$s - base$s) / hi
        next
      }
      dn <- at(replace(x, i, x[i] - hi))
      Hh[, i] <- (up$g - dn$g) / (2 * hi)
      J[, i] <- (up$s - dn$s) / (2 * hi)
    }
  }
  Hh <- Hh[free, free, drop = FALSE]
  J <- J[, free, drop = FALSE]
  denom <- max(abs(Hh))
  asym <- if (is.finite(denom) && denom > 0) max(abs(Hh - t(Hh))) / denom else 0
  Hs <- 0.5 * (Hh + t(Hh))
  if (!is.null(keep)) keep$H <- Hs
  if (!all(is.finite(Hs)) || min(eigen(Hs, symmetric = TRUE, only.values = TRUE)$values) <= 0) stop("lumos: the information matrix of the outer parameters is not positive definite", call. = FALSE)
  V <- solve(Hs)
  Hi <- solve(as.matrix(r0$H))
  Vs <- Hi + J %*% V %*% t(J)
  list(par = par, vcov = rbind(cbind(V, V %*% t(J)), cbind(J %*% V, Vs)), se_th = sqrt(diag(V)), se_psi = sqrt(diag(Vs)),
    se_psi_cond = sqrt(diag(Hi)), asym = asym, n_eval = (if (side == "forward") sum(free) else 2L * sum(free)) + 1L)
}
