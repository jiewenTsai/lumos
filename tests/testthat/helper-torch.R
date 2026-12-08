skip_if_no_torch <- function() {
  testthat::skip_if_not(torch::torch_is_installed(), "torch not installed")
}

elgm_gh <- function(q) {
  if (q == 1) return(list(x = 0, w = sqrt(pi)))
  i <- seq_len(q - 1)
  jm <- matrix(0, q, q)
  jm[cbind(i, i + 1)] <- sqrt(i / 2)
  jm[cbind(i + 1, i)] <- sqrt(i / 2)
  e <- eigen(jm, symmetric = TRUE)
  o <- order(e$values)
  list(x = e$values[o], w = sqrt(pi) * e$vectors[1, o]^2)
}
