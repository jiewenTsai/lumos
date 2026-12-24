# Two guards against traps of R torch (present in 0.16.3, the version lumos is tested with), seen only by the code of
# this package. Both can go once torch fixes them
# upstream (mlverse/torch pull requests 1471 and 1496).
#
# 1. One way in. torch_tensor() of a matrix with one column or one row (and a matching dtype) borrows the memory of the R
#    object: when R frees it the tensor holds garbage. Here every tensor made from R data is copied, and doubles are
#    float64 unless a dtype is given. The package code calls this function, never torch::torch_tensor() (a test checks it).
torch_tensor <- function(data, dtype = NULL, device = NULL, requires_grad = FALSE, pin_memory = FALSE) {
  if (is.null(dtype) && is.double(data) && !inherits(data, "integer64")) dtype <- torch::torch_float64()
  t <- torch::torch_tensor(data, dtype = dtype, device = device, pin_memory = pin_memory)$clone()
  if (requires_grad) t$requires_grad_(TRUE)
  t
}

# The same function for code outside the package (exported): a tensor that owns its memory, float64 for doubles.
lumos_tensor <- function(data, dtype = NULL, device = NULL, requires_grad = FALSE) {
  torch_tensor(data, dtype = dtype, device = device, requires_grad = requires_grad)
}

# 2. Arithmetic. With an R number on the left, torch makes a float32 tensor of it: `0.5 * t` for a 0-dim float64 t is
#    float32, and `0.1 * t` rounds 0.1 to float32 first. An R vector on the right is rounded the same way. Here the R
#    side takes the dtype of the tensor. Other operands go to base unchanged.
tensor_num <- function(x, t) {
  if (!t$dtype$is_floating_point) return(x)
  if (length(x) == 1L && is.null(dim(x))) return(torch::torch_scalar_tensor(x, dtype = t$dtype, device = t$device))
  torch::torch_tensor(x, dtype = t$dtype, device = t$device)$clone()
}
tensor_op <- function(op) {
  base_op <- get(op, envir = baseenv())
  function(e1, e2) {
    if (missing(e2)) return(base_op(e1))
    if (is.double(e1)) {
      if (inherits(e2, "torch_tensor")) e1 <- tensor_num(e1, e2)
    } else if (is.double(e2) && length(e2) > 1L && inherits(e1, "torch_tensor")) {
      e2 <- tensor_num(e2, e1)
    }
    base_op(e1, e2)
  }
}
`+` <- tensor_op("+")
`-` <- tensor_op("-")
`*` <- tensor_op("*")
`/` <- tensor_op("/")
`^` <- tensor_op("^")
