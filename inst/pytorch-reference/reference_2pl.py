# Reference implementation in PyTorch (torch.func) of what the lumos unit-marginal engine computes:
# marginal maximum likelihood for a 2PL by per-unit adaptive Gauss-Hermite quadrature.
# It is here so that the numbers of lumos can be checked against an independent program.
#
# Run reference_2pl.R first (it writes y_<N>.csv, lumos_opt_<N>.txt and lumos_se_<N>.txt into the
# current directory), then:   python reference_2pl.py <N> <threads>
# Needs torch, numpy and scipy. See README.md in this folder for the recorded results.
import sys, math, time, torch, numpy as np
import torch.nn.functional as F
from torch.func import grad, hessian, vmap
torch.set_default_dtype(torch.float64)
N = int(sys.argv[1]); thr = int(sys.argv[2]); torch.set_num_threads(thr); Q = 15
y = torch.tensor(np.loadtxt(f"y_{N}.csv", delimiter=","))
J = y.shape[1]

def gauss_hermite(n):                                   # probabilists' rule, Golub-Welsch
    s = torch.arange(1, n, dtype=torch.float64).sqrt()
    x, V = torch.linalg.eigh(torch.diag(s, 1) + torch.diag(s, -1))
    w = V[0] ** 2
    return x, (w / w.sum()).log()
z, logw = gauss_hermite(Q)
logw = logw + 0.5 * z ** 2 + 0.5 * math.log(2 * math.pi)  # w / phi(z)
z = z.unsqueeze(0)                                       # [d, Q]

def lj(u, y, la, b):                                     # ONE unit, ONE latent value u [d] -> scalar log joint
    eta = la.exp() * u[0] - b
    return (y * eta - F.softplus(eta)).sum() - 0.5 * (u ** 2).sum() - 0.5 * math.log(2 * math.pi)

dims = (0, 0, None, None)
g_u = vmap(grad(lj), in_dims=dims)                       # [n, d]
H_u = vmap(hessian(lj), in_dims=dims)                    # [n, d, d]
lj_nodes = vmap(vmap(lj, in_dims=(0, None, None, None)), in_dims=dims)   # x [n, Q, d] -> [n, Q]

@torch.no_grad()
def solve_mode(u, y, la, b, tol=1e-10, maxit=50):        # batched Newton (log joint is concave here)
    for _ in range(maxit):
        step = torch.linalg.solve(H_u(u, y, la, b), g_u(u, y, la, b).unsqueeze(-1)).squeeze(-1)
        u = u - step
        if step.abs().max() < tol: break
    return u

def nll(la, b, y, u_hat):
    # one Newton step in the graph from the converged mode: exact first derivatives of the mode (implicit function theorem)
    u = u_hat - torch.linalg.solve(H_u(u_hat, y, la, b), g_u(u_hat, y, la, b).unsqueeze(-1)).squeeze(-1)
    L = torch.linalg.cholesky(-H_u(u, y, la, b))
    x = u.unsqueeze(1) + torch.linalg.solve_triangular(L.mT, z.expand(u.shape[0], -1, -1), upper=True).mT
    return -(torch.logsumexp(lj_nodes(x, y, la, b) + logw, 1) - L.diagonal(dim1=1, dim2=2).log().sum(1)).sum()

state = {"u": torch.zeros(N, 1), "n": 0}
def f_and_g(la, b):
    la = la.detach().requires_grad_(); b = b.detach().requires_grad_()
    state["u"] = solve_mode(state["u"], y, la.detach(), b.detach())
    f = nll(la, b, y, state["u"]); gla, gb = torch.autograd.grad(f, (la, b)); state["n"] += 1
    return f.detach(), gla, gb

# 1. agreement with lumos at lumos' optimum
ref = np.loadtxt(f"lumos_opt_{N}.txt"); f_l = ref[0]; x_l = torch.tensor(ref[1:])
f, gla, gb = f_and_g(x_l[:J], x_l[J:])
print(f"N={N} threads={thr} value at lumos optimum: torch={f.item():.10f} lumos={f_l:.10f} diff={f.item()-f_l:.3e} max|grad|={max(gla.abs().max().item(), gb.abs().max().item()):.3e}")
# 2. time per evaluation (value + gradient), warm mode
t0 = time.perf_counter()
for _ in range(5): f_and_g(x_l[:J] + 0.01, x_l[J:] - 0.01); f_and_g(x_l[:J], x_l[J:])
print(f"  time per value+gradient: {(time.perf_counter()-t0)/10:.4f} s")
# 3. whole fit from zeros with scipy L-BFGS-B (same optimiser family as optim(method = 'L-BFGS-B'))
from scipy.optimize import minimize
state = {"u": torch.zeros(N, 1), "n": 0}
def fg(x):
    x = torch.tensor(x); f, gla, gb = f_and_g(x[:J], x[J:]); return f.item(), torch.cat([gla, gb]).numpy()
t0 = time.perf_counter(); r = minimize(fg, np.zeros(2 * J), jac=True, method="L-BFGS-B", options={"maxiter": 500}); t1 = time.perf_counter() - t0
print(f"  fit: value={r.fun:.10f} evals={r.nfev} elapsed={t1:.2f} s  diff to lumos={r.fun-f_l:.3e} max|par diff|={np.abs(r.x-ref[1:]).max():.2e}")
# 4. Hessian of the marginal (observed information) by torch.func, SE
if N <= 2000 or thr > 1:
    t0 = time.perf_counter()
    xs = torch.tensor(r.x); u_hat = solve_mode(state["u"], y, xs[:J], xs[J:])
    Hm = torch.autograd.functional.hessian(lambda x: nll(x[:J], x[J:], y, u_hat), xs)
    # note: differentiating twice through ONE Newton step gives the gradient exactly but not the Hessian; use 2 steps
    def nll2(x):
        la, b = x[:J], x[J:]
        u1 = u_hat - torch.linalg.solve(H_u(u_hat, y, la, b), g_u(u_hat, y, la, b).unsqueeze(-1)).squeeze(-1)
        return nll(la, b, y, u1)
    H2 = torch.autograd.functional.hessian(nll2, xs)
    se = torch.linalg.inv(H2).diagonal().sqrt(); se_l = np.loadtxt(f"lumos_se_{N}.txt")
    print(f"  SE (2 Newton steps in graph): {se[:3].tolist()}  elapsed={time.perf_counter()-t0:.2f} s  max rel diff to lumos SE={np.abs(se.numpy()/se_l-1).max():.2e}; 1-step Hessian max rel diff={(Hm-H2).abs().max().item()/H2.abs().max().item():.2e}")
