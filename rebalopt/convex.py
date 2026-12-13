"""Solvers for the convex rebalancing problem (P1).

* solve_cvxpy  : modelling layer + interior point (Clarabel), ADMM (OSQP) or SCS
* solve_slsqp  : general-purpose SQP baseline (scipy) on a smooth split reformulation
* fista        : our own accelerated proximal-gradient method with an exact prox
"""
import time
import numpy as np
import cvxpy as cp
from scipy.optimize import minimize


# ----------------------------------------------------------------------------
# CVXPY-based solvers
# ----------------------------------------------------------------------------
SOLVER_OPTS = {
    "CLARABEL": dict(tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9),
    "OSQP": dict(eps_abs=1e-6, eps_rel=1e-6, max_iter=200000, polish=True),
    "SCS": dict(eps_abs=1e-6, eps_rel=1e-6, max_iters=200000),
}


def build_cvxpy(P, mask=None):
    """Return (problem, w) for P1. If mask is given, only masked assets may trade."""
    n = P.n
    w = cp.Variable(n)
    b = cp.Variable(n, nonneg=True)   # buys
    s = cp.Variable(n, nonneg=True)   # sells
    L = np.linalg.cholesky(P.Sigma + 1e-12 * np.eye(n))
    risk = 0.5 * P.gamma * cp.sum_squares(L.T @ w)
    obj = risk - P.mu @ w + P.c @ (b + s)
    cons = [w == P.w0 + b - s, cp.sum(w) == 1, w >= P.lo, w <= P.hi]
    if mask is not None:
        cons += [b[~mask] == 0, s[~mask] == 0]
    return cp.Problem(cp.Minimize(obj), cons), w


def solve_cvxpy(P, solver="CLARABEL", **kw):
    prob, w = build_cvxpy(P)
    opts = dict(SOLVER_OPTS.get(solver, {}))
    opts.update(kw)
    t0 = time.perf_counter()
    prob.solve(solver=solver, **opts)
    wall = time.perf_counter() - t0
    st = prob.solver_stats
    return dict(w=np.asarray(w.value).ravel(), status=prob.status,
                time=st.solve_time if st.solve_time is not None else wall,
                wall=wall, iters=st.num_iters)


# ----------------------------------------------------------------------------
# SLSQP baseline (smooth split formulation x = [w, b, s])
# ----------------------------------------------------------------------------
def solve_slsqp(P, maxiter=500, ftol=1e-12):
    n = P.n
    S, mu, c, g = P.Sigma, P.mu, P.c, P.gamma

    def f(x):
        w, b, s = x[:n], x[n:2 * n], x[2 * n:]
        return 0.5 * g * w @ S @ w - mu @ w + c @ (b + s)

    def jac(x):
        w = x[:n]
        return np.concatenate([g * S @ w - mu, c, c])

    A = np.hstack([np.eye(n), -np.eye(n), np.eye(n)])
    cons = [dict(type="eq", fun=lambda x: A @ x - P.w0, jac=lambda x: A),
            dict(type="eq", fun=lambda x: np.array([x[:n].sum() - 1.0]),
                 jac=lambda x: np.concatenate([np.ones(n), np.zeros(2 * n)])[None, :])]
    bounds = list(zip(P.lo, P.hi)) + [(0, None)] * (2 * n)
    x0 = np.concatenate([P.w0, np.zeros(2 * n)])
    t0 = time.perf_counter()
    r = minimize(f, x0, jac=jac, bounds=bounds, constraints=cons, method="SLSQP",
                 options=dict(maxiter=maxiter, ftol=ftol))
    wall = time.perf_counter() - t0
    return dict(w=r.x[:n], status="optimal" if r.success else r.message,
                time=wall, wall=wall, iters=r.nit)


# ----------------------------------------------------------------------------
# FISTA with an exact proximal operator
# ----------------------------------------------------------------------------
def prox_tc_simplex(v, t, c, w0, lo, hi, budget=1.0):
    """argmin_w 1/(2t)||w-v||^2 + sum c_i|w_i-w0_i|  s.t. 1'w=budget, lo<=w<=hi.

    For a fixed multiplier nu of the budget constraint the problem is separable:
        w_i(nu) = clip(w0_i + soft(v_i - t*nu - w0_i, t*c_i), lo_i, hi_i),
    and h(nu) = sum_i w_i(nu) is non-increasing and piecewise linear in nu
    (Proposition 1 in the paper). The root of h(nu) = budget is found exactly by
    binary search over the 4n sorted breakpoints plus linear interpolation: O(n log n).
    """
    tc = t * c

    def w_of(nu):
        z = v - t * nu - w0
        return np.clip(w0 + np.sign(z) * np.maximum(np.abs(z) - tc, 0.0), lo, hi)

    # sum_i w_i(nu) is piecewise linear. Each w_i has at most 4 kinks: the two
    # soft-threshold switches and the points where the clip at lo_i / hi_i becomes
    # active. If w0_i lies outside [lo_i, hi_i] (price drift above the cap) a clip can
    # activate on either branch of the soft-threshold, so we include both candidates
    # (6n points, a superset of the true kinks). Binary search over the sorted points,
    # then interpolate exactly on one linear segment.
    d = v - w0
    bp = np.concatenate([(d - tc) / t, (d + tc) / t,
                         (d - tc - (hi - w0)) / t, (d + tc - (hi - w0)) / t,
                         (d - tc - (lo - w0)) / t, (d + tc - (lo - w0)) / t])
    bp = np.sort(bp)
    g = lambda nu: w_of(nu).sum() - budget
    a, b = 0, len(bp) - 1
    if g(bp[a]) <= 0:
        return w_of(bp[a])
    if g(bp[b]) >= 0:
        return w_of(bp[b])
    while b - a > 1:
        m = (a + b) // 2
        if g(bp[m]) > 0:
            a = m
        else:
            b = m
    na, nb = bp[a], bp[b]
    ga, gb = g(na), g(nb)
    nu = na if ga == gb else na + ga * (nb - na) / (ga - gb)
    w = w_of(nu)
    # tiny correction of the residual on a free coordinate (keeps feasibility exact)
    r = budget - w.sum()
    free = np.where((w > lo + 1e-12) & (w < hi - 1e-12))[0]
    if len(free):
        w[free[0]] += r
    return w


def lipschitz(P, iters=100, seed=0):
    x = np.random.default_rng(seed).standard_normal(P.n)
    for _ in range(iters):
        x = P.Sigma @ x
        x /= np.linalg.norm(x)
    return P.gamma * float(x @ P.Sigma @ x) * 1.01


def fista(P, w_init=None, tol=1e-10, max_iter=20000, restart=True, accel=True,
          history=False, L=None):
    """Accelerated proximal gradient (FISTA) with optional adaptive restart.

    The smooth part is 0.5*gamma*w'Sw - mu'w; the nonsmooth part (transaction cost
    + feasible set indicator) is handled exactly by prox_tc_simplex.
    """
    t0 = time.perf_counter()
    L = lipschitz(P) if L is None else L
    step = 1.0 / L
    x = P.w0.copy() if w_init is None else w_init.copy()
    x = prox_tc_simplex(x, step, P.c * 0, P.w0, P.lo, P.hi, P.budget) if abs(x.sum() - P.budget) > 1e-9 else x
    y, th = x.copy(), 1.0
    hist = []
    k = 0
    for k in range(1, max_iter + 1):
        x_new = prox_tc_simplex(y - step * P.grad(y), step, P.c, P.w0, P.lo, P.hi, P.budget)
        if history:
            hist.append(P.smooth(x_new) + P.tcost(x_new))
        if accel:
            th_new = 0.5 * (1 + np.sqrt(1 + 4 * th * th))
            # gradient-based adaptive restart (O'Donoghue & Candes, 2015)
            if restart and (y - x_new) @ (x_new - x) > 0:
                th_new, y = 1.0, x_new.copy()
            else:
                y = x_new + ((th - 1) / th_new) * (x_new - x)
            th = th_new
        else:
            y = x_new
        dx = np.max(np.abs(x_new - x))
        x = x_new
        if dx < tol:
            break
    wall = time.perf_counter() - t0
    out = dict(w=x, status="optimal" if k < max_iter else "max_iter", time=wall, wall=wall, iters=k)
    if history:
        out["hist"] = np.array(hist)
    return out
