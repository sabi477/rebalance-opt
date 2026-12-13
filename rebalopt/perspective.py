"""Perspective reformulation of P2 and relaxation bounds.

Split Sigma = diag(d) + R with d >= 0 and R PSD. With w = w0 + t,
    w' Sigma w = w' R w + sum_i d_i (w0_i^2 + 2 w0_i t_i + t_i^2).
Because t_i = 0 whenever asset i is not traded (z_i = 0), the term t_i^2 can be
replaced by a variable p_i with the perspective constraint
    t_i^2 <= p_i z_i,   p_i >= 0,
which is a rotated second-order cone. It is exact for binary z_i and much tighter
than the big-M model when z_i is relaxed to [0, 1] (Frangioni and Gentile 2006;
Akturk, Atamturk and Gurel 2009). The larger d, the tighter the relaxation.

Choices of d:
  'factor' : the idiosyncratic variances of a factor model (P.Dfac), if available
  'sdp'    : maximise sum(d) s.t. Sigma - diag(d) PSD (Zheng, Sun and Li 2014)
  'eig'    : d_i = lambda_min(Sigma) for all i (Frangioni and Gentile 2006)
"""
import time
import numpy as np
import cvxpy as cp

# SCIP models are kept alive here: PySCIPOpt can abort while freeing a large model
# (glibc heap error) after it has been solved; the experiment runs each solve in a
# child process that exits without freeing them.
_KEEP = []
KEEP_MODELS = False          # set True by experiments/e6_perspective.py


def diag_split(P, method="auto"):
    """Return d (n,) and a factor G with R = Sigma - diag(d) = G G'."""
    S = P.Sigma
    if method == "auto":
        method = "factor" if P.Dfac is not None else "sdp"
    if method == "factor":
        d = np.asarray(P.Dfac, float).copy()
    elif method == "eig":
        d = np.full(P.n, max(np.linalg.eigvalsh(S)[0], 0.0))
    elif method == "sdp":
        dv = cp.Variable(P.n, nonneg=True)
        cp.Problem(cp.Maximize(cp.sum(dv)), [S - cp.diag(dv) >> 0]).solve(solver="CLARABEL")
        d = np.maximum(dv.value, 0.0)
    else:
        raise ValueError(method)
    lam, V = np.linalg.eigh(S - np.diag(d))
    if method != "factor":                          # solver accuracy: shift d so that R is PSD
        d = np.maximum(d - max(0.0, -lam[0]) - 1e-12, 0.0)
        lam, V = np.linalg.eigh(S - np.diag(d))
    # keep the numerically non-zero part of R (rank k for a k-factor model)
    keep = lam > 1e-10 * lam.max()
    G = V[:, keep] * np.sqrt(lam[keep])
    return d, G


def relaxation_bound(P, formulation="bigm", d=None, G=None):
    """Lower bound on P2 from the continuous relaxation (binaries in [0, 1])."""
    n = P.n
    Mb = np.maximum(P.hi - P.w0, 0.0)
    Ms = np.maximum(P.w0 - P.lo, 0.0)
    b, s = cp.Variable(n, nonneg=True), cp.Variable(n, nonneg=True)
    zb, zs = cp.Variable(n), cp.Variable(n)
    w = P.w0 + b - s
    t = b - s
    cons = [cp.sum(w) == 1, w >= P.lo, w <= P.hi, b <= cp.multiply(Mb, zb), s <= cp.multiply(Ms, zs),
            zb >= 0, zs >= 0, zb + zs <= 1]
    if P.lmin > 0:
        cons += [b >= P.lmin * zb, s >= P.lmin * zs]
    if P.K is not None:
        cons += [cp.sum(zb + zs) <= P.K]
    lin = -P.mu @ w + P.c @ (b + s) + P.fixed * cp.sum(zb + zs)
    if formulation == "bigm":
        risk = cp.quad_form(w, cp.psd_wrap(P.Sigma))
    else:
        if d is None:
            d, G = diag_split(P)
        p = cp.Variable(n, nonneg=True)
        z = zb + zs
        cons += [cp.SOC(p + z, cp.vstack([2 * t, p - z]), axis=0)]      # t_i^2 <= p_i z_i
        risk = cp.sum_squares(G.T @ w) + d @ (P.w0 ** 2) + 2 * (d * P.w0) @ t + d @ p
    pr = cp.Problem(cp.Minimize(0.5 * P.gamma * risk + lin), cons)
    t0 = time.perf_counter()
    pr.solve(solver="CLARABEL")
    return dict(bound=pr.value, status=pr.status, time=time.perf_counter() - t0)


def solve_miqp_persp(P, time_limit=60.0, gap=1e-4, d=None, G=None, warm=None, persp=True, verbose=False):
    """Exact P2 by SCIP on the split formulation Sigma = diag(d) + G G'.

    persp=True : perspective constraints t_i^2 <= p_i z_i (tight relaxation)
    persp=False: plain t_i^2 <= p_i (same split, big-M only; isolates the perspective effect)
    warm       : optional warm-start weights (e.g. the RRLS solution)
    """
    from pyscipopt import Model, quicksum
    n = P.n
    if d is None:
        d, G = diag_split(P)
    m = Model()
    m.hideOutput(not verbose)
    m.setParam("limits/time", time_limit)
    m.setParam("limits/gap", gap)
    Mb = np.maximum(P.hi - P.w0, 0.0)
    Ms = np.maximum(P.w0 - P.lo, 0.0)
    r = G.shape[1]
    w = [m.addVar(lb=P.lo[i], ub=P.hi[i]) for i in range(n)]
    b = [m.addVar(lb=0, ub=Mb[i]) for i in range(n)]
    s = [m.addVar(lb=0, ub=Ms[i]) for i in range(n)]
    zb = [m.addVar(vtype="B") for _ in range(n)]
    zs = [m.addVar(vtype="B") for _ in range(n)]
    p = [m.addVar(lb=0) for _ in range(n)]
    y = [m.addVar(lb=None) for _ in range(r)]
    tau = m.addVar(lb=0)
    for i in range(n):
        m.addCons(w[i] == P.w0[i] + b[i] - s[i])
        m.addCons(b[i] <= Mb[i] * zb[i])
        m.addCons(s[i] <= Ms[i] * zs[i])
        m.addCons(zb[i] + zs[i] <= 1)
        if P.lmin > 0:
            m.addCons(b[i] >= P.lmin * zb[i])
            m.addCons(s[i] >= P.lmin * zs[i])
        # perspective: (b_i - s_i)^2 <= p_i (zb_i + zs_i)
        if persp:
            m.addCons((b[i] - s[i]) * (b[i] - s[i]) <= p[i] * (zb[i] + zs[i]))
        else:
            m.addCons((b[i] - s[i]) * (b[i] - s[i]) <= p[i])
    for k in range(r):
        m.addCons(y[k] == quicksum(G[i, k] * w[i] for i in range(n)))
    m.addCons(quicksum(w) == 1)
    m.addCons(quicksum(yk * yk for yk in y) <= tau)
    if P.K is not None:
        m.addCons(quicksum(zb) + quicksum(zs) <= P.K)
    const = float(d @ (P.w0 ** 2))
    m.setObjective(0.5 * P.gamma * (tau + const + quicksum(2 * d[i] * P.w0[i] * (b[i] - s[i]) + d[i] * p[i]
                                                         for i in range(n)))
                   - quicksum(P.mu[i] * w[i] for i in range(n))
                   + quicksum(P.c[i] * (b[i] + s[i]) for i in range(n))
                   + P.fixed * (quicksum(zb) + quicksum(zs)), "minimize")
    if warm is not None:
        t = warm - P.w0
        sol = m.createSol()
        yv = G.T @ warm
        for i in range(n):
            m.setSolVal(sol, w[i], warm[i])
            m.setSolVal(sol, b[i], max(t[i], 0)); m.setSolVal(sol, s[i], max(-t[i], 0))
            m.setSolVal(sol, zb[i], float(t[i] > 1e-9)); m.setSolVal(sol, zs[i], float(t[i] < -1e-9))
            m.setSolVal(sol, p[i], t[i] ** 2)
        for k in range(r):
            m.setSolVal(sol, y[k], yv[k])
        m.setSolVal(sol, tau, float(yv @ yv))
        m.addSol(sol, free=False)          # free=True can double-free in PySCIPOpt
    t0 = time.perf_counter()
    m.optimize()
    wall = time.perf_counter() - t0
    if KEEP_MODELS:
        _KEEP.append(m)
    wv = None
    if m.getNSols() > 0:
        sol = m.getBestSol()
        wv = np.array([sol[v] for v in w])
    return dict(w=wv, status=m.getStatus(), time=wall, gap=float(m.getGap()),
                bound=float(m.getDualbound()), nodes=int(m.getNNodes()))
