"""Solvers for the mixed-integer rebalancing problem (P2).

P2 = P1 + at most K traded assets + fixed cost per trade + minimum trade size.

* solve_miqp     : exact branch-and-bound (SCIP) on a big-M MIQP formulation
* rrls           : relax -> round -> local search heuristic (ours)
* genetic        : genetic algorithm over trade supports (ours)

Both heuristics share `SupportEvaluator`, which, for a given support S (set of assets
allowed to trade), solves the restricted convex problem with FISTA and repairs
trades that violate the minimum trade size.
"""
import time
import numpy as np
import cvxpy as cp
from .convex import fista, lipschitz


# ----------------------------------------------------------------------------
# Exact MIQP via SCIP
# ----------------------------------------------------------------------------
def solve_miqp(P, time_limit=60.0, gap=1e-4, verbose=False):
    """Big-M MIQP, built directly in PySCIPOpt.

    The risk term is written with a factor y = L'w and an epigraph variable
    tau >= ||y||^2, which SCIP treats as a convex quadratic constraint.
    """
    from pyscipopt import Model, quicksum
    n = P.n
    m = Model()
    m.hideOutput(not verbose)
    m.setParam("limits/time", time_limit)
    m.setParam("limits/gap", gap)
    Mb = np.maximum(P.hi - P.w0, 0.0)
    Ms = np.maximum(P.w0 - P.lo, 0.0)
    L = np.linalg.cholesky(P.Sigma + 1e-12 * np.eye(n))
    w = [m.addVar(lb=P.lo[i], ub=P.hi[i]) for i in range(n)]
    b = [m.addVar(lb=0, ub=Mb[i]) for i in range(n)]
    s = [m.addVar(lb=0, ub=Ms[i]) for i in range(n)]
    zb = [m.addVar(vtype="B") for _ in range(n)]
    zs = [m.addVar(vtype="B") for _ in range(n)]
    y = [m.addVar(lb=None) for _ in range(n)]
    tau = m.addVar(lb=0)
    for i in range(n):
        m.addCons(w[i] == P.w0[i] + b[i] - s[i])
        m.addCons(b[i] <= Mb[i] * zb[i])
        m.addCons(s[i] <= Ms[i] * zs[i])
        m.addCons(zb[i] + zs[i] <= 1)
        if P.lmin > 0:
            m.addCons(b[i] >= P.lmin * zb[i])
            m.addCons(s[i] >= P.lmin * zs[i])
        m.addCons(y[i] == quicksum(L[j, i] * w[j] for j in range(i, n) if L[j, i] != 0))
    m.addCons(quicksum(w) == 1)
    m.addCons(quicksum(yi * yi for yi in y) <= tau)
    if P.K is not None:
        m.addCons(quicksum(zb) + quicksum(zs) <= P.K)
    m.setObjective(0.5 * P.gamma * tau - quicksum(P.mu[i] * w[i] for i in range(n))
                   + quicksum(P.c[i] * (b[i] + s[i]) for i in range(n))
                   + P.fixed * (quicksum(zb) + quicksum(zs)), "minimize")
    t0 = time.perf_counter()
    m.optimize()
    wall = time.perf_counter() - t0
    from . import perspective
    if perspective.KEEP_MODELS:         # see perspective._KEEP
        perspective._KEEP.append(m)
    status = m.getStatus()
    wv = None
    if m.getNSols() > 0:
        sol = m.getBestSol()
        wv = np.array([sol[v] for v in w])
    return dict(w=wv, status=status, time=wall, wall=wall, gap=float(m.getGap()),
                bound=float(m.getDualbound()), nodes=int(m.getNNodes()))


# ----------------------------------------------------------------------------
# Restricted convex subproblem shared by the heuristics
# ----------------------------------------------------------------------------
class SupportEvaluator:
    def __init__(self, P, tol=1e-6, fista_tol=1e-9):
        self.P, self.tol, self.ftol = P, tol, fista_tol
        self.L = lipschitz(P)
        self.cache = {}
        self.n_solves = 0
        self.warm = None          # incumbent weights used to warm-start FISTA
        # assets whose current weight violates a bound must be traded
        self.forced = frozenset(np.where((P.w0 > P.hi + 1e-12) | (P.w0 < P.lo - 1e-12))[0])

    def _solve(self, S, lo=None, hi=None):
        """Solve P1 with only assets in S free (bounds lo/hi); others stay at w0.

        The problem is reduced to |S| variables: the fixed assets enter the linear
        term (mu_S - gamma*Sigma_{S,F} w0_F) and the budget (1 - 1'w0_F).
        """
        P = self.P
        lo = P.lo if lo is None else lo
        hi = P.hi if hi is None else hi
        w = P.w0.copy()
        idx = np.array(sorted(S), int)
        if len(idx) < 2:
            return w
        F = np.setdiff1d(np.arange(P.n), idx)
        budget = 1.0 - P.w0[F].sum()
        if not (lo[idx].sum() - 1e-12 <= budget <= hi[idx].sum() + 1e-12):
            return w                                  # infeasible support -> flagged later
        SS = P.Sigma[np.ix_(idx, idx)]
        mu_r = P.mu[idx] - P.gamma * P.Sigma[np.ix_(idx, F)] @ P.w0[F]
        Q = type(P)(mu=mu_r, Sigma=SS, w0=P.w0[idx], gamma=P.gamma, c=P.c[idx],
                    lo=lo[idx], hi=hi[idx], budget=budget)
        self.n_solves += 1
        Lr = P.gamma * np.linalg.eigvalsh(SS)[-1] * 1.01
        w_init = None
        if self.warm is not None:
            w_init = np.clip(self.warm[idx], lo[idx], hi[idx])
        w[idx] = fista(Q, tol=self.ftol, L=Lr, w_init=w_init)["w"]
        return w

    def _value(self, w):
        P = self.P
        if P.violation(w, tol=self.tol, mixed=True) > 1e-6:
            return np.inf
        return P.objective(w, tol=self.tol)

    def __call__(self, S):
        """Evaluate support S. Returns (objective, w, effective support).

        Trades below the minimum size are repaired greedily: the smallest offending
        trade is either dropped (asset leaves S) or clamped to |t_i| >= lmin with its
        current sign, whichever gives the lower objective.
        """
        S = frozenset(S) | self.forced
        if S in self.cache:
            return self.cache[S]
        P, key = self.P, S
        lo, hi = P.lo.copy(), P.hi.copy()
        w = self._solve(S, lo, hi)
        for _ in range(2 * P.n):
            t = w - P.w0
            small = [i for i in S if self.tol < abs(t[i]) < P.lmin - 1e-9]
            if not small:
                break
            i = min(small, key=lambda j: abs(t[j]))
            # option A: clamp to the minimum trade size, keeping the sign
            loA, hiA = lo.copy(), hi.copy()
            if t[i] > 0:
                loA[i] = max(loA[i], P.w0[i] + P.lmin)
            else:
                hiA[i] = min(hiA[i], P.w0[i] - P.lmin)
            wA = self._solve(S, loA, hiA) if loA[i] <= hiA[i] else None
            vA = self._value_relaxed(wA, S)
            # option B: drop the asset (not allowed for forced assets)
            vB, wB = np.inf, None
            if i not in self.forced:
                wB = self._solve(S - {i}, lo, hi)
                vB = self._value_relaxed(wB, S - {i})
            if vA <= vB:
                lo, hi, w = loA, hiA, wA
            else:
                S, w = S - {i}, wB
            if w is None:
                break
        if w is None:
            w = P.w0.copy()
        val = self._value(w)
        res = (val, w, frozenset(i for i in S if abs(w[i] - P.w0[i]) > self.tol))
        self.cache[key] = res
        return res

    def _value_relaxed(self, w, S):
        """Objective ignoring min-size violations (used to compare repair options)."""
        if w is None:
            return np.inf
        P = self.P
        if P.violation(w, tol=self.tol) > 1e-6:
            return np.inf
        return P.objective(w, tol=self.tol)


# ----------------------------------------------------------------------------
# Heuristic 1: relax - round - local search
# ----------------------------------------------------------------------------
def rrls(P, max_evals=3000, local_search=True, reweight_iters=4, n_cand=10):
    t0 = time.perf_counter()
    ev = SupportEvaluator(P)
    K = P.K if P.K is not None else P.n
    # 1) convex relaxation with reweighted-l1 surrogate of the fixed cost:
    #    f*1[t_i != 0]  ~  f*|t_i| / (|t_i^prev| + eps)
    eps = max(P.lmin, 1e-3)
    c_eff, w_rel = P.c.copy(), None
    cands = []
    for it in range(reweight_iters):
        w_rel = fista(P.copy(c=c_eff), L=ev.L, tol=1e-9, w_init=w_rel)["w"]
        trade = np.abs(w_rel - P.w0)
        order = [i for i in np.argsort(-trade) if trade[i] > ev.tol and i not in ev.forced]
        cands.append(frozenset(ev.forced) | frozenset(order[:max(K - len(ev.forced), 0)]))
        c_eff = P.c + max(P.fixed, 1e-5) / (trade + eps)
    # 2) round: K largest relaxed trades of every reweighting pass, keep the best
    best_val, best_w, best_S = min((ev(S) for S in set(cands)), key=lambda r: r[0])
    ev.warm = best_w
    # 3) local search: drop / add / swap moves (first improvement)
    evals = len(set(cands))
    improved = local_search
    while improved and evals < max_evals:
        improved = False
        S = set(best_S)
        # rank outside assets by their optimality-condition violation
        # first-order gain of opening a trade in j: (KKT violation) x (room to move)
        g = P.grad(best_w)
        inter = [i for i in S if P.lo[i] + 1e-6 < best_w[i] < P.hi[i] - 1e-6]
        nu = np.median(g[inter]) if inter else (np.median(g[list(S)]) if S else np.median(g))
        buy = np.maximum(nu - g - P.c, 0) * np.maximum(P.hi - best_w, 0)
        sell = np.maximum(g - nu - P.c, 0) * np.maximum(best_w - P.lo, 0)
        score = buy + sell
        out = [j for j in np.argsort(-score) if j not in S]
        moves = []
        if len(S) <= K - 2:     # open a buy/sell pair (needed when S is (nearly) empty)
            tb = [j for j in np.argsort(-buy) if j not in S][:5]
            ts = [j for j in np.argsort(-sell) if j not in S][:5]
            moves += [S | {a, b} for a in tb for b in ts if a != b]
        moves += [S - {i} for i in S]
        if len(S) < K:
            moves += [S | {j} for j in out[:n_cand]]
        moves += [(S - {i}) | {j} for i in S for j in out[:n_cand]]
        # if the short candidate list is exhausted, scan the full swap neighbourhood
        moves += [(S - {i}) | {j} for j in out[n_cand:] for i in S]
        if len(S) < K:
            moves += [S | {j} for j in out[n_cand:]]
        for Snew in moves:
            val, w, Se = ev(Snew)
            evals += 1
            if val < best_val - 1e-10:
                best_val, best_w, best_S, improved = val, w, Se, True
                ev.warm = best_w
                break
            if evals >= max_evals:
                break
    return dict(w=best_w, obj=best_val, time=time.perf_counter() - t0,
                n_solves=ev.n_solves, support=sorted(best_S))


# ----------------------------------------------------------------------------
# Heuristic 2: genetic algorithm over supports
# ----------------------------------------------------------------------------
def genetic(P, pop=30, gens=40, pmut=0.3, elite=2, seed=0):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    ev = SupportEvaluator(P)
    n = P.n
    K = P.K if P.K is not None else n

    def repair(mask):
        on = np.flatnonzero(mask)
        if len(on) > K:
            mask[:] = False
            mask[rng.choice(on, K, replace=False)] = True
        return mask

    def rand_ind():
        m = np.zeros(n, bool)
        m[rng.choice(n, rng.integers(1, K + 1), replace=False)] = True
        return m

    def fit(mask):
        return ev(set(np.flatnonzero(mask)))

    P_ = [rand_ind() for _ in range(pop)]
    F = [fit(m)[0] for m in P_]
    history = [min(F)]
    for g in range(gens):
        order = np.argsort(F)
        new = [P_[i].copy() for i in order[:elite]]
        while len(new) < pop:
            # binary tournament selection
            a, b = rng.integers(pop, size=2), rng.integers(pop, size=2)
            pa = P_[a[np.argmin([F[i] for i in a])]]
            pb = P_[b[np.argmin([F[i] for i in b])]]
            child = np.where(rng.random(n) < 0.5, pa, pb)          # uniform crossover
            if rng.random() < pmut:                                # swap / flip mutation
                on, off = np.flatnonzero(child), np.flatnonzero(~child)
                if len(on) and len(off) and rng.random() < 0.5:
                    child[rng.choice(on)] = False
                    child[rng.choice(off)] = True
                else:
                    child[rng.integers(n)] ^= True
            new.append(repair(child))
        P_ = new
        F = [fit(m)[0] for m in P_]
        history.append(min(F))
    i = int(np.argmin(F))
    val, w, S = fit(P_[i])
    return dict(w=w, obj=val, time=time.perf_counter() - t0, n_solves=ev.n_solves,
                support=sorted(S), history=np.array(history))
