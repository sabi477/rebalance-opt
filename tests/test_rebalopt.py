"""Correctness checks for the solvers (run: python3 -m pytest tests/ or python3 tests/test_rebalopt.py).

1. The O(n log n) prox (Proposition 1) equals the prox computed by a generic QP solver.
2. FISTA reaches the same optimum of P1 as the interior-point solver.
3. For small P2 instances, SCIP's optimum equals exhaustive enumeration of supports and trade signs.
4. The perspective model P2p has the same optimum as P2, and its root bound is never weaker.
"""
import itertools, os, sys
import numpy as np
import cvxpy as cp
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rebalopt.convex import prox_tc_simplex, fista, solve_cvxpy
from rebalopt.data import synthetic
from rebalopt.mip import solve_miqp
from rebalopt.perspective import diag_split, relaxation_bound, solve_miqp_persp


def prox_reference(v, t, c, w0, lo, hi):
    w = cp.Variable(len(v))
    obj = cp.sum_squares(w - v) / (2 * t) + c @ cp.abs(w - w0)
    cp.Problem(cp.Minimize(obj), [cp.sum(w) == 1, w >= lo, w <= hi]).solve(
        solver="CLARABEL", tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
    return w.value


def test_prox_matches_qp_solver():
    rng = np.random.default_rng(0)
    worst = 0.0
    for trial in range(200):
        n = int(rng.integers(2, 60))
        w0 = rng.dirichlet(np.ones(n))
        hi = np.full(n, max(1.5 / n, rng.uniform(0.05, 1.0)))
        lo = np.zeros(n)
        v = w0 + rng.normal(0, rng.choice([1e-3, 1e-2, 1e-1]), n)
        c = rng.uniform(0, 0.01, n) * rng.choice([0.0, 1.0, 10.0])
        t = float(rng.choice([1e-2, 1e-1, 1.0]))
        w = prox_tc_simplex(v, t, c, w0, lo, hi)
        assert abs(w.sum() - 1) < 1e-12 and np.all(w >= lo - 1e-12) and np.all(w <= hi + 1e-12)
        worst = max(worst, np.max(np.abs(w - prox_reference(v, t, c, w0, lo, hi))))
    assert worst < 1e-6, worst
    print(f"prox: 200 random cases, max |w - w_ref| = {worst:.1e}")


def test_fista_matches_interior_point():
    for n, seed in [(20, 0), (100, 1), (300, 2)]:
        P = synthetic(n, seed=seed)
        F = lambda w: P.smooth(w) + P.tcost(w)
        fa, fb = F(fista(P)["w"]), F(solve_cvxpy(P, "CLARABEL")["w"])
        assert abs(fa - fb) <= 1e-7 * abs(fb), (n, fa, fb)
    print("FISTA vs Clarabel: same objective to 1e-7 (relative) for n = 20, 100, 300")


def exact_by_enumeration(P):
    """Solve P2 exactly: one convex QP per support S (|S| <= K) and trade-sign pattern."""
    best = np.inf
    for k in range(P.K + 1):
        for S in itertools.combinations(range(P.n), k):
            for signs in itertools.product([1, -1], repeat=k):
                w = cp.Variable(P.n)
                t = w - P.w0
                cons = [cp.sum(w) == 1, w >= P.lo, w <= P.hi]
                cons += [t[j] == 0 for j in range(P.n) if j not in S]
                cons += [sg * t[j] >= P.lmin for j, sg in zip(S, signs)]
                obj = 0.5 * P.gamma * cp.quad_form(w, cp.psd_wrap(P.Sigma)) - P.mu @ w \
                    + cp.sum([P.c[j] * sg * t[j] for j, sg in zip(S, signs)]) + P.fixed * k
                pr = cp.Problem(cp.Minimize(obj), cons)
                pr.solve(solver="CLARABEL")
                if pr.status == "optimal":
                    best = min(best, pr.value)
    return best


def test_scip_matches_enumeration():
    gaps = []
    for seed in range(3):
        P = synthetic(8, seed=seed, K=2, fixed=1e-4, lmin=0.01)
        best = exact_by_enumeration(P)
        r = solve_miqp(P, gap=1e-9)
        val = P.objective(r["w"], tol=1e-6)
        # SCIP accepts the convex quadratic (risk) constraint to its feasibility
        # tolerance (1e-6), so its solution can be ~0.01 bp off; the paper counts
        # gaps below 0.1 bp (1e-5) as the same solution.
        assert abs(val - best) <= 1e-5, (seed, val, best)
        gaps.append(abs(val - best) * 1e4)
    print(f"SCIP vs exhaustive enumeration (n = 8, K = 2, 3 instances): max gap {max(gaps):.3f} bp")


def test_perspective_equivalent_and_tighter():
    for seed in range(3):
        for method, P in [("factor", synthetic(30, seed=seed, K=4, fixed=1e-4, lmin=0.01)),
                          ("sdp", synthetic(30, seed=seed, K=4, fixed=1e-4, lmin=0.01)),
                          ("eig", synthetic(30, seed=seed, K=4, fixed=1e-4, lmin=0.01))]:
            d, G = diag_split(P, method)
            assert np.abs(P.Sigma - np.diag(d) - G @ G.T).max() < 1e-10
            a = P.objective(solve_miqp(P, gap=1e-7)["w"], tol=1e-6)
            b = P.objective(solve_miqp_persp(P, gap=1e-7, d=d, G=G)["w"], tol=1e-6)
            assert abs(a - b) <= 1e-5, (seed, method, a, b)
            lb_m = relaxation_bound(P, "bigm")["bound"]
            lb_p = relaxation_bound(P, "persp", d, G)["bound"]
            assert lb_m <= lb_p + 1e-8 and lb_p <= min(a, b) + 1e-7, (seed, method, lb_m, lb_p, a)
    print("perspective: same optimum as big-M (9 cases), bound never weaker, never above the optimum")


if __name__ == "__main__":
    test_prox_matches_qp_solver()
    test_fista_matches_interior_point()
    test_scip_matches_enumeration()
    test_perspective_equivalent_and_tighter()
    print("all tests passed")
