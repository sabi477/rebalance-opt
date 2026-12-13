"""E1: accuracy / run time of convex solvers on P1 vs problem size.
E2: convergence of proximal-gradient variants (ISTA, FISTA, FISTA+restart)."""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rebalopt.data import synthetic, ROOT
from rebalopt.convex import solve_cvxpy, solve_slsqp, fista

OUT = os.path.join(ROOT, "results")
SIZES = [20, 50, 100, 200, 500, 1000]
SEEDS = [0, 1, 2]


def e1():
    rows = []
    for n in SIZES:
        for seed in SEEDS:
            P = synthetic(n, seed=seed)
            F = lambda w: P.smooth(w) + P.tcost(w)
            res = {"Clarabel (IPM)": solve_cvxpy(P, "CLARABEL"),
                   "OSQP (ADMM)": solve_cvxpy(P, "OSQP"),
                   "SCS (ADMM)": solve_cvxpy(P, "SCS"),
                   "FISTA (ours)": fista(P)}
            if n <= 200:
                res["SLSQP"] = solve_slsqp(P)
            ref = min(F(r["w"]) for k, r in res.items() if P.violation(r["w"]) < 1e-6)
            for k, r in res.items():
                rows.append(dict(n=n, seed=seed, method=k, time=r["time"], wall=r["wall"],
                                 iters=r["iters"], obj=F(r["w"]), rel_err=(F(r["w"]) - ref) / abs(ref),
                                 viol=P.violation(r["w"]), status=r["status"],
                                 ntrades=int(np.sum(np.abs(r["w"] - P.w0) > 1e-6))))
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "e1_scaling.csv"), index=False)


def e2(n=500, seed=0):
    P = synthetic(n, seed=seed)
    ref = solve_cvxpy(P, "CLARABEL")["w"]
    Fs = P.smooth(ref) + P.tcost(ref)
    out = {}
    for name, kw in {"ISTA": dict(accel=False), "FISTA": dict(restart=False),
                     "FISTA + restart": dict(restart=True)}.items():
        r = fista(P, tol=0, max_iter=3000, history=True, **kw)
        Fs = min(Fs, r["hist"].min())
        out[name] = r["hist"]
    np.savez(os.path.join(OUT, "e2_convergence.npz"), Fstar=Fs, **out)


if __name__ == "__main__":
    e1()
    e2()
