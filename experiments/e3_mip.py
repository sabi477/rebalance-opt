"""E3: mixed-integer rebalancing (P2): exact SCIP vs two heuristics.

(a) real-data instances: the (mu, Sigma, w0) of 12 rebalancing dates of the backtest, K in {2,4,6}
(b) synthetic instances: n in {50,100,200,500}, K=10, three seeds
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rebalopt.data import synthetic, ROOT
from rebalopt.problem import RebalanceProblem
from rebalopt.mip import solve_miqp, rrls, genetic

OUT = os.path.join(ROOT, "results")
TL = 120.0


def solve_all(P, tag):
    rows = []
    m = solve_miqp(P, time_limit=TL)
    r = rrls(P)
    g = genetic(P, seed=0)
    if m["status"] == "infeasible":          # proven infeasible: heuristics cannot certify this
        print(tag, "infeasible (SCIP proof); heuristics:", r["obj"], g["obj"], flush=True)
        return [dict(**tag, method=k, obj=np.inf, time=res["time"], gap_to_best=np.nan, viol=np.nan,
                     ntrades=-1, status="infeasible" if k.startswith("SCIP") else "no feasible found"
                     if not np.isfinite(res["obj"]) else "WRONG", mipgap=np.nan, nodes=np.nan, n_solves=np.nan)
                for k, res in [("SCIP (B&B)", m), ("RRLS (ours)", r), ("GA (ours)", g)]]
    objs = {"SCIP (B&B)": P.objective(m["w"]) if m["w"] is not None else np.inf,
            "RRLS (ours)": r["obj"], "GA (ours)": g["obj"]}
    best = min(objs.values())
    for k, res in [("SCIP (B&B)", m), ("RRLS (ours)", r), ("GA (ours)", g)]:
        w = res["w"]
        rows.append(dict(**tag, method=k, obj=objs[k], time=res["time"],
                         gap_to_best=(objs[k] - best) / max(abs(best), 1e-12),
                         viol=P.violation(w, mixed=True) if w is not None else np.nan,
                         ntrades=int(np.sum(np.abs(w - P.w0) > 1e-6)) if w is not None else -1,
                         status=res.get("status", ""), mipgap=res.get("gap", np.nan),
                         nodes=res.get("nodes", np.nan), n_solves=res.get("n_solves", np.nan)))
        print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    rows = []
    S = np.load(os.path.join(OUT, "snapshots.npz"))
    idx = np.linspace(0, len(S["mu"]) - 1, 12).astype(int)
    for K in [2, 4, 6]:
        for t in idx:
            P = RebalanceProblem(mu=S["mu"][t], Sigma=S["Sigma"][t], w0=S["w0"][t], gamma=5.0,
                                 c=0.002, hi=0.25, K=K, fixed=1e-4, lmin=0.01)
            rows += solve_all(P, dict(set="real", n=P.n, K=K, inst=str(S["date"][t])))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "e3_mip.csv"), index=False)
    for n in [50, 100, 200, 500]:
        for seed in [0, 1, 2]:
            P = synthetic(n, seed=seed, K=10, fixed=1e-4, lmin=0.005)
            rows += solve_all(P, dict(set="synthetic", n=n, K=10, inst=f"seed{seed}"))
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "e3_mip.csv"), index=False)
