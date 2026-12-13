"""E6: strengthening the mixed-integer model (P2).

For every instance we compute
  * root (continuous-relaxation) bounds of the big-M model and of the perspective
    reformulation (Sigma = diag(d) + G G'),
  * SCIP on four models:  A big-M with Cholesky factor (as in E3),
                          B big-M on the split Sigma = diag(d) + G G' (no perspective),
                          C perspective on the split,
                          D = C warm-started with the RRLS solution,
  * a-posteriori certificates for the heuristics: objective minus each relaxation bound.
Real data: the 36 instances of E3 (d from the SDP split, and the min-eigenvalue split for reference).
Synthetic: n in {50,100,200,500,1000}, K=10, three seeds (d = idiosyncratic variances of the factor model).
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rebalopt.data import synthetic, ROOT
from rebalopt.problem import RebalanceProblem
from rebalopt.mip import solve_miqp, rrls, genetic
from rebalopt.perspective import diag_split, relaxation_bound, solve_miqp_persp
import rebalopt.perspective as _persp
_persp.KEEP_MODELS = True

OUT = os.path.join(ROOT, "results")
TL = 300.0


def guarded(f):
    """Run f() in a forked child with a hard wall-clock limit of TL + 60 s.

    SCIP occasionally ignores its own time limit inside a single separation round on the
    largest perspective models, and PySCIPOpt can abort while freeing a large model; a child
    process isolates both. A killed run is recorded with status 'hard-timeout' and time TL.
    """
    import multiprocessing as mp, queue, time
    ctx = mp.get_context("fork")
    q = ctx.Queue()

    def child():
        q.put(f())
        q.close(); q.join_thread()
        os._exit(0)                      # skip freeing the SCIP model (see perspective._KEEP)
    pr = ctx.Process(target=child)
    pr.start()
    t0, res = time.time(), None
    while res is None:
        try:
            res = q.get(timeout=1.0)
        except queue.Empty:
            if not pr.is_alive():
                res = dict(w=None, status="crashed", time=np.nan, nodes=np.nan)
            elif time.time() - t0 > TL + 60:
                res = dict(w=None, status="hard-timeout", time=TL, nodes=np.nan)
    pr.join(5)
    if pr.is_alive():
        pr.kill()
    return res


def run(P, tag, real):
    row = dict(tag)
    d, G = diag_split(P, "sdp" if real else "factor")
    row["rank_R"] = G.shape[1]
    row["d_share"] = float(d.sum() / np.trace(P.Sigma))          # share of total variance in diag(d)
    row["lb_bigm"] = relaxation_bound(P, "bigm")["bound"]
    rb = relaxation_bound(P, "persp", d, G)
    row["lb_persp"], row["t_lb_persp"] = rb["bound"], rb["time"]
    if real:
        de, Ge = diag_split(P, "eig")
        row["lb_persp_eig"] = relaxation_bound(P, "persp", de, Ge)["bound"]
    r = rrls(P)
    g = genetic(P, seed=0)
    row.update(obj_rrls=r["obj"], t_rrls=r["time"], obj_ga=g["obj"], t_ga=g["time"])
    variants = [("A", lambda: solve_miqp(P, time_limit=TL)),
                ("B", lambda: solve_miqp_persp(P, time_limit=TL, d=d, G=G, persp=False)),
                ("C", lambda: solve_miqp_persp(P, time_limit=TL, d=d, G=G)),
                ("D", lambda: solve_miqp_persp(P, time_limit=TL, d=d, G=G,
                                               warm=r["w"] if np.isfinite(r["obj"]) else None))]
    if real:
        variants = [v for v in variants if v[0] in "AC"]
    best = np.inf
    for k, f in variants:
        m = guarded(f)
        obj = P.objective(m["w"]) if m["w"] is not None else np.inf
        row.update({f"status_{k}": m["status"], f"t_{k}": m["time"], f"nodes_{k}": m["nodes"], f"obj_{k}": obj})
        best = min(best, obj)
    row["opt"] = best
    print({k: (round(v, 7) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return row


def one(n, seed):
    """Run a single synthetic instance and append it to the CSV (used to resume)."""
    path = os.path.join(OUT, "e6_perspective.csv")
    P = synthetic(n, seed=seed, K=10, fixed=1e-4, lmin=0.005)
    row = run(P, dict(set="synthetic", n=n, K=10, inst=f"seed{seed}"), real=False)
    df = pd.read_csv(path)
    df = df[~((df.set == "synthetic") & (df.n == n) & (df.inst == f"seed{seed}"))]
    pd.concat([df, pd.DataFrame([row])]).to_csv(path, index=False)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        one(int(sys.argv[1]), int(sys.argv[2])); sys.exit()
    rows = []
    S = np.load(os.path.join(OUT, "snapshots.npz"))
    idx = np.linspace(0, len(S["mu"]) - 1, 12).astype(int)
    for K in [2, 4, 6]:
        for t in idx:
            P = RebalanceProblem(mu=S["mu"][t], Sigma=S["Sigma"][t], w0=S["w0"][t], gamma=5.0,
                                 c=0.002, hi=0.25, K=K, fixed=1e-4, lmin=0.01)
            rows.append(run(P, dict(set="real", n=P.n, K=K, inst=str(S["date"][t])), real=True))
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "e6_perspective.csv"), index=False)
    for n in [50, 100, 200, 500, 1000]:
        for seed in [0, 1, 2]:
            P = synthetic(n, seed=seed, K=10, fixed=1e-4, lmin=0.005)
            rows.append(run(P, dict(set="synthetic", n=n, K=10, inst=f"seed{seed}"), real=False))
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "e6_perspective.csv"), index=False)
