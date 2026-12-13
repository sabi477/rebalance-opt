"""E4: out-of-sample monthly rebalancing backtest on real US equity data (2007-2018).

Strategies (all long-only, w_i <= 0.25):
  EW        equal weight, rebalanced monthly
  MV        mean-variance, ignores costs in the optimiser
  MV-TC     convex model P1 with proportional costs (Clarabel)
  MV-TC-K   mixed-integer model P2 (K trades, fixed cost, min trade) solved by SCIP
plus a sweep of the cost-penalty multiplier kappa used inside the optimiser.
Realised costs are always charged at c * |trade| + f * (#trades).
"""
import os, sys, json
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rebalopt.data import load_prices, estimate, ROOT, UNIVERSE
from rebalopt.problem import RebalanceProblem
from rebalopt.convex import solve_cvxpy
from rebalopt.mip import solve_miqp, rrls

OUT = os.path.join(ROOT, "results")
GAMMA, HI, WINDOW = 5.0, 0.25, 252
C, FIX, LMIN, K = 0.002, 1e-4, 0.01, 4          # 20 bp, 1 bp fixed per trade, 1% min, 4 trades


def run(strategy, prices, kappa=1.0, true_c=C, save_snapshots=False, K=K, gamma=GAMMA):
    rets = prices.pct_change().dropna()
    month_ends = rets.groupby(rets.index.to_period("M")).tail(1).index
    month_ends = [d for d in month_ends if rets.index.get_loc(d) >= WINDOW]
    n = rets.shape[1]
    w = np.ones(n) / n                     # start fully invested, equal weight
    value, rows, snaps = 1.0, [], []
    n_relaxed = [0]
    for k, d in enumerate(month_ends[:-1]):
        i = rets.index.get_loc(d)
        mu, Sigma = estimate(rets.iloc[i - WINDOW + 1:i + 1])
        w0 = w.copy()
        if strategy == "EW":
            w_new = np.ones(n) / n
        else:
            c_opt = 0.0 if strategy == "MV" else kappa * true_c
            P = RebalanceProblem(mu=mu, Sigma=Sigma, w0=w0, gamma=gamma, c=c_opt, hi=HI)
            if strategy == "MV-TC-K":
                P = P.copy(K=K, fixed=FIX, lmin=LMIN)
                r = solve_miqp(P, time_limit=60)
                if r["status"] == "infeasible":
                    # drift pushed more assets above the cap than K allows:
                    # allow one extra trade per forced sale
                    forced = int(np.sum(w0 > HI + 1e-12))
                    P = P.copy(K=K + forced)
                    r = solve_miqp(P, time_limit=60)
                    n_relaxed[0] += 1
                if r["w"] is None:              # fall back to the heuristic
                    r = rrls(P)
                w_new = r["w"]
            else:
                w_new = solve_cvxpy(P, "CLARABEL")["w"]
            if save_snapshots:
                snaps.append(dict(mu=mu, Sigma=Sigma, w0=w0, date=str(d.date())))
        w_new = np.clip(w_new, 0, None); w_new /= w_new.sum()
        trade = np.abs(w_new - w0)
        trade[trade < 1e-6] = 0.0
        cost = true_c * trade.sum() + FIX * np.count_nonzero(trade)
        # hold until next month end; weights drift with prices
        nxt = rets.index.get_loc(month_ends[k + 1])
        R = rets.iloc[i + 1:nxt + 1].values
        growth = np.cumprod(1 + R, axis=0)
        port = growth @ w_new
        daily = np.diff(np.r_[1.0, port]) / np.r_[1.0, port[:-1]]
        daily[0] -= cost                       # pay costs on the first day
        value *= (1 - cost) * port[-1]
        w = growth[-1] * w_new / port[-1]
        rows.append(dict(date=d, turnover=trade.sum(), ntrades=int(np.count_nonzero(trade)),
                         cost=cost, value=value, daily=daily.tolist()))
    if strategy == "MV-TC-K":
        print("months with relaxed K:", n_relaxed[0], flush=True)
    if rows:
        rows[0]["n_relaxed"] = n_relaxed[0]
    return rows, snaps


def metrics(rows):
    daily = np.concatenate([r["daily"] for r in rows])
    years = len(daily) / 252
    vals = np.array([r["value"] for r in rows])
    ann_ret = vals[-1] ** (1 / years) - 1
    vol = daily.std() * np.sqrt(252)
    peak = np.maximum.accumulate(vals)
    return dict(ann_return=ann_ret, ann_vol=vol, sharpe=daily.mean() * 252 / vol,
                max_dd=float(np.max(1 - vals / peak)), avg_turnover=np.mean([r["turnover"] for r in rows]),
                avg_trades=np.mean([r["ntrades"] for r in rows]),
                total_cost=np.sum([r["cost"] for r in rows]), final_value=vals[-1],
                months=len(rows), months_relaxed_K=rows[0].get("n_relaxed", 0))


if __name__ == "__main__":
    prices = load_prices()
    summary, curves = [], {}
    for s in ["EW", "MV", "MV-TC", "MV-TC-K"]:
        rows, snaps = run(s, prices, save_snapshots=(s == "MV-TC"))
        m = metrics(rows); m["strategy"] = s; summary.append(m)
        curves[s] = pd.Series([r["value"] for r in rows], index=[r["date"] for r in rows])
        print(s, {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}, flush=True)
        if snaps:
            np.savez(os.path.join(OUT, "snapshots.npz"),
                     mu=np.array([x["mu"] for x in snaps]), Sigma=np.array([x["Sigma"] for x in snaps]),
                     w0=np.array([x["w0"] for x in snaps]), date=np.array([x["date"] for x in snaps]))
    pd.DataFrame(summary).to_csv(os.path.join(OUT, "e4_backtest.csv"), index=False)
    pd.DataFrame(curves).to_csv(os.path.join(OUT, "e4_curves.csv"))

    # cost-penalty sensitivity (true cost 20 bp and 50 bp)
    sweep = []
    for true_c in [0.002, 0.005]:
        for kappa in [0, 0.5, 1, 2, 4, 8, 16]:
            rows, _ = run("MV-TC", prices, kappa=kappa, true_c=true_c)
            m = metrics(rows); m.update(kappa=kappa, true_c=true_c); sweep.append(m)
            print("sweep", true_c, kappa, round(m["sharpe"], 3), round(m["avg_turnover"], 3), flush=True)
    pd.DataFrame(sweep).to_csv(os.path.join(OUT, "e4_sweep.csv"), index=False)
    json.dump(dict(universe=UNIVERSE, gamma=GAMMA, hi=HI, window=WINDOW, c=C, fixed=FIX, lmin=LMIN, K=K,
                   start=str(prices.index[0].date()), end=str(prices.index[-1].date())),
              open(os.path.join(OUT, "e4_config.json"), "w"), indent=1)
