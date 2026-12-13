"""E5: sensitivity of the backtest to the trade limit K and the risk aversion gamma.

  (a) MV-TC-K with K in {2, 4, 6, 8}            (gamma = 5)
  (b) MV and MV-TC-K with gamma in {2, 5, 10}   (K = 4)
Everything else as in E4 (20 bp proportional cost, 1 bp fixed fee, 1% minimum trade).
"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e4_backtest import run, metrics, load_prices, OUT

if __name__ == "__main__":
    prices = load_prices()
    rows = []
    for K in [2, 4, 6, 8]:
        m = metrics(run("MV-TC-K", prices, K=K)[0]); m.update(study="K", strategy="MV-TC-K", K=K, gamma=5.0)
        rows.append(m); print("K", K, round(m["sharpe"], 3), round(m["avg_turnover"], 3), round(m["total_cost"], 3), flush=True)
    for gamma in [2.0, 5.0, 10.0]:
        for s in ["MV", "MV-TC-K"]:
            m = metrics(run(s, prices, gamma=gamma)[0]); m.update(study="gamma", strategy=s, K=4, gamma=gamma)
            rows.append(m); print("gamma", gamma, s, round(m["sharpe"], 3), round(m["avg_turnover"], 3), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "e5_sensitivity.csv"), index=False)
