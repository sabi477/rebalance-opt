# Transaction-Cost-Aware Portfolio Rebalancing

Term project: portfolio rebalancing written as an optimization problem and solved with several methods.

* **P1 – convex QP**: mean–variance + proportional transaction costs, long-only, cap per asset.
* **P2 – MIQP**: P1 + at most K trades, fixed cost per trade, minimum trade size.

| Problem | Method | Where |
|---|---|---|
| P1 | Interior point (Clarabel), ADMM (OSQP, SCS) via CVXPY | `rebalopt/convex.py` |
| P1 | SLSQP (generic SQP baseline) | `rebalopt/convex.py` |
| P1 | **FISTA + adaptive restart with an exact O(n log n) prox** (ours) | `rebalopt/convex.py` |
| P2 | Branch-and-bound (SCIP, big-M MIQP) | `rebalopt/mip.py` |
| P2 | **Relax–round–local search (RRLS)** (ours) | `rebalopt/mip.py` |
| P2 | **Genetic algorithm** (ours) | `rebalopt/mip.py` |

## Reproduce everything

```bash
pip install -r requirements.txt
./run_all.sh          # ~40 min on 2 CPU cores; writes results/, figures/, paper/main.pdf
```

| Script | Produces |
|---|---|
| `tests/test_rebalopt.py` | correctness checks: prox vs. generic QP solver, FISTA vs. Clarabel, SCIP vs. exhaustive enumeration |
| `experiments/e1_e2_convex.py` | E1 solver scaling (`results/e1_scaling.csv`), E2 convergence (`results/e2_convergence.npz`) |
| `experiments/e4_backtest.py` | E4 backtest 2007–2018 (`results/e4_*.csv`) and `results/snapshots.npz` used by E3 |
| `experiments/e3_mip.py` | E3 mixed-integer comparison (`results/e3_mip.csv`) |
| `experiments/e5_sensitivity.py` | E5 sensitivity of the backtest to K and gamma (`results/e5_sensitivity.csv`) |
| `experiments/make_figures.py` | all paper figures (`figures/`) and LaTeX tables (`paper/tables/`) |
| `experiments/graphical_abstract.py` | `figures/graphical_abstract.png/pdf` |

Run E4 before E3 (E3 reuses the backtest's rebalancing snapshots).

## Layout

```
rebalopt/      library: problem.py, convex.py, mip.py, data.py
experiments/   one script per experiment + figure generation
tests/         correctness checks (run first by run_all.sh)
data/          stock_prices.csv (daily prices, 20 US stocks, 1989–2018)
results/       raw results (csv / npz / logs)
figures/       figures and graphical abstract
paper/         IEEE paper (main.tex, IEEEtran.cls, tables/)
```

## Data

`data/stock_prices.csv` is the sample price file shipped with
[PyPortfolioOpt](https://github.com/robertmartin8/PyPortfolioOpt) (MIT licence), `tests/resources/stock_prices.csv`.
The 17 tickers with complete history from 2006-05-25 are used.

## Main results

* P1: all solvers agree to ~1e-8; FISTA is fastest for n ≥ 500 (0.36 s vs 2.05 s for Clarabel at n = 1000).
* P2: SCIP solves every instance (n ≤ 500) to optimality in ≤ 32 s and proves infeasibility of 4 real instances;
  RRLS matches it on 43/44 feasible instances; GA is up to 70 bp worse.
* Backtest: the MIQP rule cuts turnover by 26 % and costs by 36 % vs cost-blind mean–variance;
  Sharpe 0.725 vs 0.716 is not statistically significant (Jobson–Korkie–Memmel p = 0.68).
* Sensitivity: the cost reduction holds for every K in {2,4,6,8} and gamma in {2,5,10}; the Sharpe difference does not.
