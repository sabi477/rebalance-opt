#!/usr/bin/env bash
# Reproduces every number, table and figure in the paper (about 40 min on 2 CPU cores).
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
python3 tests/test_rebalopt.py           # correctness checks (prox, FISTA, SCIP)
python3 experiments/e1_e2_convex.py      # E1 solver scaling, E2 convergence
python3 experiments/e4_backtest.py       # E4 backtest (also writes snapshots used by E3)
python3 experiments/e3_mip.py            # E3 mixed-integer comparison
python3 experiments/e5_sensitivity.py    # E5 sensitivity to K and gamma
python3 experiments/make_figures.py      # figures/ and paper/tables/
python3 experiments/graphical_abstract.py
cd paper && latexmk -pdf -quiet main.tex
