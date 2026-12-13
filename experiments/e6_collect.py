"""Rebuild results/e6_perspective.csv from results/e6.log.

PySCIPOpt occasionally aborts with a glibc heap error while freeing a large model *after*
the instance has finished and its result line has been printed. Every printed line is a
complete result, so the CSV is rebuilt from the log (last line per instance wins).
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rebalopt.data import ROOT

rows = {}
for line in open(os.path.join(ROOT, "results", "e6.log")):
    if line.startswith("{'set'"):
        d = eval(line, {"__builtins__": {}}, {"np": np, "nan": np.nan, "inf": np.inf})  # our own log
        rows[(d["set"], d["n"], d["K"], d["inst"])] = d
pd.DataFrame(rows.values()).to_csv(os.path.join(ROOT, "results", "e6_perspective.csv"), index=False)
print(len(rows), "instances")
