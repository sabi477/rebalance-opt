"""Graphical abstract: problem -> methods -> findings, built from the result files."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rebalopt.data import ROOT, UNIVERSE
from rebalopt.problem import RebalanceProblem
from rebalopt.mip import solve_miqp

RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
BLUE, ORANGE, AQUA, YEL = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, SURF = "#191919", "#666666", "#f4f6f9"
plt.rcParams.update({"font.family": "serif", "font.size": 8})

fig = plt.figure(figsize=(10, 3.6))
fig.patch.set_facecolor("white")
fig.text(0.5, 0.955, "Transaction-cost-aware portfolio rebalancing: convex and mixed-integer models, eight solution methods",
         ha="center", fontsize=11.5, weight="bold", color=INK)

def panel(x, w, title):
    ax = fig.add_axes([x, 0.06, w, 0.80]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.03",
                                fc=SURF, ec="#d0d5dd", lw=0.8))
    ax.text(0.5, 0.94, title, ha="center", va="center", fontsize=9.5, weight="bold", color=INK)
    return ax

# ------------------------------------------------------------------ 1. problem
a1 = panel(0.015, 0.30, "1  Problem")
a1.text(0.5, 0.835, r"$\min_w\ \frac{\gamma}{2}w^\top\Sigma w-\mu^\top w+\sum_i c_i|w_i-w^0_i|$"
        "\n" r"$+\,\phi\cdot(\#\,\mathrm{trades})$   s.t. $\Sigma_i w_i=1,\ 0\leq w\leq u$"
        "\n" r"$\leq K$ trades,  $|w_i-w^0_i|\geq\delta$ if traded",
        ha="center", va="top", fontsize=7.3, color=INK, linespacing=1.5)
S = np.load(os.path.join(RES, "snapshots.npz"))
t = len(S["mu"]) // 2
P = RebalanceProblem(mu=S["mu"][t], Sigma=S["Sigma"][t], w0=S["w0"][t], gamma=5.0, c=0.002, hi=0.25,
                     K=4, fixed=1e-4, lmin=0.01)
w = solve_miqp(P)["w"]
ins = fig.add_axes([0.05, 0.19, 0.245, 0.30])
x = np.arange(P.n)
ins.bar(x - 0.2, P.w0, 0.38, color=INK2, alpha=0.45, label="current $w^0$ (drifted)")
ins.bar(x + 0.2, w, 0.38, color=BLUE, label="new $w^\\star$ (K = 4 trades)")
ins.set_xticks(x, UNIVERSE, rotation=90, fontsize=5.2)
ins.tick_params(axis="y", labelsize=6); ins.set_ylabel("weight", fontsize=6.5)
for s in ["top", "right"]: ins.spines[s].set_visible(False)
ins.legend(fontsize=6, frameon=False, loc="upper right")
ins.set_facecolor(SURF)
ins.set_title(f"17 US stocks, rebalancing on {S['date'][t]}", fontsize=6.5, color=INK2)

# ------------------------------------------------------------------ 2. methods
a2 = panel(0.345, 0.30, "2  Methods")
def box(ax, x, y, w, h, txt, ec, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                fc="white", ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.6, color=INK,
            weight="bold" if bold else "normal")
box(a2, 0.06, 0.70, 0.88, 0.12, "P1: convex QP (proportional costs)", BLUE, True)
for i, s in enumerate(["Interior point\n(Clarabel)", "ADMM\n(OSQP, SCS)", "FISTA +\nexact prox\n(ours)"]):
    box(a2, 0.04 + i * 0.31, 0.48, 0.29, 0.17, s, BLUE)
box(a2, 0.06, 0.30, 0.88, 0.12, "P2: MIQP (+ K trades, fixed cost, min size)\n+ perspective reformulation", ORANGE, True)
for i, s in enumerate(["Branch & bound\n(SCIP)", "Relax-round-\nlocal search\n(RRLS, ours)", "Genetic\nalgorithm\n(GA, ours)"]):
    box(a2, 0.04 + i * 0.31, 0.08, 0.29, 0.17, s, ORANGE)
a2.text(0.5, 0.025, "+ SLSQP baseline (P1), monthly backtest 2007-2018", ha="center", fontsize=6.2, color=INK2)

# ------------------------------------------------------------------ 3. findings
a3 = panel(0.675, 0.31, "3  Findings")
e1 = pd.read_csv(os.path.join(RES, "e1_scaling.csv"))
t1k = e1[e1.n == 1000].groupby("method").time.median()
e3 = pd.read_csv(os.path.join(RES, "e3_mip.csv")); e3 = e3[np.isfinite(e3.gap_to_best)].copy()
e3["gbp"] = 1e4 * (e3["obj"] - e3.groupby(["set", "n", "K", "inst"])["obj"].transform("min"))
gap = e3[e3.set == "synthetic"].groupby("method").gbp.mean()
bt = pd.read_csv(os.path.join(RES, "e4_backtest.csv")).set_index("strategy")

b1 = fig.add_axes([0.715, 0.50, 0.11, 0.25])
names = ["Clarabel (IPM)", "OSQP (ADMM)", "FISTA (ours)"]
b1.barh([0, 1, 2], [t1k[n] for n in names], color=[INK2, INK2, BLUE], height=0.6)
b1.set_yticks([0, 1, 2], ["IPM", "ADMM", "FISTA"], fontsize=6.5)
b1.set_xlabel("s, n = 1000", fontsize=6.5); b1.tick_params(axis="x", labelsize=6)
b1.set_title("P1 solve time", fontsize=7, color=INK)
b2 = fig.add_axes([0.87, 0.50, 0.10, 0.25])
names = ["SCIP (B&B)", "RRLS (ours)", "GA (ours)"]
b2.barh([0, 1, 2], [gap[n] for n in names], color=[INK2, ORANGE, INK2], height=0.6)
b2.set_yticks([0, 1, 2], ["B&B", "RRLS", "GA"], fontsize=6.5)
b2.set_xlabel("mean gap [bp], n = 50-500", fontsize=6.5); b2.tick_params(axis="x", labelsize=6)
b2.set_title("P2 quality", fontsize=7, color=INK)
for b in (b1, b2):
    b.set_facecolor(SURF)
    for s in ["top", "right"]: b.spines[s].set_visible(False)

dt = 100 * (1 - bt.loc["MV-TC-K", "avg_turnover"] / bt.loc["MV", "avg_turnover"])
dc = 100 * (1 - bt.loc["MV-TC-K", "total_cost"] / bt.loc["MV", "total_cost"])
sp = t1k["Clarabel (IPM)"] / t1k["FISTA (ours)"]
_e6 = pd.read_csv(os.path.join(RES, "e6_perspective.csv")); _e6 = _e6[np.isfinite(_e6.opt)]
_cl = 100 * (_e6.lb_persp - _e6.lb_bigm) / (_e6.opt - _e6.lb_bigm)
e6r, e6s = float(_cl[_e6.set == "real"].median()), float(_cl[_e6.set == "synthetic"].median())
txt = (f"- FISTA is {sp:.1f}x faster than IPM at n = 1000,\n  same optimum (rel. error < 1e-8)\n"
       f"- RRLS within {gap['RRLS (ours)']:.1f} bp of SCIP; GA {gap['GA (ours)']:.0f} bp\n"
       f"- perspective model closes {e6r:.0f}-{e6s:.0f}% of root gap\n"
       f"- MIQP rebalancing: turnover -{dt:.0f}%,\n  costs -{dc:.0f}%, Sharpe {bt.loc['MV','sharpe']:.2f} -> {bt.loc['MV-TC-K','sharpe']:.2f}\n  (Sharpe gain not significant)")
a3.text(0.06, 0.36, txt, ha="left", va="top", fontsize=6.6, color=INK, linespacing=1.35)

for xa in (0.318, 0.648):
    fig.add_artist(FancyArrowPatch((xa, 0.46), (xa + 0.024, 0.46), arrowstyle="-|>", mutation_scale=14,
                                   color=INK2, lw=1.4, transform=fig.transFigure))
fig.savefig(os.path.join(FIG, "graphical_abstract.png"), dpi=300)
fig.savefig(os.path.join(FIG, "graphical_abstract.pdf"))
print("graphical abstract written")
