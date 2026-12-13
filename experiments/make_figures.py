"""Build every figure and LaTeX table used in the paper from results/*.csv."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rebalopt.data import ROOT

RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
TAB = os.path.join(ROOT, "paper", "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)

# validated categorical palette (fixed order) + marker as secondary encoding
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
MK = ["o", "s", "^", "D", "v", "P"]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.edgecolor": "#666666", "lines.linewidth": 1.5,
                     "lines.markersize": 4, "legend.frameon": False, "legend.fontsize": 7,
                     "savefig.bbox": "tight", "savefig.dpi": 300})
COL = 3.5   # IEEE column width (in)


def style(i):
    return dict(color=PAL[i % len(PAL)], marker=MK[i % len(MK)])


# ---------------------------------------------------------------- E1
e1 = pd.read_csv(os.path.join(RES, "e1_scaling.csv"))
# reference = best objective among solutions feasible to 1e-9 (SCS may trade feasibility for objective)
ref = e1[e1.viol < 1e-9].groupby(["n", "seed"])["obj"].min().rename("ref")
e1 = e1.join(ref, on=["n", "seed"])
e1["rel_err"] = (e1["obj"] - e1["ref"]) / e1["ref"].abs()
methods = ["Clarabel (IPM)", "OSQP (ADMM)", "SCS (ADMM)", "FISTA (ours)", "SLSQP"]
fig, ax = plt.subplots(1, 2, figsize=(2 * COL, 2.1))
for i, m in enumerate(methods):
    d = e1[e1.method == m].groupby("n").agg(time=("time", "median"), err=("rel_err", lambda x: np.max(np.abs(x))))
    ax[0].plot(d.index, d.time, label=m, **style(i))
    ax[1].plot(d.index, np.maximum(d.err, 1e-12), label=m, **style(i))
for a in ax:
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("number of assets $n$")
ax[0].set_ylabel("solve time [s] (median)"); ax[1].set_ylabel("max relative objective error")
ax[0].set_title("(a) run time", fontsize=8); ax[1].set_title("(b) objective error vs. best feasible (floored at $10^{-12}$)", fontsize=8)
ax[0].legend(ncol=1, loc="upper left")
fig.savefig(os.path.join(FIG, "fig_scaling.pdf")); plt.close(fig)

piv = e1.groupby(["n", "method"]).agg(t=("time", "median"), it=("iters", "median"),
                                      err=("rel_err", lambda x: np.max(np.abs(x))),
                                      v=("viol", "max")).reset_index()
lines = []
for m in methods:
    r = [m]
    for n in [100, 1000]:
        q = piv[(piv.n == n) & (piv.method == m)]
        r += ["--"] * 3 if q.empty else [f"{q.t.iloc[0]*1e3:.1f}", f"{int(q.it.iloc[0])}", f"{q.err.iloc[0]:.0e}"]
    lines.append(" & ".join(r) + r" \\")
open(os.path.join(TAB, "e1.tex"), "w").write("\n".join(lines))

# ---------------------------------------------------------------- E2
z = np.load(os.path.join(RES, "e2_convergence.npz"))
fig, ax = plt.subplots(figsize=(COL, 2.0))
for i, k in enumerate(["ISTA", "FISTA", "FISTA + restart"]):
    h = z[k] - z["Fstar"]
    ax.plot(np.arange(1, len(h) + 1), np.maximum(h, 1e-16), label=k, color=PAL[i],
            ls=["-", "--", "-"][i], lw=[1.2, 1.2, 1.8][i])
ax.set_yscale("log"); ax.set_xscale("log"); ax.set_xlabel("iteration $k$")
ax.set_ylabel(r"$F(w^k)-F^\star$"); ax.legend(loc="lower left")
fig.savefig(os.path.join(FIG, "fig_convergence.pdf")); plt.close(fig)

# ---------------------------------------------------------------- E3
e3 = pd.read_csv(os.path.join(RES, "e3_mip.csv"))
e3 = e3[np.isfinite(e3.gap_to_best)].copy()
# absolute gap to the best solution found, in basis points of certainty-equivalent return
e3["gap_to_best"] = 1e4 * (e3["obj"] - e3.groupby(["set", "n", "K", "inst"])["obj"].transform("min"))
HIT = 0.1   # a solution within 0.1 bp of the best counts as a hit
mm = ["SCIP (B&B)", "RRLS (ours)", "GA (ours)"]
syn = e3[e3.set == "synthetic"]
if len(syn):
    fig, ax = plt.subplots(1, 2, figsize=(2 * COL, 2.0))
    for i, m in enumerate(mm):
        d = syn[syn.method == m].groupby("n").agg(t=("time", "median"), g=("gap_to_best", "mean"))
        ax[0].plot(d.index, d.t, label=m, **style(i))
        ax[1].plot(d.index, d.g, label=m, **style(i))
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[1].set_xscale("log")
    ax[0].set_ylabel("solve time [s] (median)"); ax[1].set_ylabel("gap to best solution [bp] (mean)")
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    for a in ax:
        a.set_xlabel("number of assets $n$"); a.set_xticks([50, 100, 200, 500], ["50", "100", "200", "500"])
        a.xaxis.set_minor_formatter(NullFormatter())
    ax[0].yaxis.set_major_formatter(ScalarFormatter()); ax[0].yaxis.set_minor_formatter(NullFormatter())
    ax[0].set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    ax[0].set_title("(a) run time", fontsize=8); ax[1].set_title("(b) solution quality", fontsize=8)
    ax[0].legend(loc="upper left")
    fig.savefig(os.path.join(FIG, "fig_mip.pdf")); plt.close(fig)

lines = []
for (s, K), grp in e3.groupby(["set", "K"], sort=False):
    for m in mm:
        g = grp[grp.method == m]
        if g.empty: continue
        lab = f"{'Real' if s=='real' else 'Synth.'} ($n$={g.n.min()}" + (f"--{g.n.max()}" if g.n.max() != g.n.min() else "") + f", $K$={K})"
        lines.append(f"{lab if m==mm[0] else ''} & {m.replace('&', chr(92) + '&')} & {g.gap_to_best.mean():.2f} & {g.gap_to_best.max():.2f} & "
                     f"{100*(g.gap_to_best<HIT).mean():.0f} & {g.time.median():.2f} & {g.time.max():.2f}" + r" \\")
    lines.append(r"\midrule")
open(os.path.join(TAB, "e3.tex"), "w").write("\n".join(lines[:-1]))

# per-size synthetic table
lines = []
for n, grp in syn.groupby("n"):
    r = [str(n)]
    for m in mm:
        g = grp[grp.method == m]
        r += [f"{g.time.median():.1f}", f"{g.gap_to_best.mean():.2f}"]
    sc = grp[grp.method == mm[0]]
    r += [f"{int(sc.nodes.median())}"]
    lines.append(" & ".join(r) + r" \\")
open(os.path.join(TAB, "e3syn.tex"), "w").write("\n".join(lines))

# ---------------------------------------------------------------- E4
cur = pd.read_csv(os.path.join(RES, "e4_curves.csv"), index_col=0, parse_dates=True)
fig, ax = plt.subplots(figsize=(COL, 2.1))
for i, s in enumerate(["EW", "MV", "MV-TC", "MV-TC-K"]):
    ax.plot(cur.index, cur[s], label=s, color=PAL[i], lw=1.3)
ax.set_yscale("log"); ax.set_ylabel("wealth (net of costs, log scale)"); ax.legend(loc="upper left")
from matplotlib.ticker import NullFormatter
ax.set_yticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"]); ax.yaxis.set_minor_formatter(NullFormatter())
fig.savefig(os.path.join(FIG, "fig_backtest.pdf")); plt.close(fig)

bt = pd.read_csv(os.path.join(RES, "e4_backtest.csv"))
lines = []
for _, r in bt.iterrows():
    lines.append(f"{r.strategy} & {100*r.ann_return:.1f} & {100*r.ann_vol:.1f} & {r.sharpe:.3f} & {100*r.max_dd:.1f} & "
                 f"{100*r.avg_turnover:.1f} & {r.avg_trades:.1f} & {100*r.total_cost:.1f}" + r" \\")
open(os.path.join(TAB, "e4.tex"), "w").write("\n".join(lines))

sw = pd.read_csv(os.path.join(RES, "e4_sweep.csv"))
fig, ax = plt.subplots(figsize=(COL, 2.1))
for i, (c, g) in enumerate(sw.groupby("true_c")):
    ax.plot(100 * g.avg_turnover, g.sharpe, label=f"true cost {c*1e4:.0f} bp", **style(i))
    for _, r in g.iterrows():
        ax.annotate(f"{r.kappa:g}", (100 * r.avg_turnover, r.sharpe), xytext=(2, 3),
                    textcoords="offset points", fontsize=6, color="#666666")
ax.set_xlabel("average monthly turnover [%]"); ax.set_ylabel("net Sharpe ratio")
ax.legend(loc="lower left"); ax.set_title(r"labels: cost multiplier $\kappa$ used in the optimiser", fontsize=7)
fig.savefig(os.path.join(FIG, "fig_sweep.pdf")); plt.close(fig)
print("figures and tables written")

# ---------------------------------------------------------------- Sharpe-difference test
# Jobson-Korkie test with Memmel's correction on monthly net returns
from scipy.stats import norm
mret = cur.pct_change().dropna()
def jk(a, b):
    x, y = mret[a].values, mret[b].values
    sa, sb = x.mean() / x.std(), y.mean() / y.std()
    rho, T = np.corrcoef(x, y)[0, 1], len(x)
    theta = 2 - 2 * rho + 0.5 * (sa ** 2 + sb ** 2 - 2 * sa * sb * rho ** 2)
    z = (sa - sb) / np.sqrt(theta / T)
    return z, 2 * (1 - norm.cdf(abs(z)))
with open(os.path.join(TAB, "macros.tex"), "w") as f:
    for a, b, tag in [("MV-TC-K", "MV", "KvsMV"), ("MV-TC", "MV", "TCvsMV"), ("MV", "EW", "MVvsEW")]:
        z, p = jk(a, b)
        f.write(f"\\newcommand{{\\jkz{tag}}}{{{z:.2f}}}\\newcommand{{\\jkp{tag}}}{{{p:.2f}}}\n")
    f.write(f"\\newcommand{{\\nmonths}}{{{len(mret)+1}}}\n")
    nf = e3full = pd.read_csv(os.path.join(RES, "e3_mip.csv"))
    f.write(f"\\newcommand{{\\ninfeas}}{{{int((nf.status=='infeasible').sum())}}}\n")
    f.write(f"\\newcommand{{\\nwrong}}{{{int((nf.status=='WRONG').sum())}}}\n")
print("macros written")

# ---------------------------------------------------------------- E5 sensitivity table + macros
bt5 = pd.read_csv(os.path.join(RES, "e4_backtest.csv")).set_index("strategy")
with open(os.path.join(TAB, "macros.tex"), "a") as f:
    f.write(f"\\newcommand{{\\nrelaxed}}{{{int(bt5.loc['MV-TC-K', 'months_relaxed_K'])}}}\n")
e5 = pd.read_csv(os.path.join(RES, "e5_sensitivity.csv"))
lines = [r"\multicolumn{8}{@{}l}{\emph{(a) trade limit $K$ (MV-TC-K, $\gamma=5$)}}\\"]
for _, r in e5[e5.study == "K"].iterrows():
    lines.append(f"$K={int(r.K)}$ & {100*r.ann_return:.1f} & {100*r.ann_vol:.1f} & {r.sharpe:.3f} & "
                 f"{100*r.avg_turnover:.1f} & {r.avg_trades:.1f} & {100*r.total_cost:.1f} & {int(r.months_relaxed_K)}\\\\")
lines.append(r"\midrule")
lines.append(r"\multicolumn{8}{@{}l}{\emph{(b) risk aversion $\gamma$ ($K=4$)}}\\")
for _, r in e5[e5.study == "gamma"].iterrows():
    lines.append(f"$\\gamma={r.gamma:g}$, {r.strategy} & {100*r.ann_return:.1f} & {100*r.ann_vol:.1f} & {r.sharpe:.3f} & "
                 f"{100*r.avg_turnover:.1f} & {r.avg_trades:.1f} & {100*r.total_cost:.1f} & "
                 f"{int(r.months_relaxed_K) if r.strategy == 'MV-TC-K' else '--'}\\\\")
open(os.path.join(TAB, "e5.tex"), "w").write("\n".join(lines))
print("E5 table written")

# ---------------------------------------------------------------- E6 perspective reformulation
e6 = pd.read_csv(os.path.join(RES, "e6_perspective.csv"))
e6 = e6[np.isfinite(e6.opt)].copy()                       # drop the proven-infeasible real instances
e6["g_bigm"] = 1e4 * (e6.opt - e6.lb_bigm)
e6["g_persp"] = 1e4 * (e6.opt - e6.lb_persp)
e6["closed"] = 100 * (e6.lb_persp - e6.lb_bigm) / (e6.opt - e6.lb_bigm)
e6["rrls_true"] = 1e4 * (e6.obj_rrls - e6.opt)
e6["rrls_cert_bigm"] = 1e4 * (e6.obj_rrls - e6.lb_bigm)
e6["rrls_cert_persp"] = 1e4 * (e6.obj_rrls - e6.lb_persp)
syn6 = e6[e6.set == "synthetic"].groupby("n")
fig, ax = plt.subplots(1, 2, figsize=(2 * COL, 2.0))
med = syn6[["g_bigm", "g_persp"]].median()
ax[0].plot(med.index, med.g_bigm, label="big-M relaxation", **style(0))
ax[0].plot(med.index, med.g_persp, label="perspective relaxation", **style(1))
ax[0].set_xscale("log"); ax[0].set_yscale("log")
ax[0].set_xlabel("number of assets $n$"); ax[0].set_ylabel("root gap to optimum [bp]")
ax[0].set_title("(a) strength of the continuous relaxation", fontsize=8); ax[0].legend()
labels = {"A": "A: big-M, dense $\\Sigma$", "B": "B: big-M, $\\Sigma=D+GG^\\top$",
          "C": "C: perspective, $\\Sigma=D+GG^\\top$", "D": "D: C + RRLS warm start"}
for i, k in enumerate("ABCD"):
    tm = syn6[f"t_{k}"].median()
    ax[1].plot(tm.index, tm.values, label=labels[k], **style(i))
ax[1].set_xscale("log"); ax[1].set_yscale("log")
ax[1].set_xlabel("number of assets $n$"); ax[1].set_ylabel("SCIP time [s] (median)")
ax[1].set_title("(b) branch-and-bound time", fontsize=8)
ax[1].set_ylim(top=ax[1].get_ylim()[1] * 30); ax[1].legend(fontsize=6, loc="upper left", ncol=2, handlelength=1.5)
fig.savefig(os.path.join(FIG, "fig_persp.pdf")); plt.close(fig)

def fmt(x, nd=1):
    return "--" if not np.isfinite(x) else f"{x:.{nd}f}"
lines = []
for (st, n, K), g in e6.groupby(["set", "n", "K"]):
    name = f"Real, $K$={K}" if st == "real" else f"Synth., $n$={n}"
    lines.append((0 if st == "real" else 1, n if st == "synthetic" else K,
        f"{name} & {len(g)} & {fmt(g.g_bigm.median())} & {fmt(g.g_persp.median())} & {fmt(g.closed.median(), 0)} & "
        f"{fmt(g.t_A.median(), 2)} & {fmt(g.t_B.median(), 2) if 't_B' in g and g.t_B.notna().any() else '--'} & "
        f"{fmt(g.t_C.median(), 2)} & {fmt(g.t_D.median(), 2) if 't_D' in g and g.t_D.notna().any() else '--'} & "
        f"{fmt(g.nodes_A.median(), 0)} & {fmt(g.nodes_C.median(), 0)} & "
        f"{fmt(g.rrls_true.max())} & {fmt(g.rrls_cert_persp.median())} & {fmt(g.rrls_cert_bigm.median())}\\\\"))
lines.sort()
out = []
for i, l in enumerate(lines):
    if i > 0 and l[0] != lines[i - 1][0]:
        out.append(r"\midrule")
    out.append(l[2])
open(os.path.join(TAB, "e6.tex"), "w").write("\n".join(out))
syn = e6[e6.set == "synthetic"]
with open(os.path.join(TAB, "macros.tex"), "a") as f:
    f.write(f"\\newcommand{{\\perspClosedReal}}{{{e6[e6.set == 'real'].closed.median():.0f}}}\n")
    f.write(f"\\newcommand{{\\perspClosedSyn}}{{{syn.closed.median():.0f}}}\n")
print("E6 figure and table written")
fail = syn[syn.rrls_true > 1.0]
big = fail[fail.n == fail.n.max()] if len(fail) else fail
with open(os.path.join(TAB, "macros.tex"), "a") as f:
    f.write(f"\\newcommand{{\\RrlsFailN}}{{{len(big)}}}\n")
    f.write(f"\\newcommand{{\\RrlsFailCert}}{{{big.rrls_cert_persp.max() if len(big) else float('nan'):.1f}}}\n")
    f.write(f"\\newcommand{{\\RrlsFailTrue}}{{{big.rrls_true.max() if len(big) else float('nan'):.1f}}}\n")
sp = syn.groupby("n")[["t_A", "t_B", "t_C", "t_D"]].median()
print("A/B speed-up by n:", (sp.t_A / sp.t_B).round(1).to_dict())
print("C/B by n:", (sp.t_C / sp.t_B).round(1).to_dict(), " D/C:", (syn.t_D / syn.t_C).median().round(2))
cm = syn.groupby("n")[["rrls_cert_persp", "rrls_cert_bigm"]].median()
print("certificate reduction by n:", (1 - cm.rrls_cert_persp / cm.rrls_cert_bigm).round(2).to_dict())
print("d share by n:", syn.groupby("n").d_share.median().round(2).to_dict())
red = (1 - cm.rrls_cert_persp / cm.rrls_cert_bigm)[cm.index <= 500]
with open(os.path.join(TAB, "macros.tex"), "a") as f:
    f.write(f"\\newcommand{{\\CertRed}}{{{100*red.min():.0f}--{100*red.max():.0f}\\%}}\n")
