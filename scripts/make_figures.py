"""Reproduce Figures 1 and 2 of the manuscript from the result files.

Usage (from the repository root):
    python scripts/make_figures.py
Writes figures/fig1_simulation_error.png and figures/fig2_application.png.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, "results", "simulation", "summary.csv")
APP = os.path.join(ROOT, "results", "application")
OUT = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)

INK, MUTED, GRID = "#1a1a1a", "#555555", "#e2e2e2"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
})

# ---------------------------------------------------------------- Figure 1
s = pd.read_csv(SIM)
rules = [  # method, label, colour, marker, linestyle, linewidth, z-order
    ("P-Holm", "Proposed (Holm)", "#2a78d6", "o", "-", 2.6, 5),
    ("C-Best", "Most accurate on test set", "#eb6834", "s", "--", 1.5, 4),
    ("C-1SE", "One-standard-error rule", "#0bb48c", "^", "-", 1.5, 3),
    ("C-NS", "No significant difference", "#eda100", "D", "-", 1.5, 3),
    ("C-MCS", "Model confidence set", "#ec7fae", "v", "-", 1.5, 3),
]
titles = {"S1": "S1: linear signal", "S2": "S2: moderate non-linearity",
          "S3": "S3: strong non-linearity"}
ns = [1000, 5000, 20000]
mx = s.groupby(["shape", "n", "method"])["err_best"].max()

fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.9), sharey=True)
for ax, shape in zip(axes, ["S1", "S2", "S3"]):
    for m, lab, col, mk, ls, lw, z in rules:
        y = [mx[(shape, n, m)] for n in ns]
        ax.plot(range(3), y, ls, color=col, marker=mk, lw=lw, ms=5,
                mec="white", mew=0.6, zorder=z, label=lab)
    ax.axhline(0.05, color=MUTED, ls=":", lw=0.9, zorder=1)
    ax.set_xticks(range(3), [f"{n:,}" for n in ns])
    ax.set_xlim(-0.15, 2.15)
    ax.set_ylim(-0.03, 1.0)
    ax.set_title(titles[shape], loc="left", fontweight="bold", fontsize=8.5)
    ax.set_xlabel("Total sample size n")
axes[0].set_ylabel("Maximum error rate\n(inadequate model chosen)")
axes[0].text(1.95, 0.62, "dotted line: α = 0.05", ha="right",
             color=MUTED, fontsize=7.5)
handles = [Line2D([], [], color=c, marker=mk, ls=ls, lw=lw, ms=5, mec="white")
           for _, _, c, mk, ls, lw, _ in rules]
fig.legend(handles, [r[1] for r in rules], loc="lower center", ncol=3,
           frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0.13, 1, 1))
fig.savefig(os.path.join(OUT, "fig1_simulation_error.png"), dpi=300)
plt.close(fig)

# ---------------------------------------------------------------- Figure 2
runs = pd.read_csv(os.path.join(APP, "runs.csv"))
sel = pd.read_csv(os.path.join(APP, "selections.csv"))
names = {"german_credit": "German Credit", "telco_churn": "Telco Churn",
         "bank_marketing": "Bank Marketing", "online_shoppers": "Online Shoppers",
         "credit_default": "Credit Card Default",
         "give_me_credit": "Give Me Some Credit"}
agg = (runs.assign(dev_wh=runs.dev_kwh * 1000)
           .groupby(["dataset", "model"])[["dev_wh", "test_auc"]].mean())
p = sel[(sel.rule == "Proposed (Holm)") & (sel.metric == "AUC")
        & np.isclose(sel.margin, 0.01)]
modal = p.groupby("dataset")["selected"].agg(lambda v: v.value_counts().idxmax())
# label offsets (points); labels placed below-right where they would collide
below = {("german_credit", "LGBM"), ("bank_marketing", "LGBM"),
         ("online_shoppers", "LGBM"), ("credit_default", "LGBM"),
         ("give_me_credit", "LGBM")}
left = {("german_credit", "LR")}
right = {("credit_default", "MLP")}

fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.6))
for ax, ds in zip(axes.flat, names):
    d = agg.loc[ds]
    for mdl, row in d.iterrows():
        chosen = mdl == modal[ds]
        ax.scatter(row.dev_wh, row.test_auc, s=40 if chosen else 18,
                   color="#2a78d6" if chosen else "#999999",
                   edgecolor="white", lw=0.6, zorder=3 if chosen else 2)
        if (ds, mdl) in below:
            off, ha = (5, -14), "left"
        elif (ds, mdl) in right:
            off, ha = (6, -3), "left"
        elif (ds, mdl) in left:
            off, ha = (-6, 5), "right"
        else:
            off, ha = (5, 5), "left"
        ax.annotate(mdl, (row.dev_wh, row.test_auc), xytext=off,
                    textcoords="offset points", ha=ha, fontsize=7.5,
                    color=INK, fontweight="bold" if chosen else "normal")
    ax.set_xscale("log")
    lo, hi = d.dev_wh.min(), d.dev_wh.max()
    ax.set_xlim(lo / 3.5, hi * 3)
    span = d.test_auc.max() - d.test_auc.min()
    ax.set_ylim(d.test_auc.min() - 0.12 * span, d.test_auc.max() + 0.12 * span)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_title(names[ds], loc="left", fontweight="bold", fontsize=9.5)
for ax in axes[:, 0]:
    ax.set_ylabel("Mean test AUC")
fig.supxlabel("Development energy (tuning + final training), Wh, log scale",
              fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_application.png"), dpi=300)
plt.close(fig)
print("Figures written to", OUT)
