#!/usr/bin/env python3
"""Figure: unseen penalty and learned-vs-best-baseline gap as more stations are hidden.
Usage: python fig_groupout.py group_out_summary.csv out.png"""
import sys

import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

T = pd.read_csv(sys.argv[1])
NETS = ["Seoul", "Slovenia", "London", "HongKong", "Bogota", "Oslo", "Portland", "Beijing", "Hyderabad", "Delhi", "Bengaluru", "HCMC"]
NM = {"HongKong": "Hong Kong", "Bogota": "Bogotá"}
DES = [("loso", "1 station"), ("20%", "20% of stations"), ("50%", "50% of stations"), ("cluster", "spatial cluster")]
COL = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK})
fig, axes = plt.subplots(2, 1, figsize=(6.6, 4.3))
w = 0.2
for k, (ax, title) in enumerate(zip(axes, ["Ridge: unseen vs. seen RMSE (%)",
                                             "Best learned vs. best no-training baseline (%)"])):
    for j, (d, lab) in enumerate(DES):
        vals = []
        for n in NETS:
            r = T[(T.network == n) & (T.design == d)]
            if r.empty:
                vals.append(np.nan); continue
            r = r.iloc[0]
            if k == 0:
                vals.append(r.pen_Ridge)
            else:
                vals.append(100 * (r["rmse_" + r.best_learned] / r["rmse_" + r.best_baseline] - 1))
        x = np.arange(len(NETS)) + (j - 1.5) * w
        ax.bar(x, vals, width=w - 0.02, color=COL[j], label=lab, zorder=3)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(np.arange(len(NETS)), [NM.get(n, n) for n in NETS], rotation=0)
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.set_title(title, loc="left", fontsize=8, color=INK)
axes[0].legend(frameon=False, loc="upper left", fontsize=7, title="Stations hidden", title_fontsize=7)
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=300)
print("ok")
