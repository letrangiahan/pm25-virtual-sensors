"""MAE at unseen stations against the best baseline by MAE: station bootstrap (5,000), Holm within two families
(72 comparisons: tabular and recurrent models; 36 comparisons: graph models).  Usage: python mae_tests.py <out.csv>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
M = pd.read_csv(HERE.parent.parent/'results/1_one_station_hidden/mae_bias_per_station.csv')
N = ["Seoul", "Slovenia", "Beijing", "Hyderabad", "Delhi", "Bengaluru", "HCMC", "London", "HongKong", "Bogota", "Oslo", "Portland"]
BASE = ["NetworkMean", "NetworkMedian", "Nearest", "IDW", "Kriging"]
def holm(p):
    p = np.asarray(p, float); o = p.argsort(); a = np.empty(len(p)); r = 0
    for i, j in enumerate(o): r = max(r, min(1, (len(p) - i) * p[j])); a[j] = r
    return a
OLD, GNN = ["Ridge", "LightGBM", "MLP", "LSTM", "BiLSTM", "GRU"], ["GCN", "GAT", "GAT-24h"]
R = []
for fam, keep, models in (("tabular and recurrent", OLD, OLD), ("graph", GNN, OLD + GNN)):      # the graph tests were run in one pass with the other six models
    g = np.random.default_rng(5); t = []
    for n in N:
        x = M[M.network == n].pivot(index="station", columns="model", values="mae"); b = x[BASE].mean().idxmin()
        for m in models:
            z = (x[m] / x[b] - 1).values; s = z[g.integers(0, len(z), (5000, len(z)))].mean(1); c = lambda q: (q.sum() + 1) / 5001
            t.append(dict(family=fam, network=n, model=m, best_baseline=b, mae_model=x[m].mean(), mae_baseline=x[b].mean(), effect_pct=100 * z.mean(), p=min(1, 2 * min(c(s <= 0), c(s >= 0)))))
    t = pd.DataFrame(t); t = t[t.model.isin(keep)].reset_index(drop=True); t["p_holm"] = holm(t.p); t["verdict"] = np.where(t.p_holm < .05, np.where(t.effect_pct > 0, "worse", "better"), "inconclusive"); R.append(t)
R = pd.concat(R); R.to_csv(sys.argv[1], index=False); print(R.groupby("family").verdict.value_counts())
