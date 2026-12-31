"""Post-hoc check, added after all results were known: exact sign-flip test instead of the station bootstrap.
For each network and model, the mean over stations of RMSE_model / RMSE_reference - 1 is compared with its values when the
signs of the stations are flipped (all 2^n flips up to 13 stations, otherwise 100,000 random flips). References: network median
and best baseline. Holm correction over the 63 comparisons of each family (tabular, recurrent, graph).
Usage: python sign_flip_tests.py <out.csv>"""
import itertools, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
KEY = ["network", "station"]
D = pd.read_csv(HERE.parent.parent/'results/2_recurrent_models/dl_rmse_per_station.csv').set_index(KEY).join(pd.read_csv(HERE.parent.parent/'results/3_graph_models/gnn_rmse_per_station.csv').set_index(KEY)[["GCN", "GAT", "GAT-24h"]])
assert D.notna().all().all()
FAMILIES = {"tabular": ["Ridge", "LightGBM", "MLP"], "recurrent": ["LSTM", "BiLSTM", "GRU"], "graph": ["GCN", "GAT", "GAT-24h"]}
def holm(p):
    p = np.asarray(p, float); o = p.argsort(); a = np.empty(len(p)); r = 0
    for i, j in enumerate(o): r = max(r, min(1, (len(p) - i) * p[j])); a[j] = r
    return a
g = np.random.default_rng(0); R = []
for fam, models in FAMILIES.items():
    rows = []
    for n, x in D.groupby("network", sort=False):
        k = len(x); best = x[["NetworkMean", "NetworkMedian", "IDW", "Kriging"]].mean().idxmin()
        S = np.array(list(itertools.product([1, -1], repeat=k))) if k <= 13 else np.vstack([np.ones(k), g.choice([1, -1], (100000, k))])
        for m in models:
            for ref in sorted({best, "NetworkMedian"}):
                e = (x[m] / x[ref] - 1).values
                rows.append(dict(family=fam, network=n, stations=k, model=m, reference=ref, ref_is_best=ref == best, effect_pct=100 * e.mean(),
                                 p=(np.abs(S @ e / k) >= abs(e.mean()) - 1e-12).mean()))
    q = pd.DataFrame(rows); q["p_holm"] = holm(q.p); R.append(q)
R = pd.concat(R, ignore_index=True)
R["verdict"] = np.where(R.p_holm < .05, np.where(R.effect_pct > 0, "worse", "better"), "inconclusive")
R.to_csv(sys.argv[1], index=False)
print(R[R.ref_is_best].groupby(["family", "verdict"]).size().to_string())
