"""Robustness check: the tabular and recurrent models tested as one family of 126 comparisons (12 networks), Holm, station bootstrap with 200,000 resamples.
Usage: python pooled_tests.py <out.csv>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
D = pd.read_csv(HERE.parent.parent/'results/2_recurrent_models/dl_rmse_per_station.csv'); B = 200000; g = np.random.default_rng(1)
N = ["Seoul", "Slovenia", "Beijing", "Hyderabad", "Delhi", "Bengaluru", "HCMC", "London", "HongKong", "Bogota", "Oslo", "Portland"]
def holm(p):
    p = np.asarray(p, float); o = p.argsort(); a = np.empty(len(p)); r = 0
    for i, j in enumerate(o): r = max(r, min(1, (len(p) - i) * p[j])); a[j] = r
    return a
R = []
for n in N:
    T = D[D.network == n]; best = min(["NetworkMean", "NetworkMedian", "IDW", "Kriging"], key=lambda c: T[c].mean())
    for m in ["LSTM", "BiLSTM", "GRU", "Ridge", "LightGBM", "MLP"]:
        for ref in sorted({"NetworkMedian", best}):
            x = (T[m] / T[ref] - 1).values
            s = np.concatenate([x[g.integers(0, len(x), (20000, len(x)))].mean(1) for _ in range(B // 20000)]); c = lambda q: (q.sum() + 1) / (B + 1)
            R.append(dict(network=n, model=m, reference=ref, ref_is_best=ref == best, effect_pct=100 * x.mean(), p=min(1, 2 * min(c(s <= 0), c(s >= 0)))))
R = pd.DataFrame(R); R["p_holm"] = holm(R.p); R["verdict"] = np.where(R.p_holm < .05, np.where(R.effect_pct > 0, "worse", "better"), "inconclusive")
R.to_csv(sys.argv[1], index=False); print(len(R), "against the best baseline:", R[R.ref_is_best].verdict.value_counts().to_dict())
