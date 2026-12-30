"""Summary and Holm tests of the runs without the input "number of reporting stations" (ablation_no_count.py).
Usage: python ablation_summary.py <pred_dir | ablation_runs.csv> <out_dir>
Reads strict_rmse_per_station.csv, dl_runs.csv and per_station_full.csv for the runs with the input."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
N = ["Seoul", "Slovenia", "Beijing", "Hyderabad", "Delhi", "Bengaluru", "HCMC", "London", "HongKong", "Bogota", "Oslo", "Portland"]; B = ["NetworkMean", "NetworkMedian", "IDW", "Kriging"]
ref = pd.read_csv(HERE.parent.parent/'results/1_one_station_hidden/strict_rmse_per_station.csv'); run = pd.read_csv(HERE.parent.parent/'results/2_recurrent_models/dl_runs.csv'); full = pd.read_csv(HERE.parent.parent/'results/1_one_station_hidden/per_station_full.csv')
def rd(f):
    x = pd.read_parquet(f, columns=["network", "station", "model", "seed", "setting", "y", "p"]); x["e"] = (x.p - x.y) ** 2
    return np.sqrt(x.groupby(["network", "station", "model", "setting", "seed"]).e.mean()).rename("rmse").reset_index()
A = pd.concat(map(rd, sorted(src.glob("*.parquet")))) if src.is_dir() else pd.read_csv(src)
A.to_csv(out / "ablation_runs.csv", index=False)
rows, P, g = [], [], np.random.default_rng(9)
for n in N:
    R = ref[ref.network == n].set_index("station"); best = R[B].mean().idxmin()
    for m in ["Ridge", "LightGBM", "MLP", "LSTM", "BiLSTM", "GRU"]:
        a = A[(A.network == n) & (A.model == m)]
        if a.empty: continue
        seeds = sorted(a.seed.unique()); u = a.groupby(["station", "setting"]).rmse.mean().unstack()
        if "unseen" not in u or "seen" not in u or u.unseen.notna().sum() < len(R): print("incomplete", n, m); continue
        o = run[(run.network == n) & (run.model == m) & run.seed.isin(seeds)] if m in ("LSTM", "BiLSTM", "GRU") else full[(full.tag == n) & (full.model == m)]
        o = o.groupby(["station", "setting"]).rmse.mean().unstack().reindex(R.index); u = u.reindex(R.index)
        ci = lambda z: np.percentile(z[g.integers(0, len(z), (5000, len(z)))].mean(1), [2.5, 97.5])
        pn, po = 100 * (u.unseen / u.seen - 1).values, 100 * (o.unseen / o.seen - 1).values
        z = (u.unseen / R[best] - 1).values; bt = z[g.integers(0, len(z), (5000, len(z)))].mean(1); t = lambda c: (c.sum() + 1) / 5001; d = pn - po
        P.append(pd.DataFrame({"network": n, "station": R.index, "model": m, "rmse_seen_with": o.seen.values, "rmse_unseen_with": o.unseen.values, "rmse_seen_without": u.seen.values, "rmse_unseen_without": u.unseen.values}))
        rows.append({"network": n, "model": m, "seeds": len(seeds), "pen_with": po.mean(), "pen_without": pn.mean(), "lo": ci(pn)[0], "hi": ci(pn)[1], "diff": d.mean(), "dlo": ci(d)[0], "dhi": ci(d)[1], "seen_with": o.seen.mean(), "seen_wo": u.seen.mean(),
                     "uns_with": o.unseen.mean(), "uns_wo": u.unseen.mean(), "best": best, "rb": R[best].mean(), "eff": 100 * z.mean(), "eff_with": 100 * (o.unseen / R[best] - 1).mean(), "p": min(1, 2 * min(t(bt <= 0), t(bt >= 0)))})
Q = pd.DataFrame(rows); k = len(Q); o = Q.p.values.argsort(); h = np.empty(k); r = 0
for i, j in enumerate(o): r = max(r, min(1, (k - i) * Q.p[j])); h[j] = r
Q["p_holm"] = h; Q["verdict"] = np.where(h < .05, np.where(Q.eff > 0, "worse", "better"), "inconclusive")
Q.to_csv(out / "ablation_summary.csv", index=False); pd.concat(P).to_csv(out / "ablation_per_station.csv", index=False)
print(k, Q.verdict.value_counts().to_dict()); print(Q.groupby("model")[["pen_with", "pen_without"]].mean().round(2))
