"""RMSE, MAE and bias per unseen station of the nine learned models and five baselines (mean over seeds), and days above 35 ug/m3 for the baselines.
Usage: python mae_bias.py <baseline_hourly dir> <recurrent pred dir> <gnn pred dir> <out_dir> <Net> ...
Reads per_station_full.csv. Writes mae_bias_per_station.csv and exceedance_baselines.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
base, dl, gnn, out = map(Path, sys.argv[1:5]); nets = sys.argv[5:]; out.mkdir(parents=True, exist_ok=True)
B = ["NetworkMean", "NetworkMedian", "Nearest", "IDW", "Kriging"]
r = pd.read_csv(HERE.parent.parent/'results/1_one_station_hidden/per_station_full.csv'); r = r[r.tag.isin(nets) & r.model.isin(["Ridge", "LightGBM", "MLP"]) & (r.setting == "unseen")].rename(columns={"tag": "network"})
T, E = [r.groupby(["network", "station", "model"])[["rmse", "mae", "bias"]].mean().reset_index()], []
K = ["network", "station", "model"]
def score(d):
    d = d.assign(e=d.p - d.y); g = d.assign(s=d.e ** 2, a=d.e.abs()).groupby(K + ["seed"])[["s", "a", "e"]].mean()
    g = pd.DataFrame({"rmse": np.sqrt(g.s), "mae": g.a, "bias": g.e}); return g.groupby(K).mean().reset_index()
for n in nets:
    for folder in (dl, gnn):
        for f in folder.glob(f"{n}__*.parquet"):
            if not f.stem.endswith("__SEEN"): T.append(score(pd.read_parquet(f, columns=K + ["seed", "y", "p"])))
    b = pd.read_parquet(base / f"base_{n}.parquet")
    for m in B: T.append(score(pd.DataFrame({"network": n, "station": b.station, "model": m, "seed": 0, "y": b.y, "p": b[m]})))
    g = b.assign(day=b.t.dt.floor("D")).groupby(["station", "day"]); a = g[["y"] + B].mean(); a = a[g.size() >= 18]; o = a.y > 35
    e = {"network": n, "station_days": len(a), "exceed_days": int(o.sum())}
    for m in B: p = a[m] > 35; e["recall_" + m] = (p & o).sum() / max(1, o.sum()); e["false_alarm_" + m] = (p & ~o).sum() / (~o).sum()
    E.append(e); print(n, flush=True)
pd.concat(T).to_csv(out / "mae_bias_per_station.csv", index=False); pd.DataFrame(E).to_csv(out / "exceedance_baselines.csv", index=False)
