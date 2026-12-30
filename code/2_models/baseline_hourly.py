"""Hourly predictions of the five no-training baselines at every held-out station (needed for MAE, bias and the days above 35 ug/m3).
Usage: AIR_DATA=... python baseline_hourly.py <out_dir> <Net> ...   writes base_<Net>.parquet"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import curve_fit
import group_out_lib as G
src = (Path(__file__).resolve().parent / "group_out.py").read_text()
exec(src[src.index("def dist_matrix"):src.index("def features")])      # kriging functions of group_out.py
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
for net in sys.argv[2:]:
    df, met, split = G.load(net)
    coords = G.coords_for(net)
    W = df.pivot(index="t", columns="station", values="PM2.5"); st = list(W.columns); DM = dist_matrix(st); te = W[W.index >= split]; parts = []
    for i, h in enumerate(st):
        o = [j for j in range(len(st)) if j != i]; os_ = [st[j] for j in o]
        X = te[os_].values; av = ~np.isnan(X); X0 = np.nan_to_num(X); d = DM[i, o]
        vg = fit_variogram(W[W.index < split], os_)
        w = av / d ** 2
        with np.errstate(all="ignore"): idw = (X0 * w).sum(1) / w.sum(1)
        q = np.argsort(d); f = av[:, q].argmax(1); nn = X0[:, q][np.arange(len(X)), f]
        x = pd.DataFrame({"network": net, "station": h, "t": te.index, "y": te[h].values, "NetworkMean": te[os_].mean(axis=1).values,
                          "NetworkMedian": te[os_].median(axis=1).values, "Nearest": nn, "IDW": idw, "Kriging": kriging(d, DM[np.ix_(o, o)], X0, av, vg)})
        parts.append(x[av.any(1) & ~np.isnan(x.y)])
    pd.concat(parts).to_parquet(out / f"base_{net}.parquet", index=False); print(net, flush=True)
