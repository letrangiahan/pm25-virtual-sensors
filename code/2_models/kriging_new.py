"""Leave-one-station-out ordinary kriging on a new network, with the functions of group_out.py (taken from its source unchanged).
Usage: python kriging_new.py <net_dir> <repo_dir> <out_dir>"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import curve_fit
nd, repo, out = map(Path, sys.argv[1:4]); net = nd.name; out.mkdir(parents=True, exist_ok=True)
sp = importlib.util.spec_from_file_location("rf", repo/"run_full.py"); RF = importlib.util.module_from_spec(sp); sp.loader.exec_module(RF)
s = pd.read_csv(nd/"stations.csv"); coords = dict(zip(s.station_id, zip(s.latitude, s.longitude)))
src = (repo/"group_out.py").read_text(); exec(src[src.index("def dist_matrix"):src.index("def features")])
split = pd.Timestamp(json.loads((nd/"network.json").read_text())["split"])
df = RF.mask_stuck(RF.P.regularize(pd.read_csv(nd/"data.csv", parse_dates=["t"])[["station", "t", "PM2.5"]]), ["PM2.5"])[0]
W = df.pivot(index="t", columns="station", values="PM2.5"); st = list(W.columns); D = dist_matrix(st); te = W[W.index >= split]; r = []
for i, h in enumerate(st):
    o = [j for j in range(len(st)) if j != i]; os_ = [st[j] for j in o]
    vg = fit_variogram(W[W.index < split], os_)
    X = te[os_].values; e = kriging(D[i, o], D[np.ix_(o, o)], np.nan_to_num(X), ~np.isnan(X), vg); y = te[h].values; ok = ~np.isnan(y) & ~np.isnan(e)
    r.append({"network": net, "station": h, "n": int(ok.sum()), "rmse_kriging": float(np.sqrt(np.mean((y[ok] - e[ok]) ** 2))), "nugget": vg[0], "sill": vg[1], "range_km": vg[2]})
R = pd.DataFrame(r); R.to_csv(out/f"kriging_{net}.csv", index=False); print(net, R.rmse_kriging.mean().round(3))
