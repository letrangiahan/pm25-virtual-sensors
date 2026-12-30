"""Strict leave-one-station-out on a new network: same functions, models and seeds as run_full.py --strict.
Also NetworkMedian, Nearest and IDW, as in baselines_all.py.  Usage: python run_new.py <net_dir> <repo_dir> <out_dir> <mlp_cap> [stations_part k/n]"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd
nd, repo, out, cap = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
k, n = map(int, sys.argv[5].split("/")) if len(sys.argv) > 5 else (0, 1)
sp = importlib.util.spec_from_file_location("rf", repo/"run_full.py"); RF = importlib.util.module_from_spec(sp); sp.loader.exec_module(RF)
P = RF.P; net = nd.name; out.mkdir(parents=True, exist_ok=True)
RF.HIGH.update({"Bogota": 37.0, "London": 35.0, "Oslo": 35.0, "HongKong": 50.0, "Portland": 35.0})
cfg = json.loads((nd/"network.json").read_text()); split, met = pd.Timestamp(cfg["split"]), cfg["met"]
df = P.regularize(pd.read_csv(nd/"data.csv", parse_dates=["t"]))
df, masked = RF.mask_stuck(df, ["PM2.5"] + met)
if k == 0:
    s = pd.read_csv(nd/"stations.csv"); xy = dict(zip(s.station_id, zip(s.latitude, s.longitude)))
    d = RF.add_spatial(df, xy); w = P.build_t2(d, met)[0]; w = w[(w.t >= split)].dropna(subset=["y", "net_mean"])
    rm = lambda c: w.groupby("station").apply(lambda g: float(np.sqrt(np.mean((g.y - g[c]) ** 2))))
    B = pd.DataFrame({"n": w.groupby("station").size(), "rmse_networkmean": rm("net_mean"), "rmse_networkmedian": rm("net_median"), "rmse_nearest": rm("sp_nearest"), "rmse_idw": rm("sp_idw"),
                      "nearest_km": w.groupby("station").sp_dnear.first()}).reset_index(); B.insert(0, "network", net); B.to_csv(out/f"baselines_{net}.csv", index=False)
    print(net, "masked", masked); print(B.drop(columns=["network", "station"]).mean().round(3).to_dict(), flush=True)
# restrict the loop over held-out stations to part k of n; the training data always hold every other station
st = sorted(df.station.unique()); mine = st[k::n]; te_only = df["station"].isin(mine)
orig = P.build_t2
def bt(x, m):
    r, f = orig(x, m)
    if len(x) == len(df): r = r[(r.t < split) | r.station.isin(mine)]     # drop only TEST rows of other parts
    return r, f
P.build_t2 = bt
rows, _ = RF.run_network(net, df, met, split, [42, 43, 44], ["Ridge", "LightGBM", "MLP"], cap, f"{net}_{k}", out, strict=True)
pd.DataFrame(rows).to_csv(out/f"per_station_{net}_{k}.csv", index=False)
