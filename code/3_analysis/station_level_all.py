"""Station-level mixed model and detection of days above 35 ug/m3 over the 12 networks.
First seven networks: rows of station_level_data.csv and exceedance.csv (from station_level.py, exceedance.py); five newest: computed here with the same definitions.
Usage: AIR_DATA=... python station_level_all.py <dir of merge_new.py output> <out_dir>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "2_models")); import group_out_lib as G
old = Path(__file__).resolve().parent.parent.parent / "results/7_station_level_and_high_days"; res, out = map(Path, sys.argv[1:3]); out.mkdir(parents=True, exist_ok=True)
NEW = ["Bogota", "London", "Oslo", "HongKong", "Portland"]
F, E = [], []
for net in NEW:
    df, met, split = G.load(net); w = df[df.t < split].pivot(index="t", columns="station", values="PM2.5")
    M = pd.read_csv(res/f"per_station_{net}.csv"); B = pd.read_csv(res/f"baselines_{net}.csv").set_index("station")
    gp = {}
    for m in ["Ridge", "LightGBM", "MLP"]:
        x = M[M.model == m].groupby(["station", "setting"]).rmse.mean().unstack(); gp[m] = 100 * (x.unseen / x.seen - 1)
    for s in w.columns:
        oth = w.drop(columns=s).mean(axis=1); ok = w[s].notna() & oth.notna()
        for m in ["Ridge", "LightGBM"]:
            F.append({"network": net, "station": s, "n_stations": w.shape[1], "corr_net": float(np.corrcoef(w[s][ok], oth[ok])[0, 1]),
                      "level_dev": float(abs(w[s].mean() / w.drop(columns=s).stack().mean() - 1)), "gap_pct": gp[m][s], "nearest_km": B.nearest_km[s], "model": m})
    d = pd.read_parquet(res/f"pred_{net}.parquet"); d = d[(d.model == "LightGBM") & (d.seed == 42)].copy(); d["day"] = pd.to_datetime(d.t).dt.floor("D")
    day = d.groupby(["station", "day"]).agg(n=("y", "size"), y=("y", "mean"), seen=("p_seen", "mean"), unseen=("p_unseen", "mean"), nm=("net_mean", "mean")); day = day[day.n >= 18]; obs = day.y > 35
    r = {"network": net, "station_days": len(day), "exceed_days": int(obs.sum())}
    for k, c in (("seen", "p_seen"), ("unseen", "p_unseen"), ("nm", "net_mean")):
        p = day[k] > 35; r[f"recall_{k}"] = (p & obs).sum() / max(1, obs.sum()); r[f"false_alarm_{k}"] = (p & ~obs).sum() / max(1, (~obs).sum())
        r[f"mae_{k}"] = float((d.y - d[c]).abs().mean()); r[f"bias_{k}"] = float((d[c] - d.y).mean())
    E.append(r)
def model(J):
    R = []
    for m in ["Ridge", "LightGBM"]:
        d = J[J.model == m].copy()
        for v in ["corr_net", "level_dev"]: d[v + "_z"] = (d[v] - d[v].mean()) / d[v].std()
        f = smf.mixedlm("gap_pct ~ corr_net_z + level_dev_z", d, groups=d["network"]).fit(reml=True); ci = f.conf_int()
        for t in ["corr_net_z", "level_dev_z"]: R.append({"model": m, "term": t, "coef": f.params[t], "lo": ci.loc[t, 0], "hi": ci.loc[t, 1], "p": f.pvalues[t], "n": len(d)})
        for v in ["corr_net", "level_dev", "nearest_km"]:
            e = d.dropna(subset=[v]); rho, p = spearmanr(e[v], e.gap_pct); R.append({"model": m, "term": "spearman_" + v, "coef": rho, "p": p, "n": len(e)})
    return pd.DataFrame(R)
J0 = pd.read_csv(old/"station_level_data.csv"); J0 = J0[~J0.network.isin(NEW)]; ref = pd.read_csv(old/"station_level_results_7networks.csv")
chk = model(J0).merge(ref, on=["model", "term"]); print("reproduces the published 82-station model:", bool(np.allclose(chk.coef, chk.coef_pct_per_sd, atol=1e-4)))
J = pd.concat([J0, pd.DataFrame(F)]); J.to_csv(out/"station_level_data.csv", index=False); R = model(J); R.to_csv(out/"station_level_results.csv", index=False); print(R.round(3).to_string())
X0 = pd.read_csv(old/"exceedance.csv").drop(columns=[f"{a}_{b}" for a in ("recall", "false_alarm") for b in ("NetworkMedian", "Nearest", "IDW", "Kriging")], errors="ignore"); X = pd.concat([X0[~X0.network.isin(NEW)], pd.DataFrame(E)]); X.to_csv(out/"exceedance.csv", index=False); print(X[["network", "station_days", "exceed_days", "recall_seen", "recall_unseen", "recall_nm", "false_alarm_unseen", "false_alarm_nm"]].round(3).to_string())
