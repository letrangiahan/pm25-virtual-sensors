"""Usage: python gnn_compare.py <pred_dir> <strict_rmse_per_station.csv> <dl_rmse_per_station.csv> <splearn_per_station.csv> <out>
Penalty and Holm tests of the GNNs, as in GNN_PROTOCOL.md. Networks that are not finished are skipped."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
pred, out = Path(sys.argv[1]), Path(sys.argv[5]); out.mkdir(parents=True, exist_ok=True)
ref, dl, sp = (pd.read_csv(f) for f in sys.argv[2:5])
NETS = ["Seoul", "Slovenia", "Beijing", "Hyderabad", "Delhi", "Bengaluru", "HCMC", "London", "HongKong", "Bogota", "Oslo", "Portland"]
GN, BASE, DLM, TAB = ["GCN", "GAT", "GAT-24h"], ["NetworkMean", "NetworkMedian", "IDW", "Kriging"], ["LSTM", "BiLSTM", "GRU"], ["Ridge", "LightGBM", "MLP"]
B, MARGIN = 5000, 0.02
rng = np.random.default_rng(11)
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[j])); adj[j] = run
    return adj
def boot(x): return x[rng.integers(0, len(x), (B, len(x)))].mean(1)
c = [k for k in sp.columns if k.startswith("LightGBM|+sp|")]
sp = sp.assign(sp=sp["LightGBM|+sp"] if "LightGBM|+sp" in sp else sp[c].mean(axis=1))
S, T, per, runs = [], [], [], []
for net in NETS:
    R = ref[ref.network == net].set_index("station")
    fs = [pred / f"{net}__{s}.parquet" for s in ["SEEN", *R.index]]
    if R.empty or not all(f.exists() for f in fs):
        print("skipped:", net); continue
    d = pd.concat([pd.read_parquet(f) for f in fs]); d["se"] = (d.p - d.y) ** 2
    r = d.groupby(["network", "station", "model", "setting", "seed"]).agg(n=("y", "size"), mse=("se", "mean"), epochs=("epochs", "first"), val_mse=("val_mse", "first")).reset_index()
    r["rmse"] = np.sqrt(r.mse); runs.append(r)
    m = r.groupby(["station", "model", "setting"]).rmse.mean().unstack(["model", "setting"])
    q = d[(d.setting == "unseen") & (d.model == "GCN") & (d.seed == 42)]
    nm = np.sqrt(((q.y - q.net_mean) ** 2).groupby(q.station).mean())
    assert np.allclose(nm.reindex(R.index), R.NetworkMean), net
    X = R[BASE + TAB].join(dl[dl.network == net].set_index("station")[DLM]).join(sp[sp.network == net].set_index("station")["sp"].rename("LightGBM+sp"))
    best = X[BASE].mean().idxmin()
    for g in GN:
        X[g], X[g + "_seen"] = m[(g, "unseen")].reindex(R.index), m[(g, "seen")].reindex(R.index)
        pen, bb = (100 * (X[g] / X[g + "_seen"] - 1)).values, (100 * (X[g] / X[best] - 1)).values
        a, b = np.percentile(boot(pen), [2.5, 97.5]), np.percentile(boot(bb), [2.5, 97.5])
        S.append(dict(network=net, model=g, n_stations=len(X), rmse_seen=X[g + "_seen"].mean(), rmse_unseen=X[g].mean(), penalty_pct=pen.mean(), penalty_lo=a[0], penalty_hi=a[1],
                      best_baseline=best, vs_best_pct=bb.mean(), vs_best_lo=b[0], vs_best_hi=b[1], stations_better=int((bb < 0).sum()),
                      seed_sd=r[(r.model == g) & (r.setting == "unseen")].groupby("seed").rmse.mean().std(), **{f"rmse_{k}": X[k].mean() for k in BASE + TAB + DLM + ["LightGBM+sp"]}))
        for fam, rf in [("primary", k) for k in sorted({"NetworkMedian", best})] + [("secondary", k) for k in ["Kriging", "GRU", "LightGBM+sp"]]:
            if X[rf].isna().any(): print("missing", net, rf); continue
            e = (X[g] / X[rf] - 1).values; bt = boot(e); tail = lambda z: (z.sum() + 1) / (B + 1)
            T.append(dict(family=fam, network=net, model=g, reference=rf, ref_is_best=rf == best, effect_pct=100 * e.mean(), lo=100 * np.percentile(bt, 2.5), hi=100 * np.percentile(bt, 97.5),
                          stations_better=int((e < 0).sum()), n_stations=len(e), p_diff=min(1, 2 * min(tail(bt <= 0), tail(bt >= 0))), p_tost=max(tail(bt <= -MARGIN), tail(bt >= MARGIN))))
    per.append(X.assign(network=net).reset_index())
S, T = pd.DataFrame(S), pd.DataFrame(T)
for f, k in T.groupby("family").groups.items():
    T.loc[k, "p_diff_holm"], T.loc[k, "p_tost_holm"] = holm(T.loc[k, "p_diff"]), holm(T.loc[k, "p_tost"])
T["verdict"] = np.select([T.p_tost_holm < .05, (T.p_diff_holm < .05) & (T.effect_pct < 0), (T.p_diff_holm < .05) & (T.effect_pct > 0)], ["equivalent", "better", "worse"], "inconclusive")
S.to_csv(out / "gnn_summary.csv", index=False); T.to_csv(out / "gnn_tests.csv", index=False)
pd.concat(per).to_csv(out / "gnn_rmse_per_station.csv", index=False); pd.concat(runs).to_csv(out / "gnn_runs.csv", index=False)
pd.set_option("display.width", 260, "display.max_columns", 50, "display.max_rows", 500)
print(S.round(2).T.to_string()); print(T.round(3).to_string())
print(T.groupby(["family", "reference", "ref_is_best"]).verdict.value_counts().unstack(fill_value=0)); print("best-baseline comparisons:", T[(T.family == "primary") & T.ref_is_best].verdict.value_counts().to_dict())
