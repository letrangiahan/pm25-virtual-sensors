#!/usr/bin/env python3
"""Seen/unseen penalty and Holm-corrected tests of LSTM, BiLSTM and GRU (same measures as tost_holm.py / analyze_full.py).
Usage: python dl_compare.py <pred_dir of dl_sequence.py> <strict_rmse_per_station.csv> <out_dir>
Only networks for which every station and the seen models are finished are used."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

pred, ref, out = Path(sys.argv[1]), pd.read_csv(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
NETS = ["Seoul", "Slovenia", "Beijing", "Hyderabad", "Delhi", "Bengaluru", "HCMC", "London", "HongKong", "Bogota", "Oslo", "Portland"]
DL, OLD, BASE = ["LSTM", "BiLSTM", "GRU"], ["Ridge", "LightGBM", "MLP"], ["NetworkMean", "NetworkMedian", "IDW", "Kriging"]
MARGIN, B = 0.02, 5000
rng = np.random.default_rng(11)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j])); adj[j] = run
    return adj


def ci(x):
    b = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return np.percentile(b, [2.5, 97.5])


per, summ, tests, runs = [], [], [], []
for net in NETS:
    R = ref[ref.network == net].set_index("station")
    files = [pred / f"{net}__{s}.parquet" for s in ["SEEN", *R.index]]
    if not all(f.exists() for f in files):
        print("skipped (not finished):", net); continue
    d = pd.concat([pd.read_parquet(f) for f in files])
    d["se"] = (d.p - d.y) ** 2
    d["high"] = d.y > {"Beijing": 75, "Seoul": 35, "Delhi": 75, "HCMC": 50, "Slovenia": 35, "Bengaluru": 60, "Hyderabad": 60}.get(net, 35)
    d["bias"] = d.p - d.y
    k = ["network", "station", "model", "setting", "seed"]
    g = d.groupby(k)
    r = g.agg(n=("y", "size"), rmse=("se", lambda x: np.sqrt(x.mean())), bias=("bias", "mean"), epochs=("epochs", "first"),
              fit_seconds=("fit_seconds", "first")).reset_index()
    h = d[d.high].groupby(k).agg(n_high=("y", "size"), mae_high=("bias", lambda x: x.abs().mean()), bias_high=("bias", "mean")).reset_index()
    r = r.merge(h, on=k, how="left"); runs.append(r)
    m = r.groupby(["station", "model", "setting"]).rmse.mean().unstack(["model", "setting"])
    # consistency: same rows as the published baseline table
    chk = d[(d.setting == "unseen") & (d.model == "LSTM") & (d.seed == d.seed.min())]
    nm = chk.groupby("station")[["y", "net_mean"]].apply(lambda x: np.sqrt(((x.y - x.net_mean) ** 2).mean()))
    assert np.allclose(nm.reindex(R.index), R.NetworkMean), net
    T = R[[c for c in BASE + OLD if R[c].notna().all()]].copy()
    bases = [c for c in BASE if c in T]
    best = min(bases, key=lambda c: T[c].mean())
    for q in DL:
        s, u = m[(q, "seen")].reindex(R.index), m[(q, "unseen")].reindex(R.index)
        T[q], T[q + "_seen"] = u, s
        gap, nmr = (100 * (u / s - 1)).values, (100 * (u / R.NetworkMean - 1)).values
        sd = r[(r.model == q) & (r.setting == "unseen")].groupby("seed").rmse.mean().std()
        summ.append({"network": net, "model": q, "n_stations": len(R), "rmse_seen": s.mean(), "rmse_unseen": u.mean(),
                     "seed_sd_unseen": sd, "penalty_pct": gap.mean(), "penalty_lo": ci(gap)[0], "penalty_hi": ci(gap)[1],
                     "worst_station": R.index[gap.argmax()], "worst_penalty_pct": gap.max(), "vs_mean_pct": nmr.mean(),
                     "vs_mean_lo": ci(nmr)[0], "vs_mean_hi": ci(nmr)[1], "best_baseline": best, "rmse_best_baseline": T[best].mean(),
                     **{f"rmse_{c}": T[c].mean() for c in OLD}})
    for q in DL + OLD:
        for rf in sorted({"NetworkMedian", best}):
            rel = (T[q] / T[rf] - 1).values
            bt = rel[rng.integers(0, len(rel), (B, len(rel)))].mean(1)
            tail = lambda c: (np.sum(c) + 1) / (B + 1)
            tests.append({"network": net, "n_stations": len(rel), "model": q, "reference": rf, "ref_is_best": rf == best,
                          "effect_pct": 100 * rel.mean(), "ci95_lo": 100 * np.percentile(bt, 2.5), "ci95_hi": 100 * np.percentile(bt, 97.5),
                          "stations_better": int((rel < 0).sum()), "pooled_pct": 100 * (T[q].mean() / T[rf].mean() - 1),
                          "p_tost": max(tail(bt <= -MARGIN), tail(bt >= MARGIN)), "p_diff": min(1, 2 * min(tail(bt <= 0), tail(bt >= 0)))})
    per.append(T.assign(network=net).reset_index())

R = pd.DataFrame(tests)
for name, k in [("dl", R.model.isin(DL)), ("all6", R.model.notna())]:      # primary family; robustness family
    R.loc[k, f"p_diff_holm_{name}"] = holm(R[k].p_diff)
    R.loc[k, f"p_tost_holm_{name}"] = holm(R[k].p_tost)
    pd_, pt = R[f"p_diff_holm_{name}"], R[f"p_tost_holm_{name}"]
    R[f"verdict_{name}"] = np.where(~k, "", np.select([pt < .05, (pd_ < .05) & (R.effect_pct < 0), (pd_ < .05) & (R.effect_pct > 0)],
                                                       ["equivalent", "better", "worse"], "inconclusive"))
S = pd.DataFrame(summ)
S.to_csv(out / "dl_summary.csv", index=False); R.to_csv(out / "dl_tost_holm.csv", index=False)
pd.concat(per).to_csv(out / "dl_rmse_per_station.csv", index=False); pd.concat(runs).to_csv(out / "dl_runs.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 40)
print(S.round(2).to_string()); print(R.round(3).to_string())
