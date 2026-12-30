"""Merge the parts of run_new.py and compare with the best baseline (effect and bootstrap as in tost_holm.py; no Holm here).
Usage: python merge_new.py <parts_dir> <out_dir>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
r, o = map(Path, sys.argv[1:3]); rng = np.random.default_rng(11); S = []
for n, ns in (("Bogota", 15), ("London", 20), ("Oslo", 13), ("HongKong", 18), ("Portland", 17)):
    p = pd.concat([pd.read_parquet(f) for f in sorted(r.glob(f"pred_{n}_*.parquet"))]); p["tag"] = n
    a = pd.concat([pd.read_csv(f) for f in sorted(r.glob(f"per_station_{n}_*.csv"))]); a["tag"] = n
    assert p.station.nunique() == ns and not p.duplicated(["station", "model", "seed", "t"]).any()
    p.to_parquet(o/f"pred_{n}.parquet", index=False); a.to_csv(o/f"per_station_{n}.csv", index=False)
    B = pd.read_csv(r/f"baselines_{n}.csv").merge(pd.read_csv(r/f"kriging_{n}.csv")[["station", "rmse_kriging"]], on="station").set_index("station")
    B.to_csv(o/f"baselines_{n}.csv")
    # cross-check: mean baseline recomputed from the prediction file
    q = p[(p.model == "Ridge") & (p.seed == 42)]; c = q.groupby("station").apply(lambda g: np.sqrt(((g.y - g.net_mean) ** 2).mean()))
    assert np.allclose(c, B.rmse_networkmean.reindex(c.index), rtol=1e-6)
    m = a[a.setting != "no-training"].groupby(["model", "setting", "station"]).rmse.mean().unstack("station")
    base = B[[x for x in B if x.startswith("rmse_")]]; best = base.mean().idxmin()
    print(n, "best", best, base.mean().round(2).to_dict())
    for k in ("Ridge", "LightGBM", "MLP"):
        un, se = m.loc[(k, "unseen")], m.loc[(k, "seen")]; e = (un / B[best] - 1).values
        b = e[rng.integers(0, ns, (5000, ns))].mean(1)
        S.append(dict(network=n, model=k, rmse_seen=se.mean(), rmse_unseen=un.mean(), penalty_pct=100*(un/se-1).mean(), best_baseline=best[5:], rmse_best=B[best].mean(),
                      vs_best_pct=100*e.mean(), ci95_lo=100*np.percentile(b, 2.5), ci95_hi=100*np.percentile(b, 97.5), stations_better=int((e < 0).sum()), n=ns))
S = pd.DataFrame(S); S.to_csv(o/"summary_new_networks.csv", index=False); print(S.round(2).to_string())
