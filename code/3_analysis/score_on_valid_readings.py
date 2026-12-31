"""Seoul with the flagged readings kept: score the same Ridge predictions on all test readings and on the readings with normal
instrument status only. Added after the main results were known.
First: python code/2_models/run_full.py ... --only Seoul_raw --models Ridge --seeds 42 --strict --out <dir>
Usage: python score_on_valid_readings.py <dir>/pred_Seoul_raw.parquet Measurement_info.csv Measurement_station_info.csv <out.csv>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "2_models"))
import pilot4 as P4
p = pd.read_parquet(sys.argv[1])
c = P4.load_seoul_raw(sys.argv[2], sys.argv[3], clean=True)[0].rename(columns={"PM2.5": "yc"})
p = p.merge(c, on=["station", "t"], how="left")
rmse = lambda a, b: np.sqrt(((a - b) ** 2).mean())
COLS = (("ridge_seen", "p_seen"), ("ridge_unseen", "p_unseen"), ("mean", "net_mean"), ("median", "net_median"))
o = []
for s, g in p.groupby("station"):
    normal = g[g.yc.notna()]
    o.append({"station": s, **{f"{n}_{label}": rmse(x.y, x[col]) for label, x in (("all", g), ("normal", normal)) for n, col in COLS}})
o = pd.DataFrame(o); o.to_csv(sys.argv[4], index=False); print(o.mean(numeric_only=True).round(2))
