"""Penalty by subset size with and without the input "number of reporting stations", and its slope on log(size) with errors clustered by subset.
Usage: python subsample_no_count_summary.py   (reads sub_strict_no_count.csv and sub_strict_runs.csv)"""
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
HERE = Path(__file__).resolve().parent
X = pd.read_csv(HERE.parent.parent/'results/8_without_station_count_input/sub_strict_no_count.csv'); X["without"] = 100 * (X.unseen / X.seen - 1)
o = pd.read_csv(HERE.parent.parent/'results/6_number_of_stations/sub_strict_runs.csv'); o = o[o.model.isin(["Ridge", "LightGBM"]) & o.seed.isin([-1, 42])].pivot_table(index=["tag", "station", "model"], columns="setting", values="rmse")
o["with_"] = 100 * (o.unseen / o.seen - 1); X = X.merge(o["with_"].reset_index(), on=["tag", "station", "model"])
print(X.groupby(["network", "model", "k"])[["with_", "without"]].mean().round(2).to_string())
for (n, m), g in X.groupby(["network", "model"]):
    g = g.assign(lk=np.log(g.k))
    for c in ["with_", "without"]:
        r = smf.ols(f"{c} ~ lk", g).fit(cov_type="cluster", cov_kwds={"groups": g.tag.astype("category").cat.codes}); print(n, m, c, round(r.params.lk, 2), r.conf_int().loc["lk"].round(2).tolist())
