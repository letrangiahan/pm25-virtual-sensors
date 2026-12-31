"""Post-hoc check, added after all results were known: Ho Chi Minh City with and without the weather inputs.
Same strict protocol, settings and seeds as run_full.py. Needs only the data file of this repository.
Usage: python no_weather_hcmc.py <out.csv> [path to 'Air Quality Ho Chi Minh City.csv']"""
import sys, tempfile
from pathlib import Path
import pandas as pd
import run_full as F
HERE = Path(__file__).resolve().parent
data = sys.argv[2] if len(sys.argv) > 2 else HERE.parent.parent / "data" / "Air Quality Ho Chi Minh City.csv"
df, pol, met, split = F.P.load_hcmc(data)
df, _ = F.mask_stuck(F.P.regularize(df), ["PM2.5"] + pol + met)
R = []
with tempfile.TemporaryDirectory() as tmp:
    for label, weather in [("with weather", met), ("without weather", [])]:
        rows, _ = F.run_network("HCMC", df, weather, split, [42, 43, 44], ["Ridge", "LightGBM"], 80000, "HCMC", Path(tmp), strict=True)
        R.append(pd.DataFrame(rows).assign(inputs=label))
R = pd.concat(R); R = R[R.model != "NetworkMean"]
T = R.pivot_table(index=["inputs", "model", "station"], columns="setting", values="rmse").reset_index()      # mean over the seeds
T = T.rename(columns={"seen": "rmse_seen", "unseen": "rmse_unseen"}); T["penalty_pct"] = 100 * (T.rmse_unseen / T.rmse_seen - 1)
T.round(4).to_csv(sys.argv[1], index=False)
print(T.groupby(["inputs", "model"])[["rmse_seen", "rmse_unseen", "penalty_pct"]].mean().round(2).to_string())
