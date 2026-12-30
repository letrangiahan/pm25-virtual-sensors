#!/usr/bin/env python3
"""Append new networks to strict_rmse_per_station.csv.
Usage: python add_new_networks.py <strict_rmse_per_station.csv> <results dir with pred_/baselines_ files> <out csv> <net> ..."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

old, res, out, nets = pd.read_csv(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4:]
parts = [old]
for n in nets:
    d = pd.read_parquet(res / f"pred_{n}.parquet")
    d["se"] = (d.p_unseen - d.y) ** 2
    m = np.sqrt(d.groupby(["station", "model", "seed"]).se.mean()).groupby(["station", "model"]).mean().unstack()
    b = pd.read_csv(res / f"baselines_{n}.csv").set_index("station")
    b = b.rename(columns={"rmse_networkmean": "NetworkMean", "rmse_networkmedian": "NetworkMedian", "rmse_idw": "IDW", "rmse_kriging": "Kriging"})
    one = d[(d.model == "Ridge")].drop_duplicates(["station", "t"])
    chk = np.sqrt(((one.y - one.net_mean) ** 2).groupby(one.station).mean())
    assert np.allclose(chk.reindex(b.index), b.NetworkMean), n
    parts.append(b[["NetworkMean", "NetworkMedian", "IDW", "Kriging"]].join(m).assign(network=n).reset_index())
r = pd.concat(parts, ignore_index=True)
r.to_csv(out, index=False)
print(r.groupby("network")[["NetworkMean", "NetworkMedian", "IDW", "Kriging", "Ridge", "LightGBM", "MLP"]].mean().round(2))
