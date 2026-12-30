#!/usr/bin/env python3
"""Build data.csv, network.json, stations.csv and coverage.csv of Bogota, London, Hong Kong, Oslo and Portland from the raw files
of download_new_networks.py. Rules: DATA.md. Frozen runs stay in data.csv, because the model code masks them itself.
Usage: python build_new_networks.py <raw_dir> <out_dir = $AIR_DATA/extra> [Net ...]"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "2_models"))
import run_full as RF

HERE = Path(__file__).resolve().parent
Y23 = ("2023-07-01", "2024-07-01", "2025-07-01")            # start, train/test split, end (exclusive)
CFG = {"Bogota": dict(off=-5, isd="80222099999", w=Y23), "London": dict(off=0, isd="03772099999", w=Y23),
       "HongKong": dict(off=8, isd="45007099999", w=Y23),
       "Oslo": dict(off=1, isd="01492099999", w=("2023-09-01", "2024-09-01", "2025-09-01")),
       "Portland": dict(off=-8, isd="72698024229", w=Y23, spikes=True)}
MET = ["temp", "dewp", "pres", "wspm", "wd_sin", "wd_cos"]
HOUR = pd.Timedelta("1h")


def num(s, scale, miss):
    v = pd.to_numeric(s, errors="coerce")
    return v.where(v.abs() < miss) / scale


def weather(raw, code, off):
    """One series per city: nearest non-missing observation within 30 minutes of the hour, local time."""
    d = pd.concat([pd.read_csv(raw / f"isd_{code}_{y}.csv", low_memory=False, usecols=["DATE", "TMP", "DEW", "SLP", "WND"])
                   for y in (2023, 2024, 2025)])
    d["o"] = pd.to_datetime(d.DATE); w = d.WND.str.split(",", expand=True)
    r = pd.DataFrame({"o": d.o, "temp": num(d.TMP.str.split(",").str[0], 10, 9999), "dewp": num(d.DEW.str.split(",").str[0], 10, 9999),
                      "pres": num(d.SLP.str.split(",").str[0], 10, 99999), "wspm": num(w[3], 10, 9999), "wd": num(w[0], 1, 999)})
    a = np.deg2rad(r.wd); r["wd_sin"], r["wd_cos"] = np.sin(a), np.cos(a)
    r["h"] = r.o.dt.round("h"); r["k"] = (r.o - r.h).abs()
    r = r.sort_values(["h", "k"]).groupby("h")[MET].first()
    r.index = r.index + off * HOUR
    return r.rename_axis("t").reset_index()


if __name__ == "__main__":
    raw, out = map(Path, sys.argv[1:3])
    for c in sys.argv[3:] or CFG:
        k = CFG[c]; T0, SPLIT, T1 = map(pd.Timestamp, k["w"])
        o = out / c; o.mkdir(parents=True, exist_ok=True)
        m = pd.read_csv(HERE.parent.parent / "data/stations/openaq_station_coverage.csv").query("city == @c").set_index("station")
        d = pd.read_parquet(raw / f"openaq_{c}.parquet"); d = d[d.parameter == "pm25"].copy()
        assert set(d.units) == {"µg/m³"}
        d["station"] = "L" + d.location_id
        d["t"] = pd.to_datetime(d.datetime, utc=True).dt.tz_localize(None) + k["off"] * HOUR
        d["PM2.5"] = d.value.astype(float); d.loc[d["PM2.5"] < 0, "PM2.5"] = np.nan
        d = d[(d.t >= T0) & (d.t < T1)].drop_duplicates(["station", "t"])
        if k.get("spikes"):          # isolated impossible values: above 500 while the median of the other stations is below 50
            v = d.pivot(index="t", columns="station", values="PM2.5")
            med = pd.concat({s: v.drop(columns=s).median(axis=1) for s in v}, axis=1)
            bad = ((v > 500) & (med < 50)).stack(); bad = bad[bad].index
            d = d.set_index(["t", "station"]); d.loc[bad, ["PM2.5"]].reset_index().to_csv(o / "removed_spikes.csv", index=False)
            d.loc[bad, "PM2.5"] = np.nan; d = d.reset_index()
        cl, n = RF.mask_stuck(RF.P.regularize(d[["station", "t", "PM2.5"]]), ["PM2.5"], L=24)
        g = cl.assign(tr=cl.t < SPLIT).groupby(["station", "tr"])["PM2.5"].count().unstack(fill_value=0)
        cov = pd.DataFrame({"train_cov": g[True] / ((SPLIT - T0) / HOUR), "test_cov": g[False] / ((T1 - SPLIT) / HOUR)})
        cov["included"] = (cov.train_cov >= .6) & (cov.test_cov >= .6)
        cov = cov.join(m[["name", "latitude", "longitude"]]); keep = cov.index[cov.included]
        cov.round(6).to_csv(o / "coverage.csv")
        wx = weather(raw, k["isd"], k["off"]); inw = wx[(wx.t >= T0) & (wx.t < T1)]
        met = [v for v in MET if inw[v].notna().sum() / ((T1 - T0) / HOUR) >= .5]     # drop a column missing in over half of the hours
        grid = pd.MultiIndex.from_product([keep, pd.date_range(T0, T1, freq="h", inclusive="left")], names=["station", "t"])
        x = d[d.station.isin(keep)].set_index(["station", "t"])[["PM2.5"]].reindex(grid).reset_index().merge(wx[["t"] + met], on="t", how="left")
        x[["PM2.5"] + met] = x[["PM2.5"] + met].round(4)
        x.to_csv(o / "data.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
        s = cov.loc[keep, ["name", "latitude", "longitude"]].rename(columns={"name": "station_name"}).rename_axis("station_id").reset_index()
        s.insert(0, "city", c); s.to_csv(o / "stations.csv", index=False)
        (o / "network.json").write_text(json.dumps({"split": k["w"][1], "met": met}))
        print(c, "stations", len(keep), "of", len(cov), "| masked", n, "| rows", len(x), "| weather", met, flush=True)
