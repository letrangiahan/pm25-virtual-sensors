#!/usr/bin/env python3
"""Download the raw files of Bogota, London, Hong Kong, Oslo and Portland (no account needed).
PM2.5: OpenAQ archive, every candidate location in data/stations/openaq_station_coverage.csv. Weather: NOAA Global Hourly.
Usage: python download_new_networks.py <raw_dir> [Net ...]"""
import gzip
import io
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

HERE = Path(__file__).resolve().parent
OPENAQ, NOAA = "https://openaq-data-archive.s3.amazonaws.com", "https://noaa-global-hourly-pds.s3.amazonaws.com"
# NOAA station, first and last file day (one day more than the window on both sides, for the time zone)
CFG = {"Bogota": ("80222099999", "20230630", "20250701"), "London": ("03772099999", "20230630", "20250701"),
       "HongKong": ("45007099999", "20230630", "20250701"), "Oslo": ("01492099999", "20230831", "20250901"),
       "Portland": ("72698024229", "20230630", "20250702")}
S = requests.Session()
S.mount("https://", HTTPAdapter(pool_maxsize=70, max_retries=Retry(5, backoff_factor=.4, status_forcelist=[500, 502, 503, 504])))


def fetch(url, **k):
    r = S.get(url, timeout=60, **k); r.raise_for_status()
    return r


def keys(a):
    i, y, lo, hi = a
    x = fetch(OPENAQ, params={"list-type": 2, "prefix": f"records/csv.gz/locationid={i}/year={y}/", "max-keys": 400}).text
    return [k for k in re.findall(r"<Key>([^<]+)</Key>", x) if lo <= k[-15:-7] <= hi]


def day(k):
    return pd.read_csv(io.BytesIO(gzip.decompress(fetch(f"{OPENAQ}/{k}").content)),
                       usecols=["location_id", "datetime", "parameter", "units", "value"], dtype=str)


if __name__ == "__main__":
    raw = Path(sys.argv[1]); raw.mkdir(parents=True, exist_ok=True)
    for net in sys.argv[2:] or CFG:
        isd, lo, hi = CFG[net]
        for y in (2023, 2024, 2025):
            (raw / f"isd_{isd}_{y}.csv").write_bytes(fetch(f"{NOAA}/{y}/{isd}.csv").content)
        ids = pd.read_csv(HERE.parent.parent / "data/stations/openaq_station_coverage.csv").query("city == @net").station.str[1:]
        with ThreadPoolExecutor(64) as ex:
            ks = [k for z in ex.map(keys, [(i, y, lo, hi) for i in ids for y in (2023, 2024, 2025)]) for k in z]
            d = pd.concat(ex.map(day, ks))
        d.to_parquet(raw / f"openaq_{net}.parquet", index=False)
        print(net, len(ids), "locations,", len(ks), "daily files,", len(d), "rows", flush=True)
