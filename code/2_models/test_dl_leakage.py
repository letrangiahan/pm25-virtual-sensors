#!/usr/bin/env python3
"""Checks of dl_sequence.py: rows and baselines agree with the published tables, and the held-out station's PM2.5
and any future hour cannot change an unseen prediction.  Usage: AIR_DATA=... python test_dl_leakage.py HCMC Delhi"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import dl_sequence as D

torch.set_num_threads(1)
ref_file = Path(__file__).resolve().parent.parent.parent / "results/1_one_station_hidden/baselines_all_per_station.csv"
for net in sys.argv[1:]:
    df, met, split = D.load_net(net)
    full = D.Table(df, met)
    if ref_file.exists():
        ref = pd.read_csv(ref_file).query("network == @net").set_index("station")
        for s in ref.index:
            r = np.flatnonzero(full.ok & (full.t >= np.datetime64(split)) & (full.station == s))
            assert len(r) == ref.n[s]
            assert abs(np.sqrt(np.mean((full.y[r] - full.net_mean[r]) ** 2)) - ref.rmse_networkmean[s]) < 1e-9
            assert abs(np.sqrt(np.mean((full.y[r] - full.net_median[r]) ** 2)) - ref.rmse_networkmedian[s]) < 1e-9
        print(net, "rows, NetworkMean and NetworkMedian match the published table for", len(ref), "stations")
    s = sorted(df.station.unique())[0]
    alt = df.copy()
    k = alt.station == s
    seen_pm = alt.loc[k, "PM2.5"].notna()
    alt.loc[seen_pm[seen_pm].index, "PM2.5"] = np.random.default_rng(0).uniform(500, 900, int(seen_pm.sum()))
    A, B = D.Table(df[~k], met), D.Table(alt[alt.station != s], met)
    assert np.array_equal(A.X, B.X, equal_nan=True) and np.array_equal(A.y, B.y, equal_nan=True)
    F2 = D.Table(alt, met)
    r = np.flatnonzero(full.ok & (full.t >= np.datetime64(split)) & (full.station == s))
    w = full.windows(r)
    assert np.array_equal(full.X[w], F2.X[w], equal_nan=True)      # test windows of s hold nothing measured at s
    assert (full.station[w] == s).all() and (full.t[w] <= full.t[r][:, None]).all()
    # the check itself must be able to fail: other stations' summaries do contain s in the full table
    o = full.station != s
    assert not np.array_equal(full.X[o], F2.X[o], equal_nan=True)
    for m in D.MODELS:
        z1, z2 = (D.Fitted(m, 42, T, split, 3000, "cpu", max_epochs=1) for T in (A, B))
        assert np.array_equal(z1.predict(full, r), z2.predict(F2, r))
        cutrow = r[len(r) // 2]                                     # change every input after hour t
        fut = D.Table(df, met); fut.X = full.X.copy(); fut.X[cutrow + 1:] += 100
        assert np.array_equal(z1.predict(full, np.array([cutrow])), z1.predict(fut, np.array([cutrow])))
    print(net, "no leakage: held-out", s, "and future hours change no unseen prediction")
