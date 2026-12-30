"""Leakage checks: python test_gnn_leakage.py <net>. No test-period error of a GNN is computed or printed."""
import sys, time, numpy as np, torch
from pathlib import Path
import gnn as M, dl_sequence as D, pandas as pd
torch.set_num_threads(1)
net = sys.argv[1]
df, met, split, co, full = M.load(net)
HERE = Path(__file__).resolve().parent
ref = pd.read_csv(HERE.parent.parent/'results/1_one_station_hidden/strict_rmse_per_station.csv').query("network==@net").set_index("station")
t = full.tab; te = t.ok & (t.t >= np.datetime64(split))
assert sorted(ref.index) == full.st
for s in full.st:
    r = te & (t.station == s); assert abs(np.sqrt(np.mean((t.y[r] - t.net_mean[r]) ** 2)) - ref.NetworkMean[s]) < 1e-6, s
assert np.allclose(full.pm[full.ri, full.rs][t.ok], t.y[t.ok].astype(np.float32))      # row -> grid mapping
s = full.st[0]; k = df.station == s; alt = df.copy()
o = (k & alt["PM2.5"].notna()).to_numpy(); alt.loc[o, "PM2.5"] = np.random.default_rng(0).uniform(500, 900, o.sum())
A, B = M.Grid(df[~k], met, co), M.Grid(alt[alt.station != s], met, co)
F2 = M.Grid(alt, met, co); r = np.flatnonzero(te & (t.station == s))
for m in M.MODELS:
    z1, z2 = (M.Fitted(m, 42, g, split, 3000, max_epochs=1) for g in (A, B))
    p = z1.predict(full, r); assert np.array_equal(p, z2.predict(F2, r)), "held-out PM2.5 leaks"
    # training rows: the target's own value (whole window) must not change its own prediction
    q = np.flatnonzero(full.tab.ok & (full.tab.station == s) & (full.tab.t < np.datetime64(split)))[:2000]
    assert np.array_equal(z1.predict(full, q), z1.predict(F2, q))
    # future hours do not matter
    c = r[len(r) // 2]; fut = M.Grid(df, met, co); fut.pm = full.pm.copy(); fut.pm[full.ri[c] + 1:] += 100
    assert z1.predict(full, np.array([c])) == z1.predict(fut, np.array([c]))
    # the check can fail: another station's prediction does react to s
    q = np.flatnonzero(te & (t.station == full.st[1])); assert not np.array_equal(z1.predict(full, q), z1.predict(F2, q))
g = full
for m in M.MODELS:
    t0 = time.time(); z = M.Fitted(m, 42, g, split, D.CAP.get(net, 80000), max_epochs=2); print(net, m, "s/epoch", round((time.time() - t0) / 2, 1), "val", round(z.val, 3))
print(net, "OK: baseline matches, no leakage")
