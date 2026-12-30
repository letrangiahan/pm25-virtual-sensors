#!/usr/bin/env python3
"""LSTM, BiLSTM and GRU virtual sensors under the strict leave-one-station-out protocol (see DL_PROTOCOL.md).

Usage:  AIR_DATA=/path/to/data python dl_sequence.py --nets HCMC Delhi Beijing Slovenia Seoul --out results_dl --workers 4
Every finished job (one held-out station, or the seen models) is one parquet file; finished jobs are skipped, so the
script can be stopped and restarted. With a GPU use --device cuda --workers 1.
"""
import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import group_out_lib as G

WINDOW, HIDDEN, BATCH, LR, MAX_EPOCHS, PATIENCE, VAL_FRAC = 24, 64, 512, 1e-3, 60, 5, 0.15
MODELS, SEEDS = ["LSTM", "BiLSTM", "GRU"], [42, 43, 44]
CAP = {"Seoul": 40000, "Slovenia": 40000, "London": 40000}      # as for the MLP; 80,000 elsewhere
ALL = ["HCMC", "Delhi", "Bengaluru", "Hyderabad", "Beijing", "Slovenia", "Seoul"]


class Net(nn.Module):
    def __init__(self, kind, n_in):
        super().__init__()
        cell = nn.GRU if kind == "GRU" else nn.LSTM
        self.bi = kind == "BiLSTM"
        self.rnn = cell(n_in, HIDDEN, batch_first=True, bidirectional=self.bi)
        self.out = nn.Linear(HIDDEN * (2 if self.bi else 1), 1)

    def forward(self, x):
        _, h = self.rnn(x)
        h = h[0] if isinstance(h, tuple) else h
        return self.out(torch.cat([h[-2], h[-1]], 1) if self.bi else h[-1]).squeeze(1)


class Table:
    """Hourly feature rows of all stations plus, for every usable row, the row numbers of its 24-hour window."""

    def __init__(self, df, met):
        d, self.feats = G.P.build_t2(df, met)
        d = d.sort_values(["station", "t"]).reset_index(drop=True)
        self.X = d[self.feats].to_numpy(np.float32)
        self.y, self.t, self.station = d["y"].to_numpy(float), d["t"].to_numpy(), d["station"].to_numpy()
        self.net_mean, self.net_median = d["net_mean"].to_numpy(float), d["net_median"].to_numpy(float)
        self.ok = ~np.isnan(self.y) & ~np.isnan(self.net_mean)
        first = d.groupby("station").cumcount().to_numpy()
        self.start = np.arange(len(d)) - first      # first row of the station: windows never cross stations

    def windows(self, rows):
        w = rows[:, None] + np.arange(-WINDOW + 1, 1)[None, :]
        return np.maximum(w, self.start[rows][:, None])    # before the first hour: repeat the first hour


class Fitted:
    def __init__(self, kind, seed, tab, split, cap, device, max_epochs=MAX_EPOCHS):
        rows = np.flatnonzero(tab.ok & (tab.t < np.datetime64(split)))
        rng = np.random.default_rng(seed)
        if len(rows) > cap:
            rows = np.sort(rng.choice(rows, cap, replace=False))
        cut = pd.Series(tab.t[rows]).quantile(1 - VAL_FRAC).to_datetime64()
        a, b = rows[tab.t[rows] < cut], rows[tab.t[rows] >= cut]
        self.dev = device
        # constants from the fitting part only: hours before the cut, stations of this table only
        F = tab.X[tab.t < cut]
        self.med = np.nan_to_num(np.nanmedian(F, 0))
        F = np.where(np.isnan(F), self.med, F)
        self.mu, sd = F.mean(0), F.std(0)
        self.sd = np.where(sd < 1e-6, 1, sd)
        self.ym, self.ys = tab.y[a].mean(), tab.y[a].std()
        X = self.scale(tab)
        wa, wb = torch.from_numpy(tab.windows(a)).to(device), torch.from_numpy(tab.windows(b)).to(device)
        ya = torch.tensor((tab.y[a] - self.ym) / self.ys, dtype=torch.float32, device=device)
        yb = torch.tensor((tab.y[b] - self.ym) / self.ys, dtype=torch.float32, device=device)
        torch.manual_seed(seed)
        self.net = Net(kind, X.shape[1]).to(device)
        opt = torch.optim.Adam(self.net.parameters(), lr=LR)
        best, state, bad = np.inf, None, 0
        for ep in range(max_epochs):
            self.net.train()
            for i in torch.randperm(len(wa), device=device).split(BATCH):
                opt.zero_grad(set_to_none=True)
                nn.functional.mse_loss(self.net(X[wa[i]]), ya[i]).backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            v = float(((self._run(X, wb) - yb) ** 2).mean())
            if v < best - 1e-5:
                best, bad = v, 0
                state = {k: p.detach().clone() for k, p in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        self.net.load_state_dict(state)
        self.epochs, self.val, self.n_fit = ep + 1, best, len(a)

    def scale(self, tab):
        X = (np.where(np.isnan(tab.X), self.med, tab.X) - self.mu) / self.sd
        return torch.from_numpy(X.astype(np.float32)).to(self.dev)

    def _run(self, X, w):
        self.net.eval()
        with torch.no_grad():
            return torch.cat([self.net(X[c]) for c in w.split(4096)])

    def predict(self, tab, rows):
        p = self._run(self.scale(tab), torch.from_numpy(tab.windows(rows)).to(self.dev)).cpu().numpy()
        return p.astype(float) * self.ys + self.ym


_cache = {}


def load_net(net):
    """The seven networks of the paper, or a new one from $AIR_DATA/extra/<net>/: data.csv (station, t, PM2.5, weather...;
    frozen-sensor cleaning is applied here) and network.json {"split": "YYYY-MM-DD", "met": [weather columns]}."""
    folder = G.ROOT / "extra" / net
    if not folder.exists():
        return G.load(net)
    cfg = json.loads((folder / "network.json").read_text())
    df = pd.read_csv(folder / "data.csv", parse_dates=["t"])[["station", "t", "PM2.5", *cfg["met"]]]
    df, _ = G.RF.mask_stuck(G.P.regularize(df), ["PM2.5", *[m for m in cfg["met"] if m != "rain"]])
    return df, cfg["met"], pd.Timestamp(cfg["split"])


def load(net):
    if net not in _cache:
        _cache.clear()
        df, met, split = load_net(net)
        _cache[net] = (df, met, split, Table(df, met))
    return _cache[net]


def job(args):
    net, held, out, device, seeds, models = args
    f = Path(out) / f"{net}__{held or 'SEEN'}.parquet"
    if f.exists():
        return
    torch.set_num_threads(1 if device == "cpu" else 4)
    t0 = time.time()
    df, met, split, full = load(net)
    tab = full if held is None else Table(df[df["station"] != held], met)
    test = full.ok & (full.t >= np.datetime64(split))
    if held is not None:
        test &= full.station == held
    rows = np.flatnonzero(test)
    parts = []
    for m in models:
        for seed in seeds:
            t1 = time.time()
            z = Fitted(m, seed, tab, split, CAP.get(net, 80000), device)
            parts.append(pd.DataFrame({"network": net, "station": full.station[rows], "model": m, "seed": seed,
                                       "setting": "seen" if held is None else "unseen", "t": full.t[rows], "y": full.y[rows],
                                       "p": z.predict(full, rows), "net_mean": full.net_mean[rows],
                                       "net_median": full.net_median[rows], "epochs": z.epochs, "val_mse": z.val,
                                       "fit_seconds": time.time() - t1}))
    tmp = f.with_suffix(".tmp")
    pd.concat(parts).to_parquet(tmp, index=False)
    os.replace(tmp, f)
    print(f"{net} {held or 'SEEN'}: {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", nargs="+", default=ALL)
    ap.add_argument("--out", default="results_dl")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--models", nargs="+", default=MODELS)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = []
    for net in a.nets:
        st = sorted(load_net(net)[0]["station"].unique())
        jobs += [(net, s, a.out, a.device, a.seeds, a.models) for s in [None] + st]
    if a.workers == 1:
        for j in jobs:
            job(j)
    else:
        with mp.get_context("spawn").Pool(a.workers) as p:
            for _ in p.imap_unordered(job, jobs, chunksize=1):
                pass


if __name__ == "__main__":
    main()
