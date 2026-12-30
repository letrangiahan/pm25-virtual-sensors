#!/usr/bin/env python3
"""GCN, GAT and GAT-24h virtual sensors under the strict leave-one-station-out protocol (GNN_PROTOCOL.md).
Usage: AIR_DATA=... python gnn.py --nets HCMC Delhi --out pred --workers 4      (finished jobs are skipped)"""
import argparse, multiprocessing as mp, os, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
import torch.nn.functional as F
import dl_sequence as D
import group_out_lib as G

MODELS, SEEDS, H, HEADS, W = ["GCN", "GAT", "GAT-24h"], [42, 43, 44], 64, 4, 24
BATCH, LR, MAX_EPOCHS, PATIENCE, VAL_FRAC = D.BATCH, D.LR, D.MAX_EPOCHS, D.PATIENCE, D.VAL_FRAC


class Grid:
    """Hours x stations arrays. Rows (target station, hour) are those of dl_sequence.Table, in the same order."""
    def __init__(self, df, met, coords):
        self.tab = D.Table(df, met)
        self.st = sorted(df.station.unique())
        self.hours = np.sort(df.t.unique())
        g = lambda c: df.pivot(index="t", columns="station", values=c).reindex(index=self.hours, columns=self.st).to_numpy(np.float32)
        self.pm = g("PM2.5")
        self.met = np.stack([g(c) for c in met], -1) if met else np.zeros((*self.pm.shape, 0), np.float32)
        cal = pd.DataFrame({"t": pd.to_datetime(self.hours)}); c = G.P.calendar(cal)
        self.cal = cal[c].to_numpy(np.float32)
        self.D = np.array([[G.haversine(coords[a], coords[b]) for b in self.st] for a in self.st], np.float32)
        self.ri = np.searchsorted(self.hours, self.tab.t)                       # hour index of every row
        self.rs = np.searchsorted(np.array(self.st), self.tab.station.astype(str))   # station index of every row


class Layer(nn.Module):
    def __init__(self, n_in, gat):
        super().__init__()
        self.gat, self.own = gat, nn.Linear(n_in, H)
        self.nb = nn.Linear(n_in, H, bias=False)
        if gat:
            self.a, self.b = (nn.Parameter(torch.randn(HEADS, H // HEADS) * 0.1) for _ in range(2))
            self.c = nn.Parameter(torch.zeros(HEADS))

    def forward(self, hi, hj, dist, mask):
        """hi (B,Q,f) receivers, hj (B,N,f) senders; dist = log distance (GAT) or Gaussian weight (GCN), mask: (B,Q,N)."""
        m = self.nb(hj)
        if not self.gat:
            w = dist * mask
            w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
            return F.relu(self.own(hi) + w @ m), w
        B, N, _ = hj.shape
        Q, W_ = hi.shape[1], self.nb.weight.view(HEADS, H // HEADS, -1)
        # scores a.(W h_i) and b.(W h_j), computed as h_i.(W'a) and h_j.(W'b)
        q = (hi @ torch.einsum("hkf,hk->fh", W_, self.a)).transpose(1, 2)          # B,h,Q
        k = (hj @ torch.einsum("hkf,hk->fh", W_, self.b)).transpose(1, 2)          # B,h,N
        d = self.c[:, None, None] * dist[:, None]                                  # 1 or B,h,Q,N
        e = F.leaky_relu(q[..., None] + (k[:, :, None] + d), 0.2)
        # softmax over the senders only, B,h,Q,N; receivers without any sender get zeros
        w = torch.exp(e - e.detach().amax(-1, keepdim=True)) * mask[:, None]
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
        out = (w @ m.view(B, N, HEADS, -1).transpose(1, 2)).transpose(1, 2).reshape(B, Q, H)
        return F.relu(self.own(hi) + out), w.mean(1)


class GNN(nn.Module):
    def __init__(self, kind, n_in):
        super().__init__()
        self.l1, self.l2, self.out = Layer(n_in, kind != "GCN"), Layer(H, kind != "GCN"), nn.Linear(H, 1)

    def forward(self, x, z, now, sender, target, edge):
        """x (B,N,f) node inputs; z readings at t; now/sender (B,N) masks (target always False); edge (N,N)."""
        B, N, _ = x.shape
        off = ~torch.eye(N, dtype=torch.bool)
        h, _ = self.l1(x, x, edge[None], sender[:, None, :] & off)
        r = torch.arange(B)
        ht, w = self.l2(h[r, target][:, None], h, edge[target][:, None], sender[:, None, :])
        w = w[:, 0] * now
        s = w.sum(1)
        mean = (z * now).sum(1) / now.sum(1)
        skip = torch.where(s > 1e-6, (w * z).sum(1) / s.clamp_min(1e-6), mean)
        return skip + self.out(ht[:, 0]).squeeze(1)


class Fitted:
    def __init__(self, kind, seed, g, split, cap, max_epochs=MAX_EPOCHS):
        self.kind, tab = kind, g.tab
        # identical row sample and cut to dl_sequence.Fitted
        rows = np.flatnonzero(tab.ok & (tab.t < np.datetime64(split)))
        rng = np.random.default_rng(seed)
        if len(rows) > cap:
            rows = np.sort(rng.choice(rows, cap, replace=False))
        cut = pd.Series(tab.t[rows]).quantile(1 - VAL_FRAC).to_datetime64()
        a, b = rows[tab.t[rows] < cut], rows[tab.t[rows] >= cut]
        fit = g.hours < cut
        self.ym, self.ys = float(np.nanmean(g.pm[fit], dtype=float)), float(np.nanstd(g.pm[fit], dtype=float))
        M = g.met[fit].reshape(int(fit.sum()) * len(g.st), g.met.shape[-1])
        self.med = np.nan_to_num(np.nanmedian(M, 0)) if M.shape[1] else np.zeros(0, np.float32)
        M = np.where(np.isnan(M), self.med, M)
        sd = M.std(0); self.mm, self.ms = M.mean(0), np.where(sd < 1e-6, 1, sd)
        self.dm, self.dsd = g.cal[fit].mean(0), np.where(g.cal[fit].std(0) < 1e-6, 1, g.cal[fit].std(0))
        iu = np.triu_indices(len(g.st), 1)
        self.ell, ld = float(g.D[iu].std()), np.log(g.D[iu])
        self.lm, self.ls = float(ld.mean()), float(ld.std())
        inp = self.prepare(g)
        ya = torch.tensor((tab.y[a] - self.ym) / self.ys, dtype=torch.float32)
        yb = torch.tensor((tab.y[b] - self.ym) / self.ys, dtype=torch.float32)
        torch.manual_seed(seed)
        nf = 2 * (W if kind == "GAT-24h" else 1) + 1 + g.met.shape[-1] + g.cal.shape[-1]
        self.net = GNN(kind, nf)
        opt = torch.optim.Adam(self.net.parameters(), lr=LR)
        best, state, bad = np.inf, None, 0
        for ep in range(max_epochs):
            self.net.train()
            for i in torch.randperm(len(a)).split(BATCH):
                opt.zero_grad(set_to_none=True)
                F.mse_loss(self.net(*self.batch(inp, a[i.numpy()])), ya[i]).backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            v = float(((self._run(inp, b) - yb) ** 2).mean())
            if v < best - 1e-5:
                best, bad, state = v, 0, {k: p.detach().clone() for k, p in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        self.net.load_state_dict(state)
        self.epochs, self.val = ep + 1, best

    def prepare(self, g):
        z = (g.pm - self.ym) / self.ys
        obs = ~np.isnan(z)
        met = (np.where(np.isnan(g.met), self.med, g.met) - self.mm) / self.ms
        off = np.where(g.D > 0, g.D, 1.0)
        edge = np.exp(-(g.D / self.ell) ** 2) + 1e-9 if self.kind == "GCN" else (np.log(off) - self.lm) / self.ls
        T = lambda x: torch.from_numpy(np.asarray(x, np.float32))
        return dict(z=T(np.nan_to_num(z)), obs=torch.from_numpy(obs), met=T(met), cal=T((g.cal - self.dm) / self.dsd),
                    edge=T(edge), ri=torch.from_numpy(g.ri), rs=torch.from_numpy(g.rs))

    def batch(self, q, rows):
        t, s = q["ri"][rows], q["rs"][rows]
        B, N = len(t), q["z"].shape[1]
        tgt = F.one_hot(s, N).bool()
        if self.kind == "GAT-24h":
            tt = t[:, None] - torch.arange(W - 1, -1, -1)
            o = q["obs"][tt.clamp_min(0)] & (tt >= 0)[..., None] & ~tgt[:, None]       # B,W,N
            zz = (q["z"][tt.clamp_min(0)] * o).transpose(1, 2)
            now, sender = o[:, -1], o.any(1)
            z = zz[..., -1]
            pm = torch.cat([zz, o.transpose(1, 2).float()], -1)
        else:
            now = q["obs"][t] & ~tgt
            z, sender = q["z"][t] * now, now
            pm = torch.stack([z, now.float()], -1)
        x = torch.cat([pm, tgt[..., None].float(), q["met"][t], q["cal"][t][:, None].expand(B, N, -1)], -1)
        return x, z, now, sender, s, q["edge"]

    def _run(self, inp, rows):
        self.net.eval()
        with torch.no_grad():
            return torch.cat([self.net(*self.batch(inp, rows[i:i + 4096])) for i in range(0, len(rows), 4096)])

    def predict(self, g, rows):
        return self._run(self.prepare(g), rows).numpy().astype(float) * self.ys + self.ym


_cache = {}


def load(net):
    if net not in _cache:
        _cache.clear()
        df, met, split = G.load(net)
        co = G.coords_for(net)
        _cache[net] = (df, met, split, co, Grid(df, met, co))
    return _cache[net]


def job(a):
    net, held, out, seeds, models = a
    f = Path(out) / f"{net}__{held or 'SEEN'}.parquet"
    if f.exists():
        return
    torch.set_num_threads(1)
    t0 = time.time()
    df, met, split, co, full = load(net)
    g = full if held is None else Grid(df[df.station != held], met, co)
    tab = full.tab
    test = tab.ok & (tab.t >= np.datetime64(split))
    if held is not None:
        test &= tab.station == held
    rows = np.flatnonzero(test); parts = []
    for m in models:
        for seed in seeds:
            t1 = time.time()
            z = Fitted(m, seed, g, split, D.CAP.get(net, 80000))
            parts.append(pd.DataFrame({"network": net, "station": tab.station[rows], "model": m, "seed": seed,
                                       "setting": "seen" if held is None else "unseen", "t": tab.t[rows], "y": tab.y[rows],
                                       "p": z.predict(full, rows), "net_mean": tab.net_mean[rows], "epochs": z.epochs,
                                       "val_mse": z.val, "fit_seconds": time.time() - t1}))
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    pd.concat(parts).to_parquet(tmp, index=False); os.replace(tmp, f)
    print(f"{net} {held or 'SEEN'}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", nargs="+", required=True); ap.add_argument("--out", default="pred")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--models", nargs="+", default=MODELS)
    a = ap.parse_args(); Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = [(n, s, a.out, a.seeds, a.models) for n in a.nets for s in [None, *sorted(G.load(n)[0].station.unique())]]
    with mp.get_context("spawn").Pool(a.workers) as p:
        for _ in p.imap_unordered(job, jobs, chunksize=1):
            pass
