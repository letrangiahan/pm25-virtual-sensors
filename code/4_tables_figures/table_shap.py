"""LaTeX table of the TreeSHAP case studies (needs the raw data of HCMC and Delhi for the share of observed hours).
Usage: python table_shap.py <shap_cases.csv> "<hcmc_csv>" <delhi_dir> <out.tex>"""
import sys
from pathlib import Path
import pandas as pd
sh = pd.read_csv(sys.argv[1])
# share of test hours with an observed value, per station/feature (cleaned data), for honest labelling
import importlib.util
spec = importlib.util.spec_from_file_location("rf", Path(__file__).resolve().parent.parent / "2_models" / "run_full.py")
RF = importlib.util.module_from_spec(spec); spec.loader.exec_module(RF)
obs = {}
for city, loader, args in [("HCMC", RF.P.load_hcmc, (sys.argv[2],)), ("Delhi", RF.P4.load_delhi, (sys.argv[3],))]:
    df, pol, met, split = loader(*args)
    df, _ = RF.mask_stuck(RF.P.regularize(df), ["PM2.5"] + pol + met)
    te = df[df["t"] >= split]
    for st, g in te.groupby("station"):
        for c in met:
            obs[(city, st, c)] = float(g[c].notna().mean())
FEAT = {"net_median": "network median", "net_mean": "network mean", "temp": "temperature", "hum": "humidity",
        "srad": "solar radiation", "wspm": "wind speed", "m_cos": "month (cos)", "net_min": "network min",
        "net_max": "network max", "net_std": "network s.d."}
L = [r"\begin{tabular}{llrrrp{5.2cm}}", r"\toprule",
     r"Network & Station & Obs. & Seen & Unseen & Top features (station vs.\ training mean) \\",
     r"\midrule"]
for (c, s), g in sh.groupby(["city", "station"], sort=False):
    sm = g[g.feature == "_summary"].set_index("setting")
    f = g[(g.feature != "_summary") & (g.setting == "unseen")].sort_values("mean_abs_shap", ascending=False)
    top = []
    for _, row in f.head(3).iterrows():
        share = obs.get((c, s, row.feature), 1.0)
        stv = (f"{share*100:.0f}\\% observed" if share < 0.5 else f"{row.station_feature_mean:.1f}")
        top.append(f"{FEAT.get(row.feature, row.feature)} ({stv} vs.\\ {row.train_feature_mean:.1f})")
    L.append(f"{c} & {s} & {sm.loc['unseen', 'station_feature_mean']:.1f} & {sm.loc['seen', 'train_feature_mean']:.1f} & "
             f"{sm.loc['unseen', 'train_feature_mean']:.1f} & {'; '.join(top)} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
Path(sys.argv[4]).write_text("\n".join(L) + "\n")
