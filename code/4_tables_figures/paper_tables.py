"""LaTeX tables of the paper, from the csv files in results/ (Table of the SHAP cases: table_shap.py).
Usage: python paper_tables.py <tables_dir>"""
import json, re, sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
O=Path(sys.argv[1]); O.mkdir(parents=True,exist_ok=True); S=pd.read_csv(HERE.parent.parent/'results/1_one_station_hidden/summary_full.csv'); info=json.load(open(HERE.parent.parent/'results/1_one_station_hidden/network_info_full.json'))
N=["Seoul","Slovenia","Beijing","Hyderabad","Delhi","Bengaluru","HCMC","London","HongKong","Bogota","Oslo","Portland"]; NEW=N[7:]
NI={"Slovenia":"Slovenia$^{a}$","Bengaluru":"Bengaluru$^{b}$","Hyderabad":"Hyderabad$^{b}$","London":"London$^{c}$","HongKong":"Hong Kong$^{c}$","Bogota":"Bogot\\'a$^{c}$","Oslo":"Oslo$^{c}$","Portland":"Portland$^{c}$"}; nice=lambda n:NI.get(n,n)
w=lambda f,L:(O/f).write_text("\n".join(L)+"\n")
per={"Seoul":"2017--2019","Beijing":"2013--2017","Delhi":"2018--2019","HCMC":"2021--2022","Slovenia":"2024--2025","Bengaluru":"2018--2019","Hyderabad":"2018--2019","London":"2023--2025","HongKong":"2023--2025","Bogota":"2023--2025","Oslo":"2023--2025","Portland":"2023--2025"}
te={"Seoul":"01/2019--12/2019","Beijing":"03/2016--02/2017","Delhi":"04/2019--10/2019","HCMC":"01/2022--06/2022","Slovenia":"06/2025--12/2025","Bengaluru":"07/2019--12/2019","Hyderabad":"07/2019--12/2019","London":"07/2024--06/2025","HongKong":"07/2024--06/2025","Bogota":"07/2024--06/2025","Oslo":"09/2024--08/2025","Portland":"07/2024--06/2025"}
met={"Seoul":"none","Bengaluru":"none","Hyderabad":"none","Beijing":"station","Delhi":"station","HCMC":"station","Slovenia":"station (16 series)"}
near={'Seoul':3.1,'Beijing':9.2,'Delhi':8.7,'HCMC':5.7,'Slovenia':15.0,'Bengaluru':5.1,'Hyderabad':8.8,'London':2.8,'HongKong':5.1,'Bogota':4.2,'Oslo':2.1,'Portland':10.3}
L=[r"\begin{tabular}{lrlllrrr}",r"\toprule",r"Network & Stations & Period & Test period & Weather & Nearest (km) & Mean $r$ & CV \\",r"\midrule"]
for n in N:
    i=info[n]; L.append(f"{nice(n)} & {i['stations']} & {per[n]} & {te[n]} & {met.get(n,'one per city')} & {near[n]:.1f} & {i['mean_pairwise_corr']:.2f} & {i['cv_station_means']:.3f} \\\\")
w('tab_networks.tex',L+[r"\bottomrule",r"\end{tabular}"])
def main(nets):
    L=[r"\begin{tabular}{llrrrr}",r"\toprule",r"Network & Model & Seen & Unseen & $\Delta$ unseen vs.\ seen (\%) & vs.\ NetworkMean (\%) \\",r"\midrule"]
    for k,t in enumerate(nets):
        #L.append(f"{nice(t)} & NetworkMean & \\multicolumn{{2}}{{c}}{{{S[S.tag==t].rmse_networkmean.iloc[0]:.2f}}} & -- & -- \\\\")
        for m in ["Ridge","LightGBM","MLP"]:
            x=S[(S.tag==t)&(S.model==m)].iloc[0]; L.append(f"{nice(t) if m=='Ridge' else ''} & {m} & {x.rmse_seen:.2f} & {x.rmse_unseen:.2f} & {x.gap_mean_pct:+.1f} [{x.gap_ci_lo:+.1f}, {x.gap_ci_hi:+.1f}] & {x.unseen_vs_networkmean_pct:+.1f} [{x.vs_nm_ci_lo:+.1f}, {x.vs_nm_ci_hi:+.1f}] \\\\")
        L.append(r"\addlinespace[2pt]" if k<len(nets)-1 else r"\bottomrule")
    return L+[r"\end{tabular}"]
w('tab_main.tex',main(N))
P=pd.read_csv(HERE.parent.parent/'results/1_one_station_hidden/strict_rmse_per_station.csv').groupby('network').mean(numeric_only=True)
nb=pd.read_csv(HERE.parent.parent/'results/1_one_station_hidden/baselines_all_per_station.csv').groupby('network').rmse_nearest.mean()
D=pd.read_csv(HERE.parent.parent/'results/2_recurrent_models/dl_summary.csv'); GN=pd.read_csv(HERE.parent.parent/'results/3_graph_models/gnn_summary.csv')
SL=pd.read_csv(HERE.parent.parent/'results/5_spatial_information/splearn_summary.csv'); V={"+sp":"+sp.","+sp+xy":"+sp.+xy","RK":"RK"}
L=[r"\begin{tabular}{lrrrrrllll}",r"\toprule",r" & \multicolumn{5}{c}{No-training baselines} & \multicolumn{4}{c}{Best learned model} \\",r"\cmidrule(lr){2-6}\cmidrule(lr){7-10}",r"Network & Mean & Median & Nearest & IDW & Kriging & tabular & recurrent & graph & with spatial information \\",r"\midrule"]
for n in N:
    v=[P.NetworkMean[n],P.NetworkMedian[n],nb[n],P.IDW[n],P.Kriging[n]]; b=f"{min(v):.2f}"
    c=" & ".join(r"\textbf{"+f"{z:.2f}"+"}" if f"{z:.2f}"==b else f"{z:.2f}" for z in v); t=P.loc[n,["Ridge","LightGBM","MLP"]].astype(float); d=D[D.network==n].set_index('model').rmse_unseen; gg=GN[GN.network==n].set_index('model').rmse_unseen
    q=SL[(SL.network==n)&(SL.variant!="base")]; sp="--"
    if len(q): q=q.loc[q.rmse.idxmin()]; sp=f"{q.model} {V[q.variant]} {q.rmse:.2f}"
    L.append(f"{nice(n)} & {c} & {t.idxmin()} {t.min():.2f} & {d.idxmin()} {d.min():.2f} & {gg.idxmin()} {gg.min():.2f} & {sp} \\\\")
w('tab_baselines.tex',L+[r"\bottomrule",r"\end{tabular}"])
T=pd.read_csv(HERE.parent.parent/'results/1_one_station_hidden/tost_holm.csv'); L=[r"\begin{tabular}{llrrr}",r"\toprule",r"Network & Best baseline & Ridge & LightGBM & MLP \\",r"\midrule"]
for n in N:
    t=T[(T.network==n)&T.ref_is_best].set_index('model'); c=lambda m:f"{t.effect_pct[m]:+.1f} [{t.ci90_lo[m]:+.1f}, {t.ci90_hi[m]:+.1f}]"+(r"$^{\dagger}$" if t.verdict[m]=="worse" else "")+f" ({t.pooled_pct[m]:+.1f})"
    L.append(f"{nice(n)} & {t.best_baseline.iloc[0].replace('Network','')} & {c('Ridge')} & {c('LightGBM')} & {c('MLP')} \\\\")
w('tab_tost.tex',L+[r"\bottomrule",r"\end{tabular}"])
# exceedance
E_=pd.read_csv(HERE.parent.parent/'results/7_station_level_and_high_days/exceedance.csv').set_index('network'); L=[r"\begin{tabular}{lrrrrrrrrrr}",r"\toprule",r" & & & \multicolumn{4}{c}{Days detected (\%)} & \multicolumn{4}{c}{False alarms (\%)} \\",r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}",r"Network & Days & Above 35 & Seen & Unseen & Mean & Krig. & Seen & Unseen & Mean & Krig. \\",r"\midrule"]
for n in N:
    e=E_.loc[n]; L.append(f"{nice(n)} & {int(e.station_days):,} & {int(e.exceed_days):,} & ".replace(",","{,}")+" & ".join(f"{100*e[k]:.1f}" for k in ["recall_seen","recall_unseen","recall_nm","recall_Kriging","false_alarm_seen","false_alarm_unseen","false_alarm_nm","false_alarm_Kriging"])+r" \\")
w('tab_exceed.tex',L+[r"\bottomrule",r"\end{tabular}"])
t0=pd.read_csv(HERE.parent.parent/'results/2_recurrent_models/dl_tost_holm.csv'); SH0={"NetworkMedian":"Median"}
L=[r"\begin{tabular}{llrrrrrrrrr}",r"\toprule",r" & & \multicolumn{3}{c}{LSTM} & \multicolumn{3}{c}{BiLSTM} & \multicolumn{3}{c}{GRU} \\",r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",r"Network & Best baseline & RMSE & $\Delta$ & vs.\ best & RMSE & $\Delta$ & vs.\ best & RMSE & $\Delta$ & vs.\ best \\",r"\midrule"]
for n in N:
    d=D[D.network==n].set_index('model'); q=t0[(t0.network==n)&t0.ref_is_best].set_index('model'); b=q.reference.iloc[0]
    L.append(f"{nice(n)} & {SH0.get(b,b)} {d.rmse_best_baseline.iloc[0]:.2f} & "+" & ".join(f"{d.rmse_unseen[m]:.2f} & ${d.penalty_pct[m]:+.1f}$ & ${q.effect_pct[m]:+.1f}"+(r"^{\dagger}" if q.verdict_dl[m]=="worse" else "")+"$" for m in ["LSTM","BiLSTM","GRU"])+r" \\")
w('tab_dl_tests.tex',L+[r"\bottomrule",r"\end{tabular}"])

# MAE and absolute station bias
A_=pd.read_csv(HERE.parent.parent/'results/1_one_station_hidden/mae_bias_per_station.csv'); BB=["NetworkMean","NetworkMedian","Nearest","IDW","Kriging"]; MM=["Ridge","LightGBM","MLP","LSTM","BiLSTM","GRU","GCN","GAT","GAT-24h"]; SH={"NetworkMean":"Mean","NetworkMedian":"Median"}
P_=A_.pivot_table(index='network',columns='model',values='mae'); Q_=A_.assign(b=A_.bias.abs()).pivot_table(index='network',columns='model',values='b')
L=[r"\begin{tabular}{llrrrrrrrrrr@{\hspace{1em}}rrr}",r"\toprule",r" & \multicolumn{11}{c}{MAE} & \multicolumn{3}{c}{Mean $|$bias$|$} \\",r"\cmidrule(lr){2-12}\cmidrule(lr){13-15}",r"Network & \multicolumn{2}{l}{Best baseline} & "+" & ".join(MM)+r" & Baseline & Ridge & GRU \\",r"\midrule"]
for n in N:
    b=P_.loc[n,BB].idxmin(); L.append(f"{nice(n)} & {SH.get(b,b)} & {P_.loc[n,b]:.2f} & "+" & ".join(f"{P_.loc[n,m]:.2f}" for m in MM)+f" & {Q_.loc[n,b]:.2f} & {Q_.loc[n,'Ridge']:.2f} & {Q_.loc[n,'GRU']:.2f}"+r" \\")
w('tab_mae.tex',L+[r"\bottomrule",r"\end{tabular}"])

# ablation
Z_=pd.read_csv(HERE.parent.parent/'results/8_without_station_count_input/ablation_summary.csv').set_index(['network','model'])
L=[r"\begin{tabular}{lrrrrrrrr}",r"\toprule",r" & \multicolumn{2}{c}{Ridge} & \multicolumn{2}{c}{LightGBM} & \multicolumn{2}{c}{MLP} & \multicolumn{2}{c}{GRU} \\",r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",r"Network & with & w/o & with & w/o & with & w/o & with & w/o \\",r"\midrule"]
f_=lambda x:(f"{x:+.1f}" if abs(x)>=.05 else "0.0").replace("-","$-$")
for n in N:
    c=[]
    for m in ["Ridge","LightGBM","MLP","GRU"]:
        c+= [f_(Z_.loc[(n,m),'pen_with']),f_(Z_.loc[(n,m),'pen_without'])] if (n,m) in Z_.index else ['--','--']
    L.append(f"{nice(n)} & "+" & ".join(c)+r" \\")
w('tab_ablation.tex',L+[r"\bottomrule",r"\end{tabular}"])

# sensitivity table, one row per variant
L=[r"\begin{tabular}{lrrrrrr}",r"\toprule",r" & \multicolumn{3}{c}{Ridge} & \multicolumn{3}{c}{LightGBM} \\",r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",r"Variant & Seen & Unseen & $\Delta$ (\%) & Seen & Unseen & $\Delta$ (\%) \\",r"\midrule"]
z=lambda x:f"{x:+.1f}".replace('+0.0','0.0').replace('-','$-$')
for a,b in (("HCMC","HCMC, cleaned"),("HCMC_raw","HCMC, raw"),("HCMC_noLockdown","HCMC, cleaned, no lockdown in train"),("Seoul","Seoul, flagged removed"),("Seoul_raw","Seoul, flagged kept"),
            ("Delhi","Delhi, cleaned"),("Delhi_raw","Delhi, raw"),("Slovenia","Slovenia, cleaned"),("Slovenia_raw","Slovenia, raw")):
    c=[S[(S.tag==a)&(S.model==m)].iloc[0] for m in ("Ridge","LightGBM")]; L.append(b+' & '+' & '.join(f"{x.rmse_seen:.2f} & {x.rmse_unseen:.2f} & {z(x.gap_mean_pct)}" for x in c)+r" \\")
w('tab_sensitivity.tex',L+[r"\bottomrule",r"\end{tabular}"])

# several stations hidden
G_=pd.read_csv(HERE.parent.parent/'results/4_several_stations_hidden/group_out_summary.csv').set_index(['network','design']); BN={"networkmean":"Mean","networkmedian":"Median","idw":"IDW","kriging":"Kriging"}
L=[r"\begin{tabular}{lrrrrrrrrrr}",r"\toprule",r" & \multicolumn{4}{c}{Ridge penalty (\%)} & \multicolumn{4}{c}{LightGBM penalty (\%)} & \multicolumn{2}{c}{Best at 50\% hidden} \\",r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-11}",r"Network & 1 & 20\% & 50\% & clus. & 1 & 20\% & 50\% & clus. & baseline & learned \\",r"\midrule"]
for n in N:
    b=G_.loc[(n,'50%')]; c=[f"{G_.loc[(n,d),'pen_'+m]:+.1f}" if (n,d) in G_.index else '--' for m in ("Ridge","LightGBM") for d in ('loso','20%','50%','cluster')]
    L.append(f"{nice(n)} & "+" & ".join(c)+f" & {BN[b.best_baseline]} {b['rmse_'+b.best_baseline]:.2f} & {b.best_learned} {b['rmse_'+b.best_learned]:.2f}"+r" \\")
w('tab_groupout.tex',L+[r"\bottomrule",r"\end{tabular}"])
L=[r"\begin{tabular}{llrrrrrrrrr}",r"\toprule",r" & & \multicolumn{3}{c}{Ridge} & \multicolumn{3}{c}{LightGBM} & \multicolumn{3}{c}{MLP} \\",r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",r"Network & Best baseline & +sp. & +sp.+xy & RK & +sp. & +sp.+xy & RK & +sp. & +sp.+xy & RK \\",r"\midrule"]
for n in N:
    q=SL[SL.network==n].set_index(['model','variant']); b=q.best_baseline.iloc[0]
    L.append(f"{nice(n)} & {b.replace('Network','')} {q.rmse_baseline.iloc[0]:.2f} & "+" & ".join(f"{q.rmse[m,v]:.2f}"+(r"$^{\dagger}$" if q.verdict[m,v]=="worse" else "") for m in ["Ridge","LightGBM","MLP"] for v in ["+sp","+sp+xy","RK"])+r" \\")
w('tab_splearn.tex',L+[r"\bottomrule",r"\end{tabular}"])
C_=pd.read_csv(HERE.parent.parent/'results/1_one_station_hidden/network_correlations.csv'); L=[r"\begin{tabular}{lrrr}",r"\toprule",r"Model & CV of station levels & Mean pairwise $r$ & Number of stations \\",r"\midrule"]
for m in MM[:6]:
    c=[]
    for k in ['cv_station_means','mean_pairwise_corr','stations']:
        x=C_[(C_.model==m)&(C_.property==k)].iloc[0]; c.append(f"${x.rho:+.2f}$ ({x.p:.3f})"+("$^{*}$" if x.p*18<.05 else ""))
    L.append(f"{m} & "+" & ".join(c)+r" \\")
w('tab_corr.tex',L+[r"\bottomrule",r"\end{tabular}"])

# station-count experiment
U = pd.read_csv(HERE.parent.parent/'results/6_number_of_stations/sub_strict_summary.csv')
L = [r"\begin{tabular}{llrrrr}", r"\toprule",
     r"Network & Stations & Ridge & LightGBM & Median corr. & Median RMSE \\", r"\midrule"]
for n in [x for x in ["Seoul", "Slovenia", "Beijing"] if x in set(U.network)]:
    u = U[U.network == n]
    for i, k in enumerate(sorted(u.k.unique())):
        r = u[(u.k == k) & (u.model == "Ridge")].iloc[0]; g = u[(u.k == k) & (u.model == "LightGBM")].iloc[0]
        rng_ = lambda x: (f"{100 * x.pen_mean:+.1f} [{100 * x.pen_min:+.1f}, {100 * x.pen_max:+.1f}]" if x.n_subsets > 1
                          else f"{100 * x.pen_mean:+.1f}")
        mech = f"{r.corr_median:.3f} & {r.rmse_median:.2f}" if r.n_subsets > 1 else "-- & --"
        lab = f"{k} (all)" if r.n_subsets == 1 else str(k)
        L.append(f"{n if i == 0 else ''} & {lab} & {rng_(r)} & {rng_(g)} & {mech} \\\\")
    L.append(r"\midrule" if n != "Beijing" else r"\bottomrule")
if L[-1] == r"\midrule":
    L[-1] = r"\bottomrule"
L.append(r"\end{tabular}")
w('tab_subsample.tex', L)

# graph neural networks
S = pd.read_csv(HERE.parent.parent/'results/3_graph_models/gnn_summary.csv').set_index(["network", "model"]); T = pd.read_csv(HERE.parent.parent/'results/3_graph_models/gnn_tests.csv')
T = T[(T.family == "primary") & T.ref_is_best].set_index(["network", "model"])
G = ["GCN", "GAT", "GAT-24h"]
L = [r"\begin{tabular}{llrrrrrrrrr}", r"\toprule", " & & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{g}}}" for g in G) + r" \\",
     r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}", r"Network & Best baseline" + r" & RMSE & $\Delta$ & vs.\ best" * 3 + r" \\", r"\midrule"]
for n in N:
    a = S.loc[(n, "GCN")]; r = [nice(n), f"{a.best_baseline.replace('Network', '')} {a['rmse_' + a.best_baseline]:.2f}"]
    for g in G:
        s, t = S.loc[(n, g)], T.loc[(n, g)]
        r += [f"{s.rmse_unseen:.2f}", f"${s.penalty_pct:+.1f}$", f"${t.effect_pct:+.1f}" + (r"^{\dagger}" if t.verdict == "worse" else "") + "$"]
    L.append(" & ".join(r) + r" \\")
w('tab_gnn.tex', L + [r"\bottomrule", r"\end{tabular}"])
