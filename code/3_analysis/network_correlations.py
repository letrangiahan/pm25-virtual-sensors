"""Spearman correlation across the 12 networks between the unseen-station penalty of the six models and three network properties
(two-sided permutation p, 600,000 orderings; * = significant after Bonferroni over the 18 correlations).
Usage: python network_correlations.py <out_dir>   writes network_correlations.csv and tab_corr.tex"""
import sys
from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.stats import rankdata
HERE = Path(__file__).resolve().parent
O=Path(sys.argv[1]);O.mkdir(parents=True,exist_ok=True)
S=pd.read_csv(HERE.parent.parent/'results/1_one_station_hidden/summary_full.csv');D=pd.read_csv(HERE.parent.parent/'results/2_recurrent_models/dl_summary.csv');I=json.load(open(HERE.parent.parent/'results/1_one_station_hidden/network_info_full.json'))
N=["Seoul","Slovenia","Beijing","Hyderabad","Delhi","Bengaluru","HCMC","London","HongKong","Bogota","Oslo","Portland"];g=np.random.default_rng(1)
L=[r"\begin{tabular}{lrrr}",r"\toprule",r"Model & CV of station levels & Mean pairwise $r$ & Number of stations \\",r"\midrule"];o=[]
for m in ["Ridge","LightGBM","MLP","LSTM","BiLSTM","GRU"]:
    y=(S[S.model==m].set_index('tag').gap_mean_pct if m in("Ridge","LightGBM","MLP") else D[D.model==m].set_index('network').penalty_pct).loc[N].values; c=[]
    for k in ['cv_station_means','mean_pairwise_corr','stations']:
        a,b=rankdata([I[n][k] for n in N]),rankdata(y);r=np.corrcoef(a,b)[0,1];q=np.concatenate([g.permuted(np.tile(b,(200000,1)),axis=1) for _ in range(3)]);cc=((q-b.mean())@(a-a.mean()))/(len(a)*a.std()*b.std());p=((abs(cc)>=abs(r)-1e-9).sum()+1)/(len(cc)+1);o.append((m,k,r,p));c.append(f"${r:+.2f}$ ({p:.3f})"+("$^{*}$" if p*18<.05 else ""))
    L.append(f"{m} & "+" & ".join(c)+r" \\")
open(O/'tab_corr.tex','w').write("\n".join(L+[r"\bottomrule",r"\end{tabular}"])+"\n");pd.DataFrame(o,columns=['model','property','rho','p']).to_csv(O/'network_correlations.csv',index=False);print("\n".join(L))
