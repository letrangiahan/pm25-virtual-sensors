"""Equivalence (TOST) and difference tests of Ridge, LightGBM and MLP on the 12 networks (63 comparisons, Holm), station bootstrap.
Reads strict_rmse_per_station.csv in results/.  Usage: python tost_tabular.py <resamples> <out.csv>
tost_holm.csv: 5000 resamples (main analysis); tost_holm_100k.csv: 100000"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
B=int(sys.argv[1]); M=.02; rng=np.random.default_rng(11)
T0=pd.read_csv(HERE.parent.parent/'results/1_one_station_hidden/strict_rmse_per_station.csv')
NETS=["Seoul","Slovenia","Beijing","Hyderabad","Delhi","Bengaluru","HCMC","London","HongKong","Bogota","Oslo","Portland"]
def holm(p):
    p=np.asarray(p,float);o=np.argsort(p);m=len(p);a=np.empty(m);r=0
    for i,j in enumerate(o): r=max(r,min(1,(m-i)*p[j]));a[j]=r
    return a
R=[]
for n in NETS:
    T=T0[T0.network==n]; best=min(["NetworkMean","NetworkMedian","IDW","Kriging"],key=lambda c:T[c].mean())
    for m in ["Ridge","LightGBM","MLP"]:
        for ref in sorted({"NetworkMedian",best}):
            rel=(T[m]/T[ref]-1).values; k=len(rel)
            idx=rng.integers(0,k,(B,k)); bt=rel[idx].mean(1); mv,rv=T[m].values,T[ref].values
            bp=mv[idx].mean(1)/rv[idx].mean(1)-1; t=lambda c:(np.sum(c)+1)/(B+1)
            R.append(dict(network=n,n_stations=k,model=m,reference=ref,ref_is_best=ref==best,best_baseline=best,effect_pct=100*rel.mean(),
              ci90_lo=100*np.percentile(bt,5),ci90_hi=100*np.percentile(bt,95),stations_better=int((rel<0).sum()),
              p_tost=max(t(bt<=-M),t(bt>=M)),p_diff=min(1,2*min(t(bt<=0),t(bt>=0))),pooled_pct=100*(mv.mean()/rv.mean()-1),
              p_diff_pooled=min(1,2*min(t(bp<=0),t(bp>=0)))))
R=pd.DataFrame(R); R['p_tost_holm']=holm(R.p_tost); R['p_diff_holm']=holm(R.p_diff); R['p_diff_pooled_holm']=holm(R.p_diff_pooled)
v=lambda t,d,e: np.select([t<.05,(d<.05)&(e<0),(d<.05)&(e>0)],["equivalent","better","worse"],"inconclusive")
R['verdict']=v(R.p_tost_holm,R.p_diff_holm,R.effect_pct); R['verdict_pooled']=v(R.p_tost_holm*0+1,R.p_diff_pooled_holm,R.pooled_pct)
R.to_csv(sys.argv[2],index=False)
print(R[['network','model','reference','ref_is_best','effect_pct','ci90_lo','ci90_hi','stations_better','pooled_pct','p_tost','p_tost_holm','p_diff','p_diff_holm','verdict','verdict_pooled']].round(4).to_string())
