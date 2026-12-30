"""Station-count experiment (subsample_strict.py, same subsets, Ridge and LightGBM, seed 42) without the input "number of reporting stations".
Usage: AIR_DATA=... python subsample_no_count.py <out_dir>   one csv per subset and model; joined in sub_strict_no_count.csv"""
import os,sys
from pathlib import Path
import numpy as np,pandas as pd,dl_sequence as D
HERE=Path(__file__).resolve().parent
G=D.G;P=G.P;RF=G.RF;_b=P.build_t2
P.build_t2=lambda d,m:(lambda r:(r[0],[x for x in r[1] if x!='net_n']))(_b(d,m))
S=pd.read_csv(HERE.parent.parent/'results/6_number_of_stations/sub_strict_runs.csv',usecols=['tag','k','rep','subset']).drop_duplicates(); S['network']=S.tag.str.split('_k').str[0]
out=Path(sys.argv[1]); out.mkdir(exist_ok=True); L={}
for m in ['Ridge','LightGBM']:
    for _,q in S.sort_values(['k','rep']).iterrows():
        f=out/f'{q.tag}_{m}.csv'
        try: os.close(os.open(str(f)+'.lock',os.O_CREAT|os.O_EXCL))
        except FileExistsError: continue
        if q.network not in L: L[q.network]=G.load(q.network)
        df,met,split=L[q.network]; d=df[df.station.isin(q.subset.split(';'))]
        x,fe=P.build_t2(d,met); x=x.dropna(subset=['y','net_mean']); tr=x[x.t<split]; te=x[x.t>=split]; ms=RF.fit(m,tr,fe,42,80000); r=[]
        for s in sorted(d.station.unique()):
            e=te[te.station==s]
            if e.empty: continue
            t=P.build_t2(d[d.station!=s],met)[0].dropna(subset=['y','net_mean']); mu=RF.fit(m,t[t.t<split],fe,42,80000)
            rm=lambda z:float(np.sqrt(((z.predict(e[fe])-e.y)**2).mean())); r.append({'tag':q.tag,'network':q.network,'k':q.k,'rep':q.rep,'station':s,'model':m,'seen':rm(ms),'unseen':rm(mu)})
        pd.DataFrame(r).to_csv(f,index=False)
