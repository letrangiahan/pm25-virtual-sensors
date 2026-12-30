"""Main runs without the input "number of reporting stations" (net_n); rules in protocols/ABLATION_PROTOCOL.md.
Usage: AIR_DATA=... python ablation_no_count.py <out>     jobs are taken through lock files, so several copies can run at once.
Environment: NETS=Bogota,HCMC restricts the networks; KINDS=tab or dl the model groups; KEEP_COUNT=1 keeps the input (check)."""
import os,sys,time
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).parent))
import dl_sequence as D
import torch
G=D.G; P=G.P; RF=G.RF; torch.set_num_threads(1)
KEEP=os.environ.get('KEEP_COUNT')=='1'
_b=P.build_t2
def b(df,met):
    d,f=_b(df,met); return d,(f if KEEP else [x for x in f if x!='net_n'])
P.build_t2=b
out=Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True)
NETS=['Portland','Bogota','HCMC','Delhi','Bengaluru','Hyderabad','Oslo','HongKong','London','Slovenia','Beijing','Seoul']
if os.environ.get('NETS'): NETS=os.environ['NETS'].split(',')
SEL={}
def st(n):
    if n not in SEL: SEL[n]=sorted(D.load_net(n)[0].station.unique())
    return SEL[n]
def tabular(net,held,f):
    df,met,split=D.load_net(net); d,fe=P.build_t2(df,met); d=d.dropna(subset=['y','net_mean']); te=d[d.t>=split]
    if held: te=te[te.station==held]; tr=P.build_t2(df[df.station!=held],met)[0].dropna(subset=['y','net_mean']); tr=tr[tr.t<split]
    else: tr=d[d.t<split]
    r=[]
    for m in ['Ridge','LightGBM','MLP']:
        for s in ([42] if m=='Ridge' else [42,43,44]):
            r.append(pd.DataFrame({'network':net,'station':te.station.values,'model':m,'seed':s,'setting':'unseen' if held else 'seen','t':te.t.values,'y':te.y.values,
              'p':RF.fit(m,tr,fe,s,D.CAP.get(net,80000)).predict(te[fe])}))
    pd.concat(r).to_parquet(str(f)+'.tmp',index=False); os.replace(str(f)+'.tmp',f)
def work(kind,net,held):
    f=out/f"{kind}__{net}__{held or 'SEEN'}.parquet"; l=Path(str(f)+'.lock')
    if f.exists(): return
    try: os.close(os.open(l,os.O_CREAT|os.O_EXCL))
    except FileExistsError: return
    t=time.time()
    if kind=='tab': tabular(net,held,f)
    else:
        sub=out/('_'+kind); sub.mkdir(exist_ok=True)
        s,m=([42,43,44],D.MODELS) if kind=='dl3' else ([42],['GRU'])
        D.job((net,held,sub,'cpu',s,m)); os.replace(sub/f"{net}__{held or 'SEEN'}.parquet",f)
    print(kind,net,held,round(time.time()-t),flush=True)
kinds=os.environ.get('KINDS','tab,dl').split(',')
if 'tab' in kinds:
    for n in NETS:
        for h in [None]+st(n): work('tab',n,h)
if 'dl' in kinds:
    for n in NETS:
        for h in [None]+st(n): work('dl3' if n=='Bogota' else 'gru',n,h)
