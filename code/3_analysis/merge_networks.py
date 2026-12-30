"""Add the runs of the five newest networks to per_station_full.csv and network_info_full.json (rows of these networks already there are replaced).
Usage: AIR_DATA=... python merge_networks.py <dir of merge_new.py output> <out_dir>"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "2_models"))
import run_full as RF
G=Path(__file__).resolve().parent.parent.parent/"results/1_one_station_hidden"; N=Path(os.environ['AIR_DATA'])/'extra'; R=Path(sys.argv[1]); O=Path(sys.argv[2]); O.mkdir(parents=True,exist_ok=True)
NEW=["London","HongKong","Bogota","Oslo","Portland"]
P=RF.P; P4=RF.P4
info=json.loads((G/'network_info_full.json').read_text()); lev=[]
for n in NEW:
    c=json.loads((N/n/'network.json').read_text())
    df=P.regularize(pd.read_csv(N/n/'data.csv',parse_dates=['t'])); df,mask=RF.mask_stuck(df,["PM2.5"]+c['met'])
    h=P4.heterogeneity(df); tot=int(df['PM2.5'].notna().sum())+mask['PM2.5']
    info[n]={"city":n,"stations":int(df.station.nunique()),"start":str(df.t.min()),"end":str(df.t.max()),"split":c['split'],"masked_values":mask,"pm_masked_share":mask['PM2.5']/tot,**h}
    print(n,info[n], 'PM mean',round(df['PM2.5'].mean(),1),'range of station means',df.groupby('station')['PM2.5'].mean().agg(['min','max']).round(1).tolist(),
      'missing met', df[c['met']].isna().mean().round(2).to_dict())
(O/'network_info_full.json').write_text(json.dumps(info,indent=1,default=str))
old=pd.read_csv(G/'per_station_full.csv'); old=old[~old.city.isin(NEW)]
pd.concat([old]+[pd.read_csv(R/f'per_station_{n}.csv') for n in NEW]).to_csv(O/'per_station_full.csv',index=False)
