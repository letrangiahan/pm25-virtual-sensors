"""Figures of the paper (fig_map, fig1, fig4, fig_station_penalties), from the csv files in results/.
Usage: python paper_figures.py <Measurement_station_info.csv of the Seoul data> <figures_dir>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
OUT=Path(sys.argv[2]); OUT.mkdir(parents=True,exist_ok=True)
BL,OR,AQ,INK,INK2,GR="#257de0","#f47230","#00b894","#191919","#666666","#e6e6e6"; COL={"Ridge":OR,"LightGBM":BL,"MLP":AQ}
plt.rcParams.update({"font.size":8.5,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":INK2,"xtick.color":INK2,"ytick.color":INK2,"axes.labelcolor":INK})
NETS=["Seoul","Slovenia","London","HongKong","Bogota","Oslo","Portland","Beijing","Hyderabad","Delhi","Bengaluru","HCMC"]; NM={"HongKong":"Hong Kong","Bogota":"Bogotá"}
S=pd.read_csv(HERE.parent.parent/'results/1_one_station_hidden/summary_full.csv')
# Fig 1 heterogeneity: two panels, CV and station count
fig,ax=plt.subplots(1,2,figsize=(6.6,2.9),sharey=True)
A=S[S.tag.isin(NETS)]; x=A[A.model=="Ridge"].set_index('tag').loc[NETS]; e=np.array([x.gap_mean_pct-x.gap_ci_lo,x.gap_ci_hi-x.gap_mean_pct])
jit=np.array([{"Hyderabad":-.9,"Delhi":-.3,"Bengaluru":.3,"HCMC":.9}.get(t,0) for t in NETS])
for a,xs in ((ax[0],x.cv_station_means.values),(ax[1],x.n_stations.values+jit)):
    a.errorbar(xs,x.gap_mean_pct,yerr=e,fmt='o',ms=7,color=BL,elinewidth=1.6,mec='white',mew=1,zorder=3); a.axhline(0,color=INK2,lw=.8); a.grid(color=GR,zorder=0)
L0={"Portland":(0,-24,'center'),"Hyderabad":(-7,0,'right'),"Bengaluru":(7,0,'left'),"Delhi":(7,0,'left'),"London":(-14,-11,'center'),"HongKong":(0,-13,'center'),"Oslo":(3,-14,'center'),"Seoul":(0,7,'center'),"HCMC":(7,0,'left')}
L1={"Portland":(0,-22,'center'),"London":(6,-11,'center'),"HongKong":(-6,-11,'center'),"Hyderabad":(-6,3,'right'),"Delhi":(-6,10,'right'),"Bengaluru":(6,4,'left'),"HCMC":(6,0,'left')}
for k,(a,xs,L) in enumerate(((ax[0],x.cv_station_means.values,L0),(ax[1],x.n_stations.values+jit,L1))):
    for t,u,v,h in zip(NETS,xs,x.gap_mean_pct,x.gap_ci_hi):
        dx,dy,ha=L.get(t,(0,None,'center')); 
        if dy is None: a.annotate(NM.get(t,t),(u,h),xytext=(0,4),textcoords='offset points',ha='center',fontsize=7)
        else: a.annotate(NM.get(t,t),(u,v),xytext=(dx,dy),textcoords='offset points',ha=ha,fontsize=7,va='center')
ax[0].set_ylabel("Ridge unseen vs. seen RMSE (%)"); ax[0].set_xlabel("CV of station mean PM$_{2.5}$"); ax[1].set_xlabel("Number of stations"); ax[1].set_xlim(.5,26.5); ax[0].set_ylim(-1.9,8); fig.tight_layout(); fig.savefig(OUT/'fig1_heterogeneity_vs_gap.png',dpi=300)
# Fig stations: add new networks
X=pd.read_csv(HERE.parent.parent/'results/6_number_of_stations/sub_strict_station.csv'); X=X[X.model=="Ridge"]; sub=X.groupby(["network","k","rep"]).pen.mean().reset_index()
C={"Seoul":BL,"Slovenia":OR,"Beijing":AQ}; OF={"Seoul":-.25,"Slovenia":0,"Beijing":.25}; R=S[S.model=="Ridge"].set_index('tag')
fig,ax=plt.subplots(figsize=(5.2,3.1))
for n,g in sub.groupby('network'):
    ax.scatter(g.k+OF[n],100*g.pen,s=22,color=C[n],alpha=.75,label=f"{n} subsets",zorder=3,edgecolor='white',linewidth=.6); m=g.groupby('k').pen.mean(); ax.plot(m.index+OF[n],100*m.values,color=C[n],lw=1.5,zorder=2)
six={"Delhi":6,"Hyderabad":5,"Bengaluru":-2,"HCMC":-4}; dn={"Portland":8,"Beijing":15,"London":-20,"Oslo":-20,"HongKong":-12}
for n in NETS:
    x,y=R.loc[n,'n_stations'],R.loc[n,'gap_mean_pct']
    if n in six: x-=.7; ax.scatter(x,y,s=36,color=INK,zorder=4); ax.annotate(n,(x,y),xytext=(-6,six[n]-3),textcoords='offset points',fontsize=7,ha='right')
    else:
        ax.scatter(x,y,s=36,color=INK,zorder=4,label="full network" if n=="Seoul" else None); ax.annotate(NM.get(n,n),(x,y),xytext=(0,dn.get(n,-12)),textcoords='offset points',fontsize=7,ha='center')
ax.set_xlim(1.2,26.5); ax.set_xticks([6,9,12,15,18,21,25]); ax.set_ylim(-3,24); ax.axhline(0,color=INK2,lw=.8); ax.set_xlabel("Number of stations in the network or subset"); ax.set_ylabel("Ridge unseen vs. seen RMSE (%)"); ax.grid(color=GR,zorder=0); ax.legend(frameon=False,fontsize=7); fig.tight_layout(); fig.savefig(OUT/'fig4_stations.png',dpi=300)
# Station maps
o=pd.concat([pd.read_csv(HERE.parent.parent/'data/stations/station_metadata.csv').replace({'city':{'TP.HCM':'HCMC'}}),pd.read_csv(HERE.parent.parent/'data/stations/station_metadata_india.csv'),pd.read_csv(HERE.parent.parent/'data/stations/station_metadata_slovenia.csv')]+[pd.read_csv(HERE.parent.parent/'data/stations/station_metadata_openaq.csv')])[['city','station_id','latitude','longitude']]
s=pd.read_csv(sys.argv[1]); o=pd.concat([o,pd.DataFrame(dict(city='Seoul',station_id=s.iloc[:,1],latitude=s.Latitude,longitude=s.Longitude))])
fig,axs=plt.subplots(3,4,figsize=(6.0,4.6)); order=["Seoul","Beijing","Delhi","HCMC","Slovenia","Bengaluru","Hyderabad","London","HongKong","Bogota","Oslo","Portland"]
near={}
for a,n in zip(axs.flat,order):
    g=o[o.city==n]; la,lo=g.latitude.mean(),g.longitude.mean(); x=(g.longitude-lo)*111.32*np.cos(np.radians(la)); y=(g.latitude-la)*110.57
    P=np.c_[x,y]; d=np.hypot(*(P[:,None]-P[None]).transpose(2,0,1)); np.fill_diagonal(d,np.inf); near[n]=(len(g),round(d.min(1).mean(),1),round(d[np.isfinite(d)].max(),0))
    a.scatter(x,y,s=14,color=BL,edgecolor='white',linewidth=.8,zorder=3); L=max(np.abs(x-(x.max()+x.min())/2).max(),np.abs(y-(y.max()+y.min())/2).max())*1.25; cx,cy=(x.max()+x.min())/2,(y.max()+y.min())/2
    a.set_xlim(cx-L,cx+L); a.set_ylim(cy-L*1.0,cy+L); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values(): sp.set_visible(True); sp.set_color(GR)
    bar=[1,2,5,10,20,50,100]; b=max(v for v in bar if v<=L*.8); a.plot([cx-L*.9,cx-L*.9+b],[cy-L*.88]*2,color=INK,lw=2,solid_capstyle='butt'); a.text(cx-L*.9,cy-L*.82,f"{b} km",fontsize=7,va='bottom')
    a.set_title(f"{NM.get(n,n)} ({len(g)})",loc='left',fontsize=8)
fig.tight_layout(); fig.savefig(OUT/'fig_map.png',dpi=300); print(near)
# station-level penalties
J=pd.read_csv(HERE.parent.parent/'results/7_station_level_and_high_days/station_level_data.csv'); fig,ax=plt.subplots(figsize=(5.4,3.5)); r=np.random.default_rng(3); order2=NETS[::-1]
for m,o_ in (("Ridge",.18),("LightGBM",-.18)):
    for i,n in enumerate(order2):
        v=J[(J.model==m)&(J.network==n)].gap_pct.values; ax.scatter(np.clip(v,None,20),i+o_+r.uniform(-.1,.1,len(v)),s=20,color=COL[m],alpha=.8,edgecolor='white',linewidth=.5,zorder=3,label=m if i==0 else None)
i=order2.index("HCMC"); ax.annotate("S4: +91%",(20,i-.18),xytext=(-8,-2),textcoords='offset points',ha='right',va='center',fontsize=7)
ax.set_yticks(range(len(order2)),[NM.get(n,n) for n in order2]); ax.axvline(0,color=INK2,lw=.8); ax.grid(axis='x',color=GR,zorder=0); ax.set_xlabel("Unseen vs. seen RMSE at one station (%)"); ax.legend(frameon=False,loc='upper right',fontsize=7); fig.tight_layout(); fig.savefig(OUT/'fig_station_penalties.png',dpi=300)

