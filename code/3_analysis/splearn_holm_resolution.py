"""Check of Monte-Carlo resolution: Holm over the 108 spatial comparisons with 200,000 instead of 5,000 station resamples, three generator seeds.
Usage: python splearn_holm_resolution.py <splearn_per_station.csv> <strict_rmse_per_station.csv> <splearn_summary.csv> <out.csv>"""
import sys, numpy as np, pandas as pd
X=pd.read_csv(sys.argv[1]).set_index("station"); T=pd.read_csv(sys.argv[2]); S=pd.read_csv(sys.argv[3]); S=S[S.variant!="base"].reset_index(drop=True); B=200000
def run(seed):
    rng=np.random.default_rng(seed); P=[]
    for _,q in S.iterrows():
        x=X[X.network==q.network]; b=T[T.network==q.network].set_index("station")[q.best_baseline].reindex(x.index)
        r=(x[[c for c in x if c.startswith(f"{q.model}|{q.variant}|")]].mean(axis=1)/b-1).values; k=0; g=0
        assert abs(100*r.mean()-q.effect_pct)<1e-6
        for _ in range(4):
            m=r[rng.integers(0,len(r),(B//4,len(r)))].mean(1); k+=(m<=0).sum(); g+=(m>=0).sum()
        P.append(min(1,2*min((k+1)/(B+1),(g+1)/(B+1))))
    P=np.array(P); o=np.argsort(P); a=np.empty(len(P)); z=0
    for i,j in enumerate(o): z=max(z,min(1,(len(P)-i)*P[j])); a[j]=z
    return P,a
out=S[["network","model","variant","effect_pct","p_holm","verdict"]].rename(columns={"p_holm":"p_holm_5000","verdict":"verdict_5000"})
for s in (5,6,7):
    p,a=run(s); out[f"p_holm_200k_s{s}"]=a; v=np.where(a<.05,np.where(S.effect_pct<0,"better","worse"),"inconclusive"); out[f"verdict_200k_s{s}"]=v; print(s,pd.Series(v).value_counts().to_dict())
out.to_csv(sys.argv[4],index=False); print(out[out.verdict_5000!=out.verdict_200k_s5].drop(columns=["verdict_200k_s6","verdict_200k_s7"]).round(4).to_string()); print("seeds agree",bool(((out.verdict_200k_s5==out.verdict_200k_s6)&(out.verdict_200k_s5==out.verdict_200k_s7)).all())); print(out.groupby("network").verdict_200k_s5.value_counts().unstack(fill_value=0))
