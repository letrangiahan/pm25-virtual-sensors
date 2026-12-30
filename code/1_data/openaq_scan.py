import requests,re,gzip,io,csv,sys,json
from concurrent.futures import ThreadPoolExecutor
from requests.adapters import HTTPAdapter
from urllib3.util import Retry
B="https://openaq-data-archive.s3.amazonaws.com"
S=requests.Session(); S.mount("https://",HTTPAdapter(pool_maxsize=96,max_retries=Retry(4,backoff_factor=.4,status_forcelist=[500,502,503,504])))
def one(i):
    out=[]
    for ym in ("year=2023/month=02","year=2024/month=08"):
        try:
            x=S.get(B,params={"list-type":2,"prefix":f"records/csv.gz/locationid={i}/{ym}/","max-keys":31},timeout=30).text
            k=re.findall(r"<Key>([^<]+)</Key>",x)
            if not k: continue
            t=S.get(f"{B}/{k[len(k)//2]}",timeout=30).content
            r=list(csv.DictReader(io.StringIO(gzip.decompress(t).decode("utf8","replace"))))
            pm=[q for q in r if q["parameter"]=="pm25"]
            if pm: out.append(dict(id=i,ym=ym,name=pm[0]["location"],lat=pm[0]["lat"],lon=pm[0]["lon"],units=pm[0]["units"],n=len(pm),days=len(k),pars=sorted({q["parameter"] for q in r}),dt=pm[0]["datetime"]))
        except Exception as e: out.append(dict(id=i,ym=ym,err=repr(e)[:80]))
    return out
a,b=int(sys.argv[1]),int(sys.argv[2])
with ThreadPoolExecutor(80) as ex, open(f"scan_{a}_{b}.jsonl","w") as f:
    for r in ex.map(one,range(a,b)):
        for q in r: f.write(json.dumps(q)+"\n")
