import csv,json,math
from collections import defaultdict
from itertools import groupby
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,f1_score,log_loss,classification_report
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/"htft_top5_leagues_dataset_CLEAN_5994.csv"; OUT=ROOT/"HTFT_POISSON_METRICS.json"
C=[f"{h}/{f}" for h in "1X2" for f in "1X2"]
def res(a,b): return "1" if a>b else ("2" if a<b else "X")
def pois(x):
 x=max(.05,min(float(x),4)); p=[math.exp(-x)]
 for k in range(1,8): p.append(p[-1]*x/k)
 p[-1]+=max(0,1-sum(p)); return p
def prof(rows,prior):
 if not rows:return prior,0
 n=len(rows); cols=list(zip(*rows)); return tuple((sum(cols[i])+prior[i]*6)/(n+6) for i in range(4)),n
def pred(home,away,hist,prior):
 def get(t,venue):
  rows=hist[t]; a,an=prof(rows[-20:],prior); v,vn=prof([r for r in rows if r[4]==venue][-20:],prior)
  return tuple(.4*x+.6*y for x,y in zip(a,v)),an,vn
 h,hn,hvn=get(home,"H"); a,an,avn=get(away,"A")
 l=[max(.05,(h[0]+a[1])/2),max(.05,(a[0]+h[1])/2),max(.05,(h[2]+a[3])/2),max(.05,(a[2]+h[3])/2)]
 d=[pois(x) for x in l]; p={c:0. for c in C}
 for hh,ph in enumerate(d[0]):
  for ha,pa in enumerate(d[1]):
   ht=res(hh,ha)
   for sh,ps in enumerate(d[2]):
    for sa,psa in enumerate(d[3]): p[ht+"/"+res(hh+sh,ha+sa)]+=ph*pa*ps*psa
 z=sum(p.values()); return {k:v/z for k,v in p.items()}
with DATA.open(encoding="utf-8-sig",newline="") as f: ms=sorted(csv.DictReader(f),key=lambda x:(x["match_date"],x.get("time","")))
days=sorted({m["match_date"] for m in ms}); cut=days[max(1,int(len(days)*.8))-1]
hist=defaultdict(list); th=ts=nprior=0.; y=[]; ps=[]
for day,g in groupby(ms,key=lambda x:x["match_date"]):
 pending=[]
 for m in list(g):
  try: hh,ha,fh,fa=map(float,(m["ht_home"],m["ht_away"],m["ft_home"],m["ft_away"]))
  except: continue
  if day>cut:
   pr=(max(.05,th/(2*nprior)),)*2+(max(.05,ts/(2*nprior)),)*2 if nprior else (.6,.6,.7,.7)
   pp=pred(m["home_team"].strip(),m["away_team"].strip(),hist,pr)
   label=m.get("htft_actual") or res(hh,ha)+"/"+res(fh,fa)
   if label in C:y.append(label);ps.append([pp[c] for c in C])
  pending.append((m["home_team"].strip(),m["away_team"].strip(),hh,ha,fh,fa))
 for h,a,hh,ha,fh,fa in pending:
  hist[h].append((hh,ha,fh-hh,fa-ha,"H"));hist[a].append((ha,hh,fa-ha,fh-hh,"A"))
  th+=hh+ha;ts+=(fh-hh)+(fa-ha);nprior+=1
y=np.array(y);p=np.array(ps); labels=np.array(C)[p.argmax(axis=1)];r=classification_report(y,labels,labels=C,output_dict=True,zero_division=0)
rev=np.isin(y,["1/2","2/1"]); rp=np.isin(labels,["1/2","2/1"])
m={"method":"poisson_half_by_half_score_simulation","train_last_date":cut,"test_rows":len(y),"accuracy":accuracy_score(y,labels),"macro_f1":f1_score(y,labels,labels=C,average="macro",zero_division=0),"log_loss":log_loss(y,p,labels=C),"predicted_distribution":{c:int(sum(labels==c)) for c in C},"per_class":{c:{k:float(v) for k,v in r[c].items()} for c in C},"reversal_support":int(rev.sum()),"reversal_predicted":int(rp.sum()),"reversal_precision":float(sum(rev&rp)/max(1,rp.sum())),"reversal_recall":float(sum(rev&rp)/max(1,rev.sum()))}
OUT.write_text(json.dumps(m,indent=2));print(json.dumps(m,indent=2))
