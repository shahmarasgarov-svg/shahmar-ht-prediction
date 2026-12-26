import csv,json,math
from collections import defaultdict
from itertools import groupby
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,f1_score,log_loss,classification_report
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/"htft_top5_leagues_dataset_CLEAN_5994.csv"; OUT=ROOT/"HTFT_POISSON_METRICS.json"
R=("1","X","2"); C=[f"{h}/{f}" for h in R for f in R]
def res(a,b): return "1" if a>b else ("2" if a<b else "X")
def inverse(x): return "2" if x=="1" else ("1" if x=="2" else "X")
def pois(x):
 x=max(.05,min(float(x),4)); p=[math.exp(-x)]
 for k in range(1,8): p.append(p[-1]*x/k)
 p[-1]+=max(0,1-sum(p)); return p
def mean_rate(rows,idx,prior,pn=8):
 if not rows:return prior
 return (sum(r[idx] for r in rows)+prior*pn)/(len(rows)+pn)
def global_priors(hist):
 ht_f=[]; ht_a=[]; states={s:[[],[]] for s in R}
 for rows in hist.values():
  for r in rows:
   ht_f.append(r[0]); ht_a.append(r[1]); states[r[4]][0].append(r[2]);states[r[4]][1].append(r[3])
 base=(sum(ht_f)/max(1,len(ht_f)),sum(ht_a)/max(1,len(ht_a)))
 sp={s:(sum(v[0])/max(1,len(v[0])),sum(v[1])/max(1,len(v[1]))) for s,v in states.items()}
 return base,sp
def team_profile(rows,base,sp):
 overall=rows[-20:]; venue=[r for r in rows if r[5] in ("H","A")][-20:]
 ht=(.4*mean_rate(overall,0,base[0])+.6*mean_rate(venue,0,base[0]),
     .4*mean_rate(overall,1,base[1])+.6*mean_rate(venue,1,base[1]))
 cond={}
 for state in R:
  allstate=[r for r in rows[-50:] if r[4]==state]
  vstate=[r for r in rows if r[5] in ("H","A") and r[4]==state][-30:]
  # For each state, team second-half goals for and against are separately shrunk.
  f=.4*mean_rate(allstate,2,sp[state][0],10)+.6*mean_rate(vstate,2,sp[state][0],10)
  a=.4*mean_rate(allstate,3,sp[state][1],10)+.6*mean_rate(vstate,3,sp[state][1],10)
  cond[state]=(f,a)
 return ht,cond
def predict(home,away,hist,base,sp):
 h=team_profile(hist[home],base,sp); a=team_profile(hist[away],base,sp)
 lht=max(.05,(h[0][0]+a[0][1])/2); lat=max(.05,(a[0][0]+h[0][1])/2)
 dh,da=pois(lht),pois(lat); p={c:0. for c in C}
 for hh,ph in enumerate(dh):
  for ha,pa in enumerate(da):
   state=res(hh,ha); away_state=inverse(state)
   lsh=max(.05,(h[1][state][0]+a[1][away_state][1])/2)
   lsa=max(.05,(a[1][away_state][0]+h[1][state][1])/2)
   dsh,dsa=pois(lsh),pois(lsa)
   for sh,ps in enumerate(dsh):
    for sa,psa in enumerate(dsa): p[state+"/"+res(hh+sh,ha+sa)]+=ph*pa*ps*psa
 z=sum(p.values()); return {k:v/z for k,v in p.items()}
with DATA.open(encoding="utf-8-sig",newline="") as f: ms=sorted(csv.DictReader(f),key=lambda x:(x["match_date"],x.get("time","")))
days=sorted({m["match_date"] for m in ms}); cut=days[max(1,int(len(days)*.8))-1]
hist=defaultdict(list); y=[]; ps=[]
for day,g in groupby(ms,key=lambda x:x["match_date"]):
 pending=[]
 for m in list(g):
  try: hh,ha,fh,fa=map(float,(m["ht_home"],m["ht_away"],m["ft_home"],m["ft_away"]))
  except: continue
  if day>cut:
   base,sp=global_priors(hist)
   pp=predict(m["home_team"].strip(),m["away_team"].strip(),hist,base,sp)
   label=m.get("htft_actual") or res(hh,ha)+"/"+res(fh,fa)
   if label in C:y.append(label);ps.append([pp[c] for c in C])
  pending.append((m["home_team"].strip(),m["away_team"].strip(),hh,ha,fh,fa))
 for h,a,hh,ha,fh,fa in pending:
  hist[h].append((hh,ha,fh-hh,fa-ha,res(hh,ha),"H"))
  hist[a].append((ha,hh,fa-ha,fh-hh,inverse(res(hh,ha)),"A"))
y=np.array(y);p=np.array(ps); labels=np.array(C)[p.argmax(axis=1)];r=classification_report(y,labels,labels=C,output_dict=True,zero_division=0)
rev=np.isin(y,["1/2","2/1"]); rp=np.isin(labels,["1/2","2/1"])
m={"method":"state_conditioned_second_half_poisson","train_last_date":cut,"test_rows":len(y),"accuracy":float(accuracy_score(y,labels)),"macro_f1":float(f1_score(y,labels,labels=C,average="macro",zero_division=0)),"log_loss":float(log_loss(y,p,labels=sorted(C))),"predicted_distribution":{c:int(sum(labels==c)) for c in C},"per_class":{c:{k:float(v) for k,v in r[c].items()} for c in C},"reversal_support":int(rev.sum()),"reversal_predicted":int(rp.sum()),"reversal_precision":float(sum(rev&rp)/max(1,rp.sum())),"reversal_recall":float(sum(rev&rp)/max(1,rev.sum()))}
OUT.write_text(json.dumps(m,indent=2));print(json.dumps(m,indent=2))
