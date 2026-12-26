import csv,json,math
from collections import defaultdict
from itertools import groupby
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,f1_score,log_loss,classification_report,roc_auc_score,average_precision_score
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/"htft_top5_leagues_dataset_CLEAN_5994.csv"; OUT=ROOT/"HTFT_POISSON_METRICS.json"
R=("1","X","2"); C=[f"{h}/{f}" for h in R for f in R]
def res(a,b): return "1" if a>b else ("2" if a<b else "X")
def inv(x): return "2" if x=="1" else ("1" if x=="2" else "X")
def dist(rows):
 ht={x:1.2 for x in R}; cond={x:{y:1.2 for y in R} for x in R}
 newest=list(reversed(rows[-20:]))
 for i,z in enumerate(newest):
  w=1/(1+i/12)
  h=res(z[0],z[1]); f=res(z[2],z[3])
  ht[h]+=w; cond[h][f]+=w
 total=sum(ht.values()); hp={x:ht[x]/total for x in R}
 cp={}
 for h in R:
  t=sum(cond[h].values()); cp[h]={f:cond[h][f]/t for f in R}
 return hp,cp
def team_profile(rows,role):
 allp=dist(rows[-20:])
 vp=dist([z for z in rows if z[4]==role][-20:])
 hp={x:.4*allp[0][x]+.6*vp[0][x] for x in R}
 cp={h:{f:.4*allp[1][h][f]+.6*vp[1][h][f] for f in R} for h in R}
 return hp,cp
def predict(home,away,hist):
 h=team_profile(hist[home],"H"); a=team_profile(hist[away],"A")
 ht_raw={x:math.sqrt(h[0][x]*a[0][inv(x)]) for x in R}; z=sum(ht_raw.values())
 ht={x:ht_raw[x]/z for x in R}; p={c:0. for c in C}
 for hs in R:
  raw={ft:math.sqrt(h[1][hs][ft]*a[1][inv(hs)][inv(ft)]) for ft in R}
  zz=sum(raw.values())
  for ft in R:p[hs+"/"+ft]=ht[hs]*raw[ft]/zz
 zz=sum(p.values());return {k:v/zz for k,v in p.items()}
with DATA.open(encoding="utf-8-sig",newline="") as f: ms=sorted(csv.DictReader(f),key=lambda x:(x["match_date"],x.get("time","")))
days=sorted({m["match_date"] for m in ms}); cut=days[max(1,int(len(days)*.8))-1]
hist=defaultdict(list); y=[]; ps=[]
for day,g in groupby(ms,key=lambda x:x["match_date"]):
 pending=[]
 for m in list(g):
  try: hh,ha,fh,fa=map(float,(m["ht_home"],m["ht_away"],m["ft_home"],m["ft_away"]))
  except: continue
  if day>cut:
   pp=predict(m["home_team"].strip(),m["away_team"].strip(),hist)
   label=m.get("htft_actual") or res(hh,ha)+"/"+res(fh,fa)
   if label in C:y.append(label);ps.append([pp[c] for c in C])
  pending.append((m["home_team"].strip(),m["away_team"].strip(),hh,ha,fh,fa))
 for h,a,hh,ha,fh,fa in pending:
  hist[h].append((hh,ha,fh,fa,"H"));hist[a].append((ha,hh,fa,fh,"A"))
y=np.array(y);p=np.array(ps);labels=np.array(C)[p.argmax(axis=1)];rep=classification_report(y,labels,labels=C,output_dict=True,zero_division=0)
rev=np.isin(y,["1/2","2/1"]); rp=np.isin(labels,["1/2","2/1"]); revp=p[:,[C.index("1/2"),C.index("2/1")]].sum(axis=1)
m={"method":"factorized_team_ht_transition","train_last_date":cut,"test_rows":int(len(y)),"accuracy":float(accuracy_score(y,labels)),"macro_f1":float(f1_score(y,labels,labels=C,average="macro",zero_division=0)),"log_loss":float(log_loss(y,p,labels=sorted(C))),"predicted_distribution":{c:int(sum(labels==c)) for c in C},"per_class":{c:{k:float(v) for k,v in rep[c].items()} for c in C},"reversal_support":int(rev.sum()),"reversal_predicted":int(rp.sum()),"reversal_precision":float(sum(rev&rp)/max(1,rp.sum())),"reversal_recall":float(sum(rev&rp)/max(1,rev.sum())),"reversal_auc":float(roc_auc_score(rev,revp)),"reversal_average_precision":float(average_precision_score(rev,revp)),"mean_reversal_probability":float(revp.mean()),"mean_reversal_probability_actual":float(revp[rev].mean()),"mean_reversal_probability_other":float(revp[~rev].mean())}
OUT.write_text(json.dumps(m,indent=2));print(json.dumps(m,indent=2))
