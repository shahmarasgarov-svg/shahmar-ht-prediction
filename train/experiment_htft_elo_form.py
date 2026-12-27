import sys,json,math
from pathlib import Path
from collections import Counter,defaultdict,deque
from itertools import groupby
import numpy as np
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score,f1_score,log_loss,roc_auc_score,average_precision_score
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from api.predict import load_matches
from api.htft_model import COMBOS
rows=sorted([r for r in load_matches() if r.get("htft_actual") in COMBOS],key=lambda r:(r.get("match_date",""),r.get("time","")))
dates=sorted({r["match_date"] for r in rows});cut=max(1,min(len(dates)-1,int(len(dates)*.8)));train_last=dates[cut-1]
elo=defaultdict(lambda:1500.);form=defaultdict(lambda:deque(maxlen=20));venue=defaultdict(lambda:deque(maxlen=12));league_hist=defaultdict(lambda:deque(maxlen=100))
def avg(seq,i,n=None):
 s=list(seq);s=s[-n:] if n else s
 return float(np.mean([x[i] for x in s])) if s else 0.
X=[];y=[];ds=[]
# Strict same-day isolation: build every fixture's features before applying
# any result from that calendar date to Elo or rolling form.
for day, grouped in groupby(rows, key=lambda r: r.get("match_date", "")):
 pending=[]
 for r in list(grouped):
  h,a,L=r["home_team"].strip(),r["away_team"].strip(),r.get("league","");he,ae=elo[h],elo[a]
  eh=1/(1+10**(-((he+60-ae)/400)))
  hf,af=list(form[h]),list(form[a]);hv,av=list(venue[(h,"home")]),list(venue[(a,"away")])
  x=[he,ae,he-ae,eh,avg(hf,0,5),avg(hf,1,5),avg(hf,0),avg(hf,1),avg(af,0,5),avg(af,1,5),avg(af,0),avg(af,1),
  avg(hf,0,5)-avg(af,0,5),avg(hf,1,5)-avg(af,1,5),avg(hf,2,5),avg(hf,3,5),avg(af,2,5),avg(af,3,5),
  avg(hf,2,5)-avg(af,2,5),avg(hf,3,5)-avg(af,3,5),avg(hv,0),avg(hv,1),avg(av,0),avg(av,1),
  avg(hf,4,5),avg(af,4,5),avg(hf,4,5)-avg(af,4,5),avg(league_hist[L],0)]
  x += [float(L==z) for z in ("france1","germany1","italy1","premier","spain1")]
  X.append(x);y.append(r["htft_actual"]);ds.append(r["match_date"])
  fh,fa,hh,ha=map(float,(r["ft_home"],r["ft_away"],r["ht_home"],r["ht_away"]))
  outcome=1 if fh>fa else (.5 if fh==fa else 0);k=20*(1+min(abs(fh-fa),3)*.15)
  ph=3 if fh>fa else (1 if fh==fa else 0);pa=3 if fa>fh else (1 if fa==fh else 0)
  pending.append((L,h,a,fh,fa,hh,ha,he,ae,eh,outcome,k,ph,pa))
 for L,h,a,fh,fa,hh,ha,he,ae,eh,outcome,k,ph,pa in pending:
  elo[h]=he+k*(outcome-eh);elo[a]=ae-k*(outcome-eh)
  form[h].append((fh,fa,hh,ha,ph));form[a].append((fa,fh,ha,hh,pa))
  venue[(h,"home")].append((fh,fa,hh,ha,ph));venue[(a,"away")].append((fa,fh,ha,hh,pa))
  league_hist[L].append((fh+fa,))
X=np.asarray(X);y=np.asarray(y);ds=np.asarray(ds);tr=ds<=train_last;te=~tr;xt,xv,yt,yv=X[tr],X[te],y[tr],y[te]
cnt=Counter(yt);cw={c:math.sqrt(len(yt)/(len(COMBOS)*cnt[c])) for c in cnt};sw=np.asarray([cw[c] for c in yt])
models={"rf_elo_form":RandomForestClassifier(n_estimators=500,max_depth=14,min_samples_leaf=8,max_features=.85,class_weight="balanced_subsample",random_state=61,n_jobs=-1),
"hist_elo_form":HistGradientBoostingClassifier(max_iter=260,learning_rate=.04,max_leaf_nodes=15,min_samples_leaf=22,l2_regularization=3.,random_state=62)}
results={}
for name,m in models.items():
 m.fit(xt,yt,sample_weight=sw) if name.startswith("hist") else m.fit(xt,yt)
 raw=m.predict_proba(xv);p=np.zeros((len(yv),len(COMBOS)))
 for j,c in enumerate(m.classes_):p[:,COMBOS.index(c)]=raw[:,j]
 p=np.clip(p,1e-8,None);p/=p.sum(axis=1,keepdims=True);pred=np.array([COMBOS[i] for i in p.argmax(1)])
 rt=np.isin(yv,["1/2","2/1"]);rp=p[:,COMBOS.index("1/2")]+p[:,COMBOS.index("2/1")];rd=np.isin(pred,["1/2","2/1"])
 results[name]={"accuracy":float(accuracy_score(yv,pred)),"macro_f1":float(f1_score(yv,pred,labels=list(COMBOS),average="macro",zero_division=0)),"log_loss":float(log_loss(yv,p[:,[COMBOS.index(c) for c in sorted(COMBOS)]],labels=sorted(COMBOS))),"predicted_distribution":dict(Counter(pred)),"reversal":{"support":int(rt.sum()),"predicted":int(rd.sum()),"precision":float((rt&rd).sum()/max(1,rd.sum())),"recall":float((rt&rd).sum()/max(1,rt.sum())),"auc":float(roc_auc_score(rt,rp)),"average_precision":float(average_precision_score(rt,rp)),"mean_probability":float(rp.mean())},"1_2_auc":float(roc_auc_score(yv=="1/2",p[:,COMBOS.index("1/2")])),"2_1_auc":float(roc_auc_score(yv=="2/1",p[:,COMBOS.index("2/1")]))}
 print(name,json.dumps(results[name]))
out={"method":"chronological_elo_and_form_htft","train_last_date":train_last,"test_dates":[str(sorted(ds[te].tolist())[0]),str(sorted(ds[te].tolist())[-1])],"train_rows":int(tr.sum()),"test_rows":int(te.sum()),"reversal_support":int(np.isin(yv,["1/2","2/1"]).sum()),"feature_count":len(X[0]),"models":results}
(ROOT/"HTFT_ELO_FORM_METRICS.json").write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
