import sys, json, math
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from api.predict import load_matches, build_features
from api.htft_model import COMBOS

RESULTS = ("1", "X", "2")
def result(a, b):
    return "1" if a > b else ("2" if a < b else "X")

def profile(items):
    # items are newest-first tuples: (HT result, FT result)
    out = []
    for scope in (items[:10], items[:30], items):
        n = len(scope)
        counts = {c: 1.0 for c in COMBOS}
        for ht, ft in scope:
            counts[f"{ht}/{ft}"] += 1.0
        total = sum(counts.values())
        out.extend(counts[c] / total for c in COMBOS)
        ht_counts = {h: 1.0 for h in RESULTS}
        for ht, _ in scope:
            ht_counts[ht] += 1.0
        ht_total = sum(ht_counts.values())
        out.extend(ht_counts[h] / ht_total for h in RESULTS)
        for ht in RESULTS:
            den = sum(counts[f"{ht}/{ft}"] for ft in RESULTS)
            out.extend(counts[f"{ht}/{ft}"] / den for ft in RESULTS)
        out.append(math.log1p(n))
    return out

rows = sorted(load_matches(), key=lambda r: (r.get("match_date", ""), r.get("time", "")))
rows = [r for r in rows if r.get("htft_actual") in COMBOS]
dates = sorted({r["match_date"] for r in rows})
cut = max(1, min(len(dates)-1, int(len(dates)*0.80)))
train_last = dates[cut-1]
hist = defaultdict(list)
X, y, row_dates = [], [], []
for day in dates:
    day_rows = [r for r in rows if r["match_date"] == day]
    pending = []
    for r in day_rows:
        h, a = r["home_team"].strip(), r["away_team"].strip()
        base, _, _ = build_features({"league":r["league"],"home_team":h,"away_team":a,"match_date":day})
        names = list(base)
        vals = [float(base[k]) for k in names]
        # Each team's prior HT->FT transition profile; all matches on this date
        # are featurized before any same-day results are added.
        vals += profile(hist[h])
        vals += profile(hist[a])
        # Directly expose team-specific lead/trail reversal tendencies.
        for team in (h, a):
            prior = hist[team][:30]
            vals.append((sum(1 for ht,ft in prior if (ht,ft) in (("1","2"),("2","1"))) + 1.0)/(len(prior)+3.0))
        X.append(vals)
        label = r["htft_actual"]
        y.append(label)
        row_dates.append(day)
        pending.append((h,a,result(float(r["ht_home"]),float(r["ht_away"])),result(float(r["ft_home"]),float(r["ft_away"]))))
    for h,a,ht,ft in pending:
        hist[h].insert(0,(ht,ft))
        hist[a].insert(0,({"1":"2","2":"1","X":"X"}[ht],{"1":"2","2":"1","X":"X"}[ft]))

X = np.asarray(X,dtype=float)
y = np.asarray(y)
row_dates = np.asarray(row_dates)
tr = row_dates <= train_last
te = ~tr
Xtr,Xte,ytr,yte = X[tr],X[te],y[tr],y[te]
ht_tr = np.asarray([v.split("/")[0] for v in ytr])
ht_te = np.asarray([v.split("/")[0] for v in yte])
ft_tr = np.asarray([v.split("/")[1] for v in ytr])

def aligned(model, data, labels):
    raw = model.predict_proba(data)
    out = np.zeros((len(data),len(labels)))
    for j,c in enumerate(model.classes_):
        out[:,labels.index(c)] = raw[:,j]
    return np.clip(out,1e-8,None)

def sample_weight(labels, classes, power=0.5):
    counts = Counter(labels)
    return np.asarray([(len(labels)/(len(classes)*counts[c]))**power for c in labels],dtype=float)

def score(name, probs):
    probs = np.clip(probs,1e-9,None)
    probs /= probs.sum(axis=1,keepdims=True)
    pred = np.asarray(COMBOS)[probs.argmax(axis=1)]
    rev_true = np.isin(yte,("1/2","2/1"))
    rev_prob = probs[:,COMBOS.index("1/2")]+probs[:,COMBOS.index("2/1")]
    rev_pred = np.isin(pred,("1/2","2/1"))
    out = {
      "accuracy":float(accuracy_score(yte,pred)),
      "macro_f1":float(f1_score(yte,pred,labels=list(COMBOS),average="macro",zero_division=0)),
      "log_loss":float(log_loss(yte,probs[:,[COMBOS.index(c) for c in sorted(COMBOS)]],labels=sorted(COMBOS))),
      "predicted_distribution":dict(Counter(pred)),
      "reversal":{"actual":int(rev_true.sum()),"predicted":int(rev_pred.sum()),
        "precision":float((rev_true&rev_pred).sum()/max(1,rev_pred.sum())),
        "recall":float((rev_true&rev_pred).sum()/max(1,rev_true.sum())),
        "auc":float(roc_auc_score(rev_true,rev_prob)),
        "average_precision":float(average_precision_score(rev_true,rev_prob)),
        "precision_at_actual_count":float(rev_true[np.argsort(-rev_prob)[:int(rev_true.sum())]].mean())},
      "per_reversal_class":{}
    }
    for c in ("1/2","2/1"):
        col=probs[:,COMBOS.index(c)]
        out["per_reversal_class"][c]={
          "predicted":int(np.sum(pred==c)),
          "precision":float(np.sum((pred==c)&(yte==c))/max(1,np.sum(pred==c))),
          "recall":float(np.sum((pred==c)&(yte==c))/max(1,np.sum(yte==c))),
          "auc":float(roc_auc_score(yte==c,col)),
          "average_precision":float(average_precision_score(yte==c,col))
        }
    return out

def run_two_stage(kind):
    if kind=="hist":
        ht_model=HistGradientBoostingClassifier(max_iter=260,learning_rate=0.035,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=3.0,random_state=121)
        ht_model.fit(Xtr,ht_tr,sample_weight=sample_weight(ht_tr,RESULTS,0.5))
        cond={}
        for h in RESULTS:
            mask=ht_tr==h
            m=HistGradientBoostingClassifier(max_iter=220,learning_rate=0.035,max_leaf_nodes=12,min_samples_leaf=12,l2_regularization=3.0,random_state=130+RESULTS.index(h))
            labels=ft_tr[mask]
            m.fit(Xtr[mask],labels,sample_weight=sample_weight(labels,RESULTS,0.5))
            cond[h]=m
    else:
        ht_model=RandomForestClassifier(n_estimators=500,max_depth=11,min_samples_leaf=8,max_features=0.85,class_weight="balanced_subsample",random_state=131,n_jobs=-1)
        ht_model.fit(Xtr,ht_tr)
        cond={}
        for h in RESULTS:
            mask=ht_tr==h
            m=RandomForestClassifier(n_estimators=400,max_depth=10,min_samples_leaf=5,max_features=0.85,class_weight="balanced_subsample",random_state=140+RESULTS.index(h),n_jobs=-1)
            m.fit(Xtr[mask],ft_tr[mask])
            cond[h]=m
    hp=aligned(ht_model,Xte,list(RESULTS))
    joint=np.zeros((len(Xte),len(COMBOS)))
    for hi,h in enumerate(RESULTS):
        cp=aligned(cond[h],Xte,list(RESULTS))
        for fi,f in enumerate(RESULTS):
            joint[:,COMBOS.index(f"{h}/{f}")]=hp[:,hi]*cp[:,fi]
    return joint

results={}
for kind in ("hist","rf"):
    matrix=run_two_stage(kind)
    results[f"two_stage_{kind}"]=score(kind,matrix)
    print(f"two_stage_{kind}",json.dumps(results[f"two_stage_{kind}"]))

def cat_model(seed):
    return CatBoostClassifier(
        iterations=650, depth=5, learning_rate=0.035,
        loss_function="MultiClass", auto_class_weights="SqrtBalanced",
        l2_leaf_reg=6.0, random_seed=seed, verbose=False,
        allow_writing_files=False, thread_count=-1
    )

# CatBoost direct nine-class and conditional two-stage candidates.
direct_cb=cat_model(151)
direct_cb.fit(Xtr,ytr)
direct_raw=direct_cb.predict_proba(Xte)
direct_probs=np.zeros((len(Xte),len(COMBOS)))
for j,c in enumerate(direct_cb.classes_):
    direct_probs[:,COMBOS.index(str(c))]=direct_raw[:,j]
results["catboost_direct_9class"]=score("catboost_direct_9class",direct_probs)
print("catboost_direct_9class",json.dumps(results["catboost_direct_9class"]))

cb_ht=cat_model(152)
cb_ht.fit(Xtr,ht_tr)
cb_hp=aligned(cb_ht,Xte,list(RESULTS))
cb_joint=np.zeros((len(Xte),len(COMBOS)))
for hi,h in enumerate(RESULTS):
    mask=ht_tr==h
    cb_ft=cat_model(160+hi)
    cb_ft.fit(Xtr[mask],ft_tr[mask])
    cb_fp=aligned(cb_ft,Xte,list(RESULTS))
    for fi,ft in enumerate(RESULTS):
        cb_joint[:,COMBOS.index(f"{h}/{ft}")]=cb_hp[:,hi]*cb_fp[:,fi]
results["two_stage_catboost"]=score("two_stage_catboost",cb_joint)
print("two_stage_catboost",json.dumps(results["two_stage_catboost"]))
report={
 "method":"two_stage_ht_then_conditional_ft_with_team_transition_history",
 "train_last_date":str(train_last),
 "test_dates":[str(sorted(set(row_dates[te]))[0]),str(sorted(set(row_dates[te]))[-1])],
 "train_rows":int(tr.sum()),"test_rows":int(te.sum()),
 "feature_count":int(X.shape[1]),
 "train_distribution":dict(Counter(ytr)),
 "test_distribution":dict(Counter(yte)),
 "models":results,
 "production_change":"none"
}
(ROOT/"HTFT_TWO_STAGE_METRICS.json").write_text(json.dumps(report,indent=2))
print("FINAL",json.dumps(report,indent=2))
