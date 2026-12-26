import csv, json, math
from collections import defaultdict
from datetime import date
from pathlib import Path
import numpy as np
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from api import predict as runtime_predict
DATA = ROOT / "htft_top5_leagues_dataset_CLEAN_5994.csv"
MODEL = ROOT / "W8_MAIN_5994.json"
META = ROOT / "metadata_5994.json"
OUT = ROOT / "ELO_1X2_METRICS.json"
LEAGUES = ["france1", "germany1", "italy1", "premier", "spain1"]
RESULTS = ["1", "X", "2"]
K = 20.0  # Standard Elo update factor for this benchmark
HOME_ADV = 60.0
ELO_SCALE = 400.0
DRAW_RATE = 0.25

def softmax(xs):
    m = max(xs)
    ex = [math.exp(x-m) for x in xs]
    z = sum(ex)
    return [x/z for x in ex]

def catboost_predict(model, row, classes):
    raw = [0.0] * len(classes)
    for tree in model["oblivious_trees"]:
        leaf = 0
        for depth, split in enumerate(tree["splits"]):
            if row[split["float_feature_index"]] > split["border"]:
                leaf |= 1 << depth
        offset = leaf * len(classes)
        for j in range(len(classes)):
            raw[j] += tree["leaf_values"][offset+j]
    scale, bias = model.get("scale_and_bias", [1.0, [0.0]*len(classes)])
    return softmax([raw[i]*scale+bias[i] for i in range(len(classes))])

def result(a,b):
    return "1" if a>b else ("2" if a<b else "X")

def metric(y, probs):
    eps=1e-15
    pred=[RESULTS[max(range(3), key=lambda j:p[j])] for p in probs]
    acc=sum(a==b for a,b in zip(y,pred))/len(y)
    ll=-sum(math.log(max(eps,p[RESULTS.index(a)])) for a,p in zip(y,probs))/len(y)
    brier=sum(sum((p[j]-(1.0 if RESULTS[j]==a else 0.0))**2 for j in range(3)) for a,p in zip(y,probs))/len(y)
    f1=[]
    for label in RESULTS:
        tp=sum(a==label and b==label for a,b in zip(y,pred))
        fp=sum(a!=label and b==label for a,b in zip(y,pred))
        fn=sum(a==label and b!=label for a,b in zip(y,pred))
        precision=tp/(tp+fp) if tp+fp else 0.0
        recall=tp/(tp+fn) if tp+fn else 0.0
        f1.append(2*precision*recall/(precision+recall) if precision+recall else 0.0)
    return {"accuracy":acc,"macro_f1":sum(f1)/len(f1),"log_loss":ll,"brier":brier,
            "predicted_distribution":{c:pred.count(c) for c in RESULTS},
            "actual_distribution":{c:y.count(c) for c in RESULTS}}

with DATA.open(encoding="utf-8-sig", newline="") as f:
    rows=list(csv.DictReader(f))
rows.sort(key=lambda r:(r["match_date"],r.get("time","")))
meta=json.loads(META.read_text(encoding="utf-8"))
features=meta["feature_columns"]
classes=meta["class_order"]
model=json.loads(MODEL.read_text(encoding="utf-8"))
model_features=[x["feature_id"] for x in model["features_info"]["float_features"]]
if features != model_features:
    raise ValueError("Metadata feature order does not match CatBoost model feature order")
if len(features) != 29:
    raise ValueError(f"Expected 29 W8 features, got {len(features)}")
cut=meta["test_first_date"][:10]

history=defaultdict(list)
ratings=defaultdict(lambda:1500.0)
w8_y=[]; w8_p=[]; elo_y=[]; elo_p=[]; blend_p=[]
test_dates=[]
test_feature_rows=[]
runtime_feature_max_abs_diff=0.0
for day in sorted({r["match_date"] for r in rows}):
    today=[r for r in rows if r["match_date"]==day]
    pending=[]
    for m in today:
        h=m["home_team"].strip(); a=m["away_team"].strip()
        try:
            fh=float(m["ft_home"]); fa=float(m["ft_away"])
            hh=float(m["ht_home"]); ha=float(m["ht_away"])
        except (ValueError,TypeError,KeyError):
            continue
        actual=result(fh,fa)
        H=history[h]; A=history[a]
        # Match the currently served api/predict.py pipeline exactly:
        # venue averages use the complete prior home/away venue history.
        hv=[x for x in H if x[5]=="H"]
        av=[x for x in A if x[5]=="A"]
        def avg(items, idx):
            return sum(x[idx] for x in items)/len(items) if items else 0.0
        vals=[
          avg(H[:5],0),avg(H[:5],1),avg(H[:20],0),avg(H[:20],1),
          avg(H[:5],2),avg(H[:5],3),avg(H[:20],2),avg(H[:20],3),
          avg(hv,0),avg(hv,1),avg(hv,2),avg(hv,3),
          avg(A[:5],0),avg(A[:5],1),avg(A[:20],0),avg(A[:20],1),
          avg(A[:5],2),avg(A[:5],3),avg(A[:20],2),avg(A[:20],3),
          avg(av,0),avg(av,1),avg(av,2),avg(av,3)]
        vals += [1.0 if m["league"]==lg else 0.0 for lg in LEAGUES]
        # Evaluate with the exact feature builder served by api/predict.py.
        runtime_features, _, _ = runtime_predict.build_features(m)
        runtime_vals = [float(runtime_features[name]) for name in features]
        runtime_feature_max_abs_diff = max(
            runtime_feature_max_abs_diff,
            max(abs(a-b) for a,b in zip(vals,runtime_vals))
        )
        vals = runtime_vals
        p_w8=catboost_predict(model,vals,classes)
        by_class={c:p_w8[i] for i,c in enumerate(classes)}
        p_w8=[by_class[c] for c in RESULTS]
        delta=ratings[h]-ratings[a]+HOME_ADV
        expected=1.0/(1.0+10.0**(-delta/ELO_SCALE))
        p_elo=[(1-DRAW_RATE)*expected,DRAW_RATE,(1-DRAW_RATE)*(1-expected)]
        if day>=cut:
            w8_y.append(actual); w8_p.append(p_w8)
            elo_y.append(actual); elo_p.append(p_elo)
            blend_p.append([0.8*p_w8[i]+0.2*p_elo[i] for i in range(3)])
            test_dates.append(day)
            test_feature_rows.append(vals)
        pending.append((h,a,fh,fa,hh,ha))
    # Update only after every fixture on this date has received its prediction.
    for h,a,fh,fa,hh,ha in pending:
        delta=ratings[h]-ratings[a]+HOME_ADV
        exp=1.0/(1.0+10.0**(-delta/ELO_SCALE))
        score=1.0 if fh>fa else (0.5 if fh==fa else 0.0)
        change=K*(score-exp)
        ratings[h]+=change
        ratings[a]-=change
        history[h].insert(0,(fh,fa,hh,ha,day,"H"))
        history[a].insert(0,(fa,fh,ha,hh,day,"A"))

# Cross-check the hand-read JSON tree inference against CatBoost's native
# binary model on the exact same chronological feature rows.
native_model=CatBoostClassifier()
native_model.load_model(str(MODEL), format="json")
native_raw=native_model.predict_proba(np.asarray(test_feature_rows,dtype=float))
native_classes=[str(c) for c in native_model.classes_]
native_probs=[]
for row in native_raw:
    lookup={c:float(row[i]) for i,c in enumerate(native_classes)}
    native_probs.append([lookup[c] for c in RESULTS])
native_max_abs_diff=max(abs(native_probs[i][j]-w8_p[i][j])
                        for i in range(len(w8_p)) for j in range(3))
native_metric=metric(w8_y,native_probs)

# The uploaded metadata also records post-hoc class weights. Audit this
# historical evaluation convention separately; do not apply it to runtime.
class_weights=meta.get("weights",{}).get("W8",{})
weighted_probs=[]
for row in native_probs:
    adjusted=[row[i]*float(class_weights.get(label,1.0))
              for i,label in enumerate(RESULTS)]
    total=sum(adjusted)
    weighted_probs.append([v/total for v in adjusted] if total else row)
metadata_weighted_metric=metric(w8_y,weighted_probs)

blend_sweep={}
for weight in (0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40):
    probs=[[ (1-weight)*base[i]+weight*elo[i] for i in range(3)]
           for base,elo in zip(w8_p,elo_p)]
    blend_sweep[f"elo_weight_{weight:.2f}"]=metric(w8_y,probs)

metrics={
 "test_first_date":cut,"test_last_date":max(test_dates),"test_rows":len(w8_y),
 "elo_parameters":{"initial_rating":1500,"k_factor":K,"home_advantage":HOME_ADV,
                   "elo_scale":ELO_SCALE,"draw_probability":DRAW_RATE},
 "w8_baseline":metric(w8_y,w8_p),
 "elo_only":metric(elo_y,elo_p),
 "fixed_80_20_w8_elo_blend":metric(w8_y,blend_p),
 "blend_weight_sweep":blend_sweep,
 "feature_parity_checks":{"feature_count":len(features),"metadata_matches_model_order":features==model_features,
                          "runtime_api_feature_builder_max_abs_difference":runtime_feature_max_abs_diff,
                          "json_vs_native_catboost_max_probability_difference":native_max_abs_diff,
                          "native_catboost_metrics":native_metric,
                          "metadata_class_weights":class_weights,
                          "metadata_weighted_metrics":metadata_weighted_metric,
                          "venue_window":"all prior home/away venue matches, matching api/predict.py",
                          "class_weights_applied_at_inference":False,
                          "runtime_metadata_weights_used":False,
                          "metadata_weighted_variant_is_audit_only":True},
 "note":"Strict chronological ratings; all fixtures on a date are predicted before any same-day result updates. W8 probabilities are used directly: CatBoost class weights are already part of training and are not multiplied again at inference. Elo/blend are experimental and not activated."
}
OUT.write_text(json.dumps(metrics,indent=2),encoding="utf-8")
print(json.dumps(metrics,indent=2))
