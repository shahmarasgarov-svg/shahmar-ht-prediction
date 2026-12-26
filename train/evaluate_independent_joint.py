import csv, json
from collections import defaultdict
from pathlib import Path
from itertools import groupby
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "htft_top5_leagues_dataset_CLEAN_5994.csv"
OUT = ROOT / "HTFT_MODEL.json"
METRICS = ROOT / "HTFT_METRICS.json"
LEAGUES = ["france1", "germany1", "italy1", "premier", "spain1"]
RESULTS = ["1", "X", "2"]
CLASSES = [f"{h}/{f}" for h in RESULTS for f in RESULTS]
FEATURES = [
"home_last5_gf","home_last5_ga","home_last20_gf","home_last20_ga",
"home_last5_ht_gf","home_last5_ht_ga","home_last20_ht_gf","home_last20_ht_ga",
"home_venue_gf","home_venue_ga","home_venue_ht_gf","home_venue_ht_ga",
"away_last5_gf","away_last5_ga","away_last20_gf","away_last20_ga",
"away_last5_ht_gf","away_last5_ht_ga","away_last20_ht_gf","away_last20_ht_ga",
"away_venue_gf","away_venue_ga","away_venue_ht_gf","away_venue_ht_ga",
"league_france1","league_germany1","league_italy1","league_premier","league_spain1"
]
HISTORY_SCOPES = ("last10", "last50", "all", "venue30")
PROFILE_NAMES = (
    "ht_win_rate", "ht_draw_rate", "ht_loss_rate",
    "lead_hold_rate", "lead_draw_rate", "lead_lost_rate",
    "trail_comeback_rate", "trail_draw_rate", "trail_stay_loss_rate",
    "history_count"
)
FEATURES += [
    f"{side}_{scope}_history_{combo.replace('/', '_')}"
    for side in ("home", "away")
    for scope in HISTORY_SCOPES
    for combo in CLASSES
]
FEATURES += [
    f"{side}_{scope}_{name}"
    for side in ("home", "away")
    for scope in HISTORY_SCOPES
    for name in PROFILE_NAMES
]

def mean(items, idx):
    return float(np.mean([x[idx] for x in items])) if items else 0.0

def result_for(a, b):
    return "1" if a > b else ("2" if a < b else "X")

def combo_rates(items):
    counts = {c: 1.0 for c in CLASSES}
    for gf, ga, hgf, hga, *_ in items:
        counts[result_for(hgf, hga) + "/" + result_for(gf, ga)] += 1.0
    total = sum(counts.values())
    return [counts[c] / total for c in CLASSES]

def transition_profile(items):
    # Team-centric historical HT -> FT behaviour, with Laplace smoothing.
    counts = {c: 1.0 for c in CLASSES}
    for gf, ga, hgf, hga, *_ in items:
        counts[result_for(hgf, hga) + "/" + result_for(gf, ga)] += 1.0
    total = sum(counts.values())
    ht_win = counts["1/1"] + counts["1/X"] + counts["1/2"]
    ht_draw = counts["X/1"] + counts["X/X"] + counts["X/2"]
    ht_loss = counts["2/1"] + counts["2/X"] + counts["2/2"]
    return [
        ht_win / total, ht_draw / total, ht_loss / total,
        counts["1/1"] / ht_win, counts["1/X"] / ht_win, counts["1/2"] / ht_win,
        counts["2/1"] / ht_loss, counts["2/X"] / ht_loss, counts["2/2"] / ht_loss,
        float(np.log1p(len(items)))
    ]

def serialize_model(model):
    trees = []
    for est in model.estimators_:
        t = est.tree_
        values = []
        for v in t.value[:, 0, :]:
            total = float(np.sum(v))
            values.append([float(q / total) if total else 0.0 for q in v])
        trees.append({"feature": t.feature.tolist(), "threshold": t.threshold.tolist(),
                      "left": t.children_left.tolist(), "right": t.children_right.tolist(),
                      "values": values})
    return {"classes": list(model.classes_), "trees": trees}

with DATA.open(encoding="utf-8-sig", newline="") as f:
    matches = list(csv.DictReader(f))
matches.sort(key=lambda x: (x["match_date"], x.get("time", "")))

hist = defaultdict(list)
X, y_ht, y_ft, dates = [], [], [], []
# Every fixture on a date sees only results from strictly earlier dates.
for day, day_iter in groupby(matches, key=lambda x: x["match_date"]):
    pending = []
    for m in list(day_iter):
        h, a = m["home_team"].strip(), m["away_team"].strip()
        try:
            hh, ha = float(m["ht_home"]), float(m["ht_away"])
            fh, fa = float(m["ft_home"]), float(m["ft_away"])
            label = m.get("htft_actual") or ""
        except (ValueError, TypeError, KeyError):
            continue
        if label not in CLASSES:
            continue
        H, A = hist[h], hist[a]
        h5, h20, hv = H[-5:], H[-20:], [z for z in H if z[5] == "H"][-20:]
        a5, a20, av = A[-5:], A[-20:], [z for z in A if z[5] == "A"][-20:]
        row = [
          mean(h5,0),mean(h5,1),mean(h20,0),mean(h20,1),
          mean(h5,2),mean(h5,3),mean(h20,2),mean(h20,3),
          mean(hv,0),mean(hv,1),mean(hv,2),mean(hv,3),
          mean(a5,0),mean(a5,1),mean(a20,0),mean(a20,1),
          mean(a5,2),mean(a5,3),mean(a20,2),mean(a20,3),
          mean(av,0),mean(av,1),mean(av,2),mean(av,3)]
        row += [1.0 if m["league"] == lg else 0.0 for lg in LEAGUES]
        h_scopes = (H[-10:], H[-50:], H, [z for z in H if z[5] == "H"][-30:])
        a_scopes = (A[-10:], A[-50:], A, [z for z in A if z[5] == "A"][-30:])
        for items in h_scopes + a_scopes:
            row += combo_rates(items) + transition_profile(items)
        X.append(row)
        y_ht.append(label.split("/")[0])
        y_ft.append(label.split("/")[1])
        dates.append(day)
        pending.append((h, a, fh, fa, hh, ha, day))
    for h, a, fh, fa, hh, ha, day in pending:
        hist[h].append((fh, fa, hh, ha, day, "H"))
        hist[a].append((fa, fh, ha, hh, day, "A"))

X = np.asarray(X, dtype=float)
y_ht, y_ft = np.asarray(y_ht), np.asarray(y_ft)
dates = np.asarray(dates)

# Split on a date boundary, never between fixtures played on the same date.
unique_dates = np.asarray(sorted(set(dates)))
date_cut = max(1, min(len(unique_dates)-1, int(len(unique_dates) * 0.80)))
train_end_date = unique_dates[date_cut - 1]
train_mask = dates <= train_end_date
test_mask = dates > train_end_date
Xtr, Xte = X[train_mask], X[test_mask]
htr, hte = y_ht[train_mask], y_ht[test_mask]
ftr, fte = y_ft[train_mask], y_ft[test_mask]
yte = np.asarray([f"{h}/{f}" for h, f in zip(hte, fte)])



from sklearn.metrics import roc_auc_score, average_precision_score
params=dict(n_estimators=350,max_depth=9,min_samples_leaf=10,max_features=0.9,class_weight="balanced_subsample",random_state=42,n_jobs=-1)
hm=RandomForestClassifier(**params).fit(Xtr,htr)
fm=RandomForestClassifier(**params).fit(Xtr,ftr)
def aligned(model,features):
 raw=model.predict_proba(features); out=np.zeros((len(features),3))
 for j,c in enumerate(model.classes_): out[:,RESULTS.index(c)]=raw[:,j]
 return out
ph=aligned(hm,Xte); pf=aligned(fm,Xte)
joint=np.zeros((len(Xte),9))
for hi,h in enumerate(RESULTS):
 for fi,f in enumerate(RESULTS): joint[:,CLASSES.index(f"{h}/{f}")]=ph[:,hi]*pf[:,fi]
pred=np.asarray(CLASSES)[joint.argmax(axis=1)]
rev_test=np.isin(yte,["1/2","2/1"])
rev_prob=joint[:,CLASSES.index("1/2")]+joint[:,CLASSES.index("2/1")]
rev_pred=np.isin(pred,["1/2","2/1"])
rep=classification_report(yte,pred,labels=CLASSES,output_dict=True,zero_division=0)
metrics={"method":"independent_ht_ft_random_forest","train_last_date":str(train_end_date),"test_rows":int(len(yte)),
 "accuracy":float(accuracy_score(yte,pred)),"macro_f1":float(f1_score(yte,pred,labels=CLASSES,average="macro",zero_division=0)),
 "log_loss":float(log_loss(yte,joint[:,[CLASSES.index(c) for c in sorted(CLASSES)]],labels=sorted(CLASSES))),
 "predicted_distribution":{c:int(np.sum(pred==c)) for c in CLASSES},
 "per_class":{c:{k:float(v) for k,v in rep[c].items()} for c in CLASSES},
 "reversal_support":int(rev_test.sum()),"reversal_predicted":int(rev_pred.sum()),
 "reversal_precision":float(np.sum(rev_test&rev_pred)/max(1,rev_pred.sum())),
 "reversal_recall":float(np.sum(rev_test&rev_pred)/max(1,rev_test.sum())),
 "reversal_auc":float(roc_auc_score(rev_test,rev_prob)),
 "reversal_average_precision":float(average_precision_score(rev_test,rev_prob)),
 "mean_reversal_probability":float(rev_prob.mean()),
 "mean_reversal_probability_actual":float(rev_prob[rev_test].mean()),
 "mean_reversal_probability_other":float(rev_prob[~rev_test].mean())}

# Dedicated reversal detector: the target is rare, so evaluate ranking and
# threshold trade-offs separately from the 9-class argmax.
yrev_train = np.isin(
    np.asarray([f"{h}/{f}" for h, f in zip(htr, ftr)]), ["1/2", "2/1"]
)
detector = RandomForestClassifier(
    n_estimators=600, max_depth=7, min_samples_leaf=8,
    max_features=0.8, class_weight="balanced_subsample",
    random_state=73, n_jobs=-1
).fit(Xtr, yrev_train)
rev_score = detector.predict_proba(Xte)[:, list(detector.classes_).index(True)]
thresholds = {}
for threshold in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
    flagged = rev_score >= threshold
    tp = int(np.sum(flagged & rev_test))
    thresholds[str(threshold)] = {
        "flagged": int(flagged.sum()),
        "precision": float(tp / max(1, flagged.sum())),
        "recall": float(tp / max(1, rev_test.sum())),
        "f1": float(2 * tp / max(1, flagged.sum() + rev_test.sum()))
    }
direction_train_mask = yrev_train
direction_train = np.asarray([
    "1/2" if h == "1" else "2/1"
    for h, f in zip(htr[direction_train_mask], ftr[direction_train_mask])
])
direction_test_mask = rev_test
direction_test = np.asarray([
    "1/2" if h == "1" else "2/1"
    for h, f in zip(hte[direction_test_mask], fte[direction_test_mask])
])
direction_model = RandomForestClassifier(
    n_estimators=400, max_depth=5, min_samples_leaf=5,
    max_features=0.8, class_weight="balanced",
    random_state=91, n_jobs=-1
).fit(Xtr[direction_train_mask], direction_train)
direction_pred = direction_model.predict(Xte[direction_test_mask])
metrics["dedicated_reversal_detector"] = {
    "roc_auc": float(roc_auc_score(rev_test, rev_score)),
    "average_precision": float(average_precision_score(rev_test, rev_score)),
    "actual_prevalence": float(rev_test.mean()),
    "mean_score": float(rev_score.mean()),
    "thresholds": thresholds,
    "direction_accuracy_on_actual_reversals": float(accuracy_score(direction_test, direction_pred)),
    "direction_support": int(len(direction_test))
}

OUT=ROOT/"HTFT_INDEPENDENT_METRICS.json"; OUT.write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2))

# Run this chronological HT/FT and reversal-focused evaluation in CI.
