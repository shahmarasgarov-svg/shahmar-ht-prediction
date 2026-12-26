import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "htft_top5_leagues_dataset_CLEAN_5994.csv"
OUT = ROOT / "HTFT_MODEL.json"
METRICS = ROOT / "HTFT_METRICS.json"
LEAGUES = ["france1", "germany1", "italy1", "premier", "spain1"]
CLASSES = ["1/1","1/X","1/2","X/1","X/X","X/2","2/1","2/X","2/2"]
FEATURES = [
"home_last5_gf","home_last5_ga","home_last20_gf","home_last20_ga",
"home_last5_ht_gf","home_last5_ht_ga","home_last20_ht_gf","home_last20_ht_ga",
"home_venue_gf","home_venue_ga","home_venue_ht_gf","home_venue_ht_ga",
"away_last5_gf","away_last5_ga","away_last20_gf","away_last20_ga",
"away_last5_ht_gf","away_last5_ht_ga","away_last20_ht_gf","away_last20_ht_ga",
"away_venue_gf","away_venue_ga","away_venue_ht_gf","away_venue_ht_ga",
"league_france1","league_germany1","league_italy1","league_premier","league_spain1"]

def mean(items, idx):
    return float(np.mean([x[idx] for x in items])) if items else 0.0

with DATA.open(encoding="utf-8-sig", newline="") as f:
    matches = list(csv.DictReader(f))
matches.sort(key=lambda x: (x["match_date"], x.get("time","")))
hist = defaultdict(list)
X, y, dates = [], [], []
from itertools import groupby
# Features for every fixture on a date use only matches from earlier dates.
for day, day_iter in groupby(matches, key=lambda x: x["match_date"]):
    pending = []
    for m in list(day_iter):
        d, h, a = m["match_date"], m["home_team"].strip(), m["away_team"].strip()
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
        X.append(row); y.append(label); dates.append(d)
        pending.append((h,a,fh,fa,hh,ha,d))
    for h,a,fh,fa,hh,ha,d in pending:
        hist[h].append((fh,fa,hh,ha,d,"H"))
        hist[a].append((fa,fh,ha,hh,d,"A"))

X = np.asarray(X, dtype=float)
y = np.asarray(y)
cut = int(len(y) * 0.80)
Xtr, Xte, ytr, yte = X[:cut], X[cut:], y[:cut], y[cut:]
model = RandomForestClassifier(
    n_estimators=350, max_depth=8, min_samples_leaf=12,
    max_features=0.85, class_weight="balanced_subsample",
    random_state=42, n_jobs=-1
)
model.fit(Xtr, ytr)
proba = model.predict_proba(Xte)
pred = model.classes_[np.argmax(proba, axis=1)]
metrics = {
 "rows": int(len(y)), "train_rows": int(len(ytr)), "test_rows": int(len(yte)),
 "train_last_date": dates[cut-1], "test_first_date": dates[cut],
 "test_last_date": dates[-1], "accuracy": float(accuracy_score(yte,pred)),
 "macro_f1": float(f1_score(yte,pred,labels=CLASSES,average="macro",zero_division=0)),
 "log_loss": float(log_loss(yte,proba,labels=list(model.classes_))),
 "class_distribution": {c:int(np.sum(y==c)) for c in CLASSES},
 "test_class_distribution": {c:int(np.sum(yte==c)) for c in CLASSES},
 "confusion_matrix_labels": list(model.classes_),
 "confusion_matrix": confusion_matrix(yte,pred,labels=list(model.classes_)).tolist()
}
trees = []
for est in model.estimators_:
    t = est.tree_
    values = []
    for v in t.value[:,0,:]:
        total = float(np.sum(v))
        values.append([float(q/total) if total else 0.0 for q in v])
    trees.append({
      "feature": t.feature.tolist(), "threshold": t.threshold.tolist(),
      "left": t.children_left.tolist(), "right": t.children_right.tolist(),
      "values": values
    })
artifact = {"version":"HTFT_RF_1","features":FEATURES,"classes":list(model.classes_),
            "trees":trees,"metrics":metrics}
OUT.write_text(json.dumps(artifact,separators=(",",":")),encoding="utf-8")
METRICS.write_text(json.dumps(metrics,indent=2),encoding="utf-8")
print(json.dumps(metrics,indent=2))
