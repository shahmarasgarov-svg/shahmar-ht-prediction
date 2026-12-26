import sys, json
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score, average_precision_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.predict import load_matches, build_features
from api.htft_model import COMBOS

rows = sorted(load_matches(), key=lambda r: (r.get("match_date", ""), r.get("time", "")))
dates = sorted({r.get("match_date", "") for r in rows if r.get("match_date")})
cut = max(1, min(len(dates)-1, int(len(dates)*0.80)))
train_last = dates[cut-1]
valid = set(COMBOS)
train = [r for r in rows if r.get("match_date", "") <= train_last and r.get("htft_actual") in valid]
test = [r for r in rows if r.get("match_date", "") > train_last and r.get("htft_actual") in valid]

def make_row(r):
    f, _, _ = build_features({
        "league": r["league"], "home_team": r["home_team"],
        "away_team": r["away_team"], "match_date": r["match_date"]
    })
    # Add symmetric matchup signals to the original 29 features.
    extra = {}
    pairs = [
        ("last5_gf", "home_last5_gf", "away_last5_gf"),
        ("last5_ga", "home_last5_ga", "away_last5_ga"),
        ("last20_gf", "home_last20_gf", "away_last20_gf"),
        ("last20_ga", "home_last20_ga", "away_last20_ga"),
        ("last5_ht_gf", "home_last5_ht_gf", "away_last5_ht_gf"),
        ("last5_ht_ga", "home_last5_ht_ga", "away_last5_ht_ga"),
        ("last20_ht_gf", "home_last20_ht_gf", "away_last20_ht_gf"),
        ("last20_ht_ga", "home_last20_ht_ga", "away_last20_ht_ga"),
        ("venue_gf", "home_venue_gf", "away_venue_gf"),
        ("venue_ga", "home_venue_ga", "away_venue_ga"),
        ("venue_ht_gf", "home_venue_ht_gf", "away_venue_ht_gf"),
        ("venue_ht_ga", "home_venue_ht_ga", "away_venue_ht_ga")
    ]
    for name, h, a in pairs:
        hv, av = float(f[h]), float(f[a])
        extra["diff_" + name] = hv-av
        extra["sum_" + name] = hv+av
    return {**f, **extra}

X_train_rows = [make_row(r) for r in train]
X_test_rows = [make_row(r) for r in test]
feature_names = list(X_train_rows[0])
X_train = np.asarray([[r[k] for k in feature_names] for r in X_train_rows], dtype=float)
X_test = np.asarray([[r[k] for k in feature_names] for r in X_test_rows], dtype=float)
y_train = np.asarray([r["htft_actual"] for r in train])
y_test = np.asarray([r["htft_actual"] for r in test])
counts = Counter(y_train)
class_weights = {c: len(y_train)/(len(COMBOS)*counts[c]) for c in COMBOS}
sqrt_weights = {c: class_weights[c]**0.5 for c in COMBOS}
sample_balanced = np.asarray([class_weights[c] for c in y_train])
sample_sqrt = np.asarray([sqrt_weights[c] for c in y_train])

models = {
 "rf_balanced": (RandomForestClassifier(
    n_estimators=600, max_depth=12, min_samples_leaf=8,
    max_features=0.8, class_weight="balanced_subsample",
    random_state=42, n_jobs=-1
 ), None),
 "extra_trees_balanced": (ExtraTreesClassifier(
    n_estimators=600, max_depth=14, min_samples_leaf=8,
    max_features=0.8, class_weight="balanced",
    random_state=42, n_jobs=-1
 ), None),
 "hist_sqrt_weighted": (HistGradientBoostingClassifier(
    max_iter=220, learning_rate=0.045, max_leaf_nodes=15,
    min_samples_leaf=25, l2_regularization=3.0, random_state=42
 ), sample_sqrt),
 "hist_balanced_weighted": (HistGradientBoostingClassifier(
    max_iter=220, learning_rate=0.045, max_leaf_nodes=15,
    min_samples_leaf=25, l2_regularization=3.0, random_state=43
 ), sample_balanced)
}

def evaluate(name, model, fit_weights):
    if fit_weights is None:
        model.fit(X_train, y_train)
    else:
        model.fit(X_train, y_train, sample_weight=fit_weights)
    raw = model.predict_proba(X_test)
    probs = np.zeros((len(y_test), len(COMBOS)))
    for j, label in enumerate(model.classes_):
        probs[:, COMBOS.index(label)] = raw[:, j]
    # Avoid exact zeros for stable log loss.
    probs = np.clip(probs, 1e-9, None)
    probs /= probs.sum(axis=1, keepdims=True)
    pred = np.asarray([COMBOS[i] for i in probs.argmax(axis=1)])
    rev_true = np.isin(y_test, ["1/2", "2/1"])
    rev_prob = probs[:, COMBOS.index("1/2")] + probs[:, COMBOS.index("2/1")]
    rev_pred = np.isin(pred, ["1/2", "2/1"])
    top_k = int(rev_true.sum())
    order = np.argsort(-rev_prob)[:top_k]
    per_reversal = {}
    for combo in ("1/2", "2/1"):
        col = probs[:, COMBOS.index(combo)]
        per_reversal[combo] = {
          "precision": float(precision_score(y_test == combo, pred == combo, zero_division=0)),
          "recall": float(recall_score(y_test == combo, pred == combo, zero_division=0)),
          "auc": float(roc_auc_score(y_test == combo, col))
        }
    return {
      "accuracy": float(accuracy_score(y_test, pred)),
      "macro_f1": float(f1_score(y_test, pred, labels=list(COMBOS), average="macro", zero_division=0)),
      "log_loss": float(log_loss(y_test, probs, labels=list(COMBOS))),
      "predicted_distribution": dict(Counter(pred)),
      "reversal": {
        "support": int(rev_true.sum()), "predicted": int(rev_pred.sum()),
        "precision": float(precision_score(rev_true, rev_pred, zero_division=0)),
        "recall": float(recall_score(rev_true, rev_pred, zero_division=0)),
        "auc": float(roc_auc_score(rev_true, rev_prob)),
        "average_precision": float(average_precision_score(rev_true, rev_prob)),
        "precision_at_actual_count": float(rev_true[order].mean()) if top_k else 0.0
      },
      "per_reversal_class": per_reversal
    }

results = {}
for name, (model, weights) in models.items():
    results[name] = evaluate(name, model, weights)
    print(name, json.dumps(results[name], ensure_ascii=False))

output = {
 "train_last_date": train_last, "train_rows": len(train), "test_rows": len(test),
 "test_dates": [min(r["match_date"] for r in test), max(r["match_date"] for r in test)],
 "feature_count": len(feature_names), "class_distribution_train": dict(counts),
 "actual_distribution_test": dict(Counter(y_test)), "models": results
}
(ROOT/"HTFT_DIRECT_MODELS_METRICS.json").write_text(json.dumps(output, indent=2))
print(json.dumps(output, indent=2))

# Evaluated on a chronological holdout only; this experiment does not alter runtime predictions.
