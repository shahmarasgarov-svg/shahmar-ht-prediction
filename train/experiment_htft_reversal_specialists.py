import sys, json, math
from pathlib import Path
import numpy as np
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.predict import load_matches, build_features
from api.htft_model import COMBOS

TARGETS = ("1/2", "2/1")
rows = sorted(
    [r for r in load_matches() if r.get("htft_actual") in COMBOS],
    key=lambda r: (r.get("match_date", ""), r.get("time", ""))
)
dates = sorted({r["match_date"] for r in rows})
if len(dates) < 100:
    raise RuntimeError("Not enough chronological dates for specialist evaluation.")

def team_profile(items):
    out = []
    for scope in (items[:10], items[:30], items):
        counts = {c: 1.0 for c in COMBOS}
        for ht, ft in scope:
            counts[f"{ht}/{ft}"] += 1.0
        total = sum(counts.values())
        out.extend(counts[c] / total for c in COMBOS)
        for ht in ("1", "X", "2"):
            den = sum(counts[f"{ht}/{ft}"] for ft in ("1", "X", "2"))
            out.extend(counts[f"{ht}/{ft}"] / den for ft in ("1", "X", "2"))
        out.append(math.log1p(len(scope)))
    for scope in (items[:10], items[:30], items):
        n = len(scope)
        for target in TARGETS:
            out.append((sum(1 for pair in scope if f"{pair[0]}/{pair[1]}" == target) + 1.0) / (n + 3.0))
    return out

# Build strictly pre-match features. Same-date outcomes are applied only after
# every fixture for that date has been featurized.
hist = {}
from collections import defaultdict
hist = defaultdict(list)
X, labels, row_dates = [], [], []
for day in dates:
    day_rows = [r for r in rows if r["match_date"] == day]
    pending = []
    for r in day_rows:
        h, a = r["home_team"].strip(), r["away_team"].strip()
        base, _, _ = build_features({
            "league": r["league"], "home_team": h,
            "away_team": a, "match_date": day
        })
        vals = [float(base[k]) for k in base]
        hp, ap = team_profile(hist[h]), team_profile(hist[a])
        vals += hp + ap
        vals += [hp[i] - ap[i] for i in range(len(hp))]
        X.append(vals)
        labels.append(r["htft_actual"])
        row_dates.append(day)
        ht = "1" if float(r["ht_home"]) > float(r["ht_away"]) else ("2" if float(r["ht_home"]) < float(r["ht_away"]) else "X")
        ft = "1" if float(r["ft_home"]) > float(r["ft_away"]) else ("2" if float(r["ft_home"]) < float(r["ft_away"]) else "X")
        pending.append((h, a, ht, ft))
    for h, a, ht, ft in pending:
        hist[h].insert(0, (ht, ft))
        hist[a].insert(0, ({"1":"2","2":"1","X":"X"}[ht], {"1":"2","2":"1","X":"X"}[ft]))

X = np.asarray(X, dtype=float)
labels = np.asarray(labels)
row_dates = np.asarray(row_dates)
date_count = len(dates)
final_cut = max(1, min(date_count-2, int(date_count*0.80)))
final_train_end = dates[final_cut-1]
final_train = row_dates <= final_train_end
final_test = ~final_train
Xtr, Xte = X[final_train], X[final_test]

def metric_pack(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-8, 1-1e-8)
    order = np.argsort(-p)
    n = len(y)
    return {
        "support": int(y.sum()),
        "prevalence": float(y.mean()),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "mean_probability": float(p.mean()),
        "precision_top_5pct": float(y[order[:max(1, int(n*.05))]].mean()),
        "precision_top_10pct": float(y[order[:max(1, int(n*.10))]].mean()),
        "precision_at_actual_count": float(y[order[:max(1, int(y.sum()))]].mean()) if y.sum() else 0.0
    }

def new_model(name, ratio, seed):
    if name == "catboost_plain":
        return CatBoostClassifier(
            iterations=600, depth=4, learning_rate=0.025,
            loss_function="Logloss", l2_leaf_reg=8.0,
            random_seed=seed, verbose=False, allow_writing_files=False,
            thread_count=-1
        )
    if name == "catboost_balanced":
        return CatBoostClassifier(
            iterations=600, depth=4, learning_rate=0.025,
            loss_function="Logloss", l2_leaf_reg=8.0,
            class_weights=[1.0, math.sqrt(ratio)],
            random_seed=seed, verbose=False, allow_writing_files=False,
            thread_count=-1
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=600, max_depth=9, min_samples_leaf=8,
            max_features=0.8, class_weight="balanced_subsample",
            random_state=seed, n_jobs=-1
        )
    return HistGradientBoostingClassifier(
        max_iter=260, learning_rate=0.025, max_leaf_nodes=9,
        min_samples_leaf=18, l2_regularization=5.0, random_state=seed
    )

def fit_predict(name, train_x, train_y, pred_x, seed):
    pos = int(train_y.sum())
    neg = len(train_y) - pos
    ratio = max(1.0, neg / max(1, pos))
    model = new_model(name, ratio, seed)
    if name == "hist_gradient":
        model.fit(train_x, train_y, sample_weight=np.where(train_y == 1, math.sqrt(ratio), 1.0))
    else:
        model.fit(train_x, train_y)
    return model.predict_proba(pred_x)[:, 1]

# Expanding-window validation: seven consecutive chronological blocks are
# pooled, giving a more stable model choice than one tiny 10% validation slice.
folds = []
for pct in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
    a = int(date_count * pct)
    b = min(date_count, int(date_count * (pct + 0.05)))
    if a <= 0 or b <= a or b > final_cut:
        continue
    folds.append((dates[a-1], dates[a], dates[b-1]))
if len(folds) < 4:
    raise RuntimeError("Insufficient expanding-window validation folds.")

candidate_names = ("catboost_plain", "catboost_balanced", "random_forest", "hist_gradient")
report = {
    "method": "expanding_window_binary_reversal_specialists",
    "validation_method": "7 expanding chronological folds pooled; model selected by pooled validation average precision",
    "final_train_last_date": str(final_train_end),
    "final_test_dates": [str(min(row_dates[final_test])), str(max(row_dates[final_test]))],
    "rows": {"train": int(final_train.sum()), "test": int(final_test.sum())},
    "feature_count": int(X.shape[1]),
    "validation_folds": [],
    "targets": {}
}
for train_end, val_start, val_end in folds:
    tm = row_dates <= train_end
    vm = (row_dates >= val_start) & (row_dates <= val_end)
    report["validation_folds"].append({
        "train_last": str(train_end), "validation_start": str(val_start),
        "validation_end": str(val_end), "train_rows": int(tm.sum()),
        "validation_rows": int(vm.sum())
    })

for target_index, target in enumerate(TARGETS):
    yall = (labels == target).astype(int)
    pooled = {name: [] for name in candidate_names}
    pooled_y = []
    fold_detail = []
    for fold_index, (train_end, val_start, val_end) in enumerate(folds):
        tm = row_dates <= train_end
        vm = (row_dates >= val_start) & (row_dates <= val_end)
        yt, yv = yall[tm], yall[vm]
        if yt.sum() < 20 or yv.sum() < 2:
            continue
        fold_detail.append({
            "train_last": str(train_end), "validation_start": str(val_start),
            "validation_end": str(val_end), "train_positive": int(yt.sum()),
            "validation_positive": int(yv.sum())
        })
        pooled_y.extend(yv.tolist())
        for model_index, name in enumerate(candidate_names):
            pred = fit_predict(name, X[tm], yt, X[vm], 300 + target_index*50 + fold_index*5 + model_index)
            pooled[name].extend(pred.tolist())
    if not pooled_y:
        report["targets"][target] = {"error": "No usable validation folds."}
        continue
    validation_metrics = {name: metric_pack(pooled_y, pooled[name]) for name in candidate_names}
    selected = max(candidate_names, key=lambda name: validation_metrics[name]["average_precision"])
    ytr = yall[final_train]
    yte = yall[final_test]
    if ytr.sum() < 20 or yte.sum() < 5:
        report["targets"][target] = {"error": "Insufficient final train/test positives."}
        continue
    final_probability = fit_predict(selected, Xtr, ytr, Xte, 900 + target_index)
    report["targets"][target] = {
        "selected_by_pooled_validation_ap": selected,
        "pooled_validation": metric_pack(pooled_y, pooled[selected]),
        "validation_candidates": validation_metrics,
        "validation_folds": fold_detail,
        "final_train_positive": int(ytr.sum()),
        "untouched_final_test": metric_pack(yte, final_probability)
    }
    print("SPECIALIST", target, json.dumps(report["targets"][target], ensure_ascii=False))
(ROOT / "HTFT_REVERSAL_SPECIALISTS_METRICS.json").write_text(json.dumps(report, indent=2))
print("FINAL_SPECIALISTS", json.dumps(report, indent=2))
