# Independent chronological holdout; model choice uses validation AP only.
import sys, json, math
from pathlib import Path
from collections import Counter, defaultdict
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
train_end = dates[int(len(dates) * 0.70) - 1]
valid_end = dates[int(len(dates) * 0.80) - 1]

def team_profile(items):
    # newest-first tuples (HT result, FT result)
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
    # Recent reversal rates and directional transitions.
    for scope in (items[:10], items[:30], items):
        n = len(scope)
        for target in TARGETS:
            out.append((sum(1 for pair in scope if f"{pair[0]}/{pair[1]}" == target) + 1.0) / (n + 3.0))
    return out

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
    # No result from this date is visible to another fixture on the same date.
    for h, a, ht, ft in pending:
        hist[h].insert(0, (ht, ft))
        hist[a].insert(0, ({"1":"2","2":"1","X":"X"}[ht], {"1":"2","2":"1","X":"X"}[ft]))

X = np.asarray(X, dtype=float)
labels = np.asarray(labels)
row_dates = np.asarray(row_dates)
train_mask = row_dates <= train_end
valid_mask = (row_dates > train_end) & (row_dates <= valid_end)
test_mask = row_dates > valid_end
if min(train_mask.sum(), valid_mask.sum(), test_mask.sum()) == 0:
    raise RuntimeError("Empty chronological train/validation/test split.")
Xtr, Xv, Xte = X[train_mask], X[valid_mask], X[test_mask]

def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-8, 1-1e-8)
    order = np.argsort(-p)
    n = len(y)
    result = {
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
    return result

report = {
    "method": "separate_binary_reversal_specialists",
    "train_last_date": str(train_end),
    "validation_dates": [str(min(row_dates[valid_mask])), str(max(row_dates[valid_mask]))],
    "test_dates": [str(min(row_dates[test_mask])), str(max(row_dates[test_mask]))],
    "rows": {"train": int(train_mask.sum()), "validation": int(valid_mask.sum()), "test": int(test_mask.sum())},
    "feature_count": int(X.shape[1]),
    "targets": {}
}
for target in TARGETS:
    yall = (labels == target).astype(int)
    yt, yv, yte = yall[train_mask], yall[valid_mask], yall[test_mask]
    positives = int(yt.sum())
    if positives < 20 or yv.sum() < 5 or yte.sum() < 5:
        report["targets"][target] = {"error": "Insufficient positive samples in one chronological split.", "train": positives, "validation": int(yv.sum()), "test": int(yte.sum())}
        continue
    neg = len(yt) - positives
    ratio = max(1.0, neg / positives)
    candidates = {}
    models = {
        "catboost_plain": CatBoostClassifier(
            iterations=600, depth=4, learning_rate=0.025,
            loss_function="Logloss", l2_leaf_reg=8.0,
            random_seed=221, verbose=False, allow_writing_files=False,
            thread_count=-1
        ),
        "catboost_balanced": CatBoostClassifier(
            iterations=600, depth=4, learning_rate=0.025,
            loss_function="Logloss", l2_leaf_reg=8.0,
            class_weights=[1.0, math.sqrt(ratio)],
            random_seed=222, verbose=False, allow_writing_files=False,
            thread_count=-1
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=600, max_depth=9, min_samples_leaf=8,
            max_features=0.8, class_weight="balanced_subsample",
            random_state=223, n_jobs=-1
        ),
        "hist_gradient": HistGradientBoostingClassifier(
            max_iter=260, learning_rate=0.025, max_leaf_nodes=9,
            min_samples_leaf=18, l2_regularization=5.0, random_state=224
        )
    }
    for name, model in models.items():
        if name == "hist_gradient":
            weights = np.where(yt == 1, math.sqrt(ratio), 1.0)
            model.fit(Xtr, yt, sample_weight=weights)
        else:
            model.fit(Xtr, yt)
        pv = model.predict_proba(Xv)[:, 1]
        pte = model.predict_proba(Xte)[:, 1]
        candidates[name] = {
            "validation": metrics(yv, pv),
            "test": metrics(yte, pte)
        }
    selected = max(candidates, key=lambda name: candidates[name]["validation"]["average_precision"])
    report["targets"][target] = {
        "selected_by_validation_ap": selected,
        "train_positive": positives,
        "validation": candidates[selected]["validation"],
        "untouched_test": candidates[selected]["test"],
        "all_candidates": candidates
    }
    print("SPECIALIST", target, json.dumps(report["targets"][target], ensure_ascii=False))
(ROOT / "HTFT_REVERSAL_SPECIALISTS_METRICS.json").write_text(json.dumps(report, indent=2))
print("FINAL_SPECIALISTS", json.dumps(report, indent=2))
