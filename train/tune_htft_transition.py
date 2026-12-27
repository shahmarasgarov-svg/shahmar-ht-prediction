import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score, log_loss,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.predict import build_features, load_matches, validate_features
from sklearn.ensemble import RandomForestClassifier
from api.htft_model import COMBOS, predict_htft

RESULTS = ("1", "X", "2")
LABELS = sorted(COMBOS)


def score(truth, matrix):
    pred = np.asarray([COMBOS[i] for i in matrix.argmax(axis=1)])
    reversal_true = np.isin(truth, ("1/2", "2/1"))
    reversal_prob = matrix[:, COMBOS.index("1/2")] + matrix[:, COMBOS.index("2/1")]
    reversal_pred = np.isin(pred, ("1/2", "2/1"))
    return {
        "rows": int(len(truth)),
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(f1_score(truth, pred, labels=list(COMBOS), average="macro", zero_division=0)),
        "log_loss": float(log_loss(truth, matrix[:, [COMBOS.index(c) for c in LABELS]], labels=LABELS)),
        "predicted_distribution": dict(Counter(pred)),
        "reversal": {
            "actual": int(reversal_true.sum()),
            "predicted": int(reversal_pred.sum()),
            "precision": float((reversal_true & reversal_pred).sum() / max(1, reversal_pred.sum())),
            "recall": float((reversal_true & reversal_pred).sum() / max(1, reversal_true.sum())),
            "auc": float(roc_auc_score(reversal_true, reversal_prob)),
            "average_precision": float(average_precision_score(reversal_true, reversal_prob)),
            "mean_probability": float(reversal_prob.mean()),
        },
    }


def get_ft_probabilities(rows, cutoff, all_matches):
    # Strict walk-forward: fit the 1X2 model only on results available by cutoff.
    result_map = {"H": "1", "D": "X", "A": "2", "1": "1", "X": "X", "2": "2"}
    training = [
        item for item in all_matches
        if item.get("match_date", "") <= cutoff and item.get("result") in result_map
    ]
    if not training:
        raise RuntimeError(f"No 1X2 training rows available before {cutoff}.")
    def feature_row(item):
        features, _, _ = build_features({
            "league": item["league"], "home_team": item["home_team"],
            "away_team": item["away_team"], "match_date": item["match_date"],
        })
        return validate_features({"features": features})
    x_train = np.asarray([feature_row(item) for item in training], dtype=float)
    y_train = np.asarray([result_map[item["result"]] for item in training])
    model = RandomForestClassifier(
        n_estimators=500, max_depth=10, min_samples_leaf=10,
        max_features=0.8, class_weight=None, random_state=42, n_jobs=-1
    )
    model.fit(x_train, y_train)
    class_index = {label: index for index, label in enumerate(model.classes_)}
    output = []
    for item in rows:
        x = np.asarray(feature_row(item), dtype=float).reshape(1, -1)
        raw = model.predict_proba(x)[0]
        output.append({
            label: float(raw[class_index[label]]) if label in class_index else 0.0
            for label in RESULTS
        })
    return output


def predict_matrix(rows, ft_probs, params):
    matrix = np.zeros((len(rows), len(COMBOS)), dtype=float)
    for i, (row, ft) in enumerate(zip(rows, ft_probs)):
        result = predict_htft(
            row["home_team"], row["away_team"], row["match_date"], ft,
            history_limit=params["history_limit"],
            venue_limit=params["venue_limit"],
            smoothing=params["smoothing"],
            decay=params["decay"],
            all_weight=params["all_weight"],
            global_weight=params["global_weight"],
        )
        matrix[i] = [result["probabilities"][combo] for combo in COMBOS]
    return matrix


matches = sorted(load_matches(), key=lambda row: (row.get("match_date", ""), row.get("time", "")))
matches = [row for row in matches if row.get("htft_actual") in COMBOS]
dates = sorted({row["match_date"] for row in matches})
train_cut = max(1, min(len(dates) - 1, int(len(dates) * 0.80)))
validation_cut = max(1, min(train_cut - 1, int(len(dates) * 0.68)))
train_last = dates[train_cut - 1]
validation_last = dates[validation_cut - 1]

validation_rows = [row for row in matches if validation_last < row["match_date"] <= train_last]
test_rows = [row for row in matches if row["match_date"] > train_last]
validation_y = np.asarray([row["htft_actual"] for row in validation_rows])
test_y = np.asarray([row["htft_actual"] for row in test_rows])

# The W8 full-time marginals are calculated once; all parameter comparisons
# use identical, strictly pre-match inputs.
validation_ft = get_ft_probabilities(validation_rows, validation_last, matches)
test_ft = get_ft_probabilities(test_rows, train_last, matches)

grid = [
    {
        "history_limit": history_limit,
        "venue_limit": venue_limit,
        "smoothing": smoothing,
        "decay": 12.0,
        "all_weight": all_weight,
        "global_weight": global_weight,
    }
    for history_limit, venue_limit, smoothing, all_weight, global_weight in product(
        (10, 30), (8, 16), (0.8, 2.0), (0.25, 0.65), (0.0, 0.08)
    )
]

baseline_params = {
    "history_limit": 20, "venue_limit": 20, "smoothing": 1.2,
    "decay": 12.0, "all_weight": 0.4, "global_weight": 0.0,
}
baseline_validation = score(
    validation_y, predict_matrix(validation_rows, validation_ft, baseline_params)
)

tuning = []
for params in grid:
    probabilities = predict_matrix(validation_rows, validation_ft, params)
    metrics = score(validation_y, probabilities)
    tuning.append({"params": params, "metrics": metrics})
    print("TUNE", json.dumps({"params": params, "log_loss": metrics["log_loss"], "reversal_ap": metrics["reversal"]["average_precision"]}))

tuning.sort(key=lambda item: (item["metrics"]["log_loss"], -item["metrics"]["reversal"]["average_precision"]))
best = tuning[0]["params"]
baseline_test = score(test_y, predict_matrix(test_rows, test_ft, baseline_params))
best_test = score(test_y, predict_matrix(test_rows, test_ft, best))

report = {
    "method": "nested_chronological_htft_transition_parameter_tuning",
    "validation_dates": [validation_rows[0]["match_date"], validation_rows[-1]["match_date"]],
    "test_dates": [test_rows[0]["match_date"], test_rows[-1]["match_date"]],
    "validation_rows": len(validation_rows),
    "test_rows": len(test_rows),
    "grid_size": len(grid),
    "selection_metric": "validation_log_loss_then_reversal_average_precision",
    "baseline_params": baseline_params,
    "baseline_validation": baseline_validation,
    "best_validation": tuning[0]["metrics"],
    "best_params": best,
    "top_5_validation": tuning[:5],
    "untouched_test_baseline": baseline_test,
    "untouched_test_tuned": best_test,
    "test_log_loss_delta": best_test["log_loss"] - baseline_test["log_loss"],
    "test_accuracy_delta": best_test["accuracy"] - baseline_test["accuracy"],
    "test_reversal_ap_delta": best_test["reversal"]["average_precision"] - baseline_test["reversal"]["average_precision"],
}
(ROOT / "HTFT_TRANSITION_TUNING_METRICS.json").write_text(json.dumps(report, indent=2))
print("FINAL", json.dumps(report, indent=2))
