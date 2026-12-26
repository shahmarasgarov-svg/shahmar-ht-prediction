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


# Evaluate the currently served weighted historical algorithm on the same
# strict chronological test split, so the UI baseline is measured fairly.
baseline_rows = []
baseline_hist = defaultdict(list)
for day, day_iter in groupby(matches, key=lambda x: x["match_date"]):
    pending_baseline = []
    for m in list(day_iter):
        h, a = m["home_team"].strip(), m["away_team"].strip()
        label = m.get("htft_actual") or ""
        if label not in CLASSES:
            continue
        def team_dist(team, venue_role):
            history = baseline_hist[team]
            def outcome(x, y):
                return "1" if x > y else ("2" if x < y else "X")
            def make_rows(items):
                return [(z[4], outcome(z[2], z[3]) + "/" + outcome(z[0], z[1])) for z in items]
            all_rows = list(reversed(make_rows(history[-20:])))
            venue_rows = list(reversed(make_rows([z for z in history if z[5] == venue_role][-20:])))
            weights = {c: 0.7 for c in CLASSES}
            for rows, factor in ((all_rows, 0.65), (venue_rows, 1.35)):
                for idx, (_, combo) in enumerate(rows):
                    weights[combo] += factor / (1.0 + idx / 12.0)
            total = sum(weights.values())
            return {c: weights[c] / total for c in CLASSES}
        hp = team_dist(h, "H")
        ap = team_dist(a, "A")
        probs = [0.5 * hp[c] + 0.5 * ap[c] for c in CLASSES]
        total = sum(probs)
        probs = [v / total for v in probs]
        baseline_rows.append((day, label, probs))
        try:
            hh, ha = float(m["ht_home"]), float(m["ht_away"])
            fh, fa = float(m["ft_home"]), float(m["ft_away"])
        except (ValueError, TypeError, KeyError):
            continue
        pending_baseline.append((h, a, fh, fa, hh, ha, day))
    for h, a, fh, fa, hh, ha, day in pending_baseline:
        baseline_hist[h].append((fh, fa, hh, ha, day, "H"))
        baseline_hist[a].append((fa, fh, ha, hh, day, "A"))

baseline_test = [(label, probs) for day, label, probs in baseline_rows if day > train_end_date]
baseline_y = np.asarray([x[0] for x in baseline_test])
baseline_p = np.asarray([x[1] for x in baseline_test], dtype=float)
baseline_pred = np.asarray(CLASSES)[np.argmax(baseline_p, axis=1)]
baseline_report = classification_report(baseline_y, baseline_pred, labels=CLASSES, output_dict=True, zero_division=0)
metrics_baseline = {
    "accuracy": float(accuracy_score(baseline_y, baseline_pred)),
    "macro_f1": float(f1_score(baseline_y, baseline_pred, labels=CLASSES, average="macro", zero_division=0)),
    "log_loss": float(log_loss(baseline_y, baseline_p, labels=CLASSES)),
    "predicted_distribution": {c: int(np.sum(baseline_pred == c)) for c in CLASSES},
    "per_class": {c: {k: float(v) for k, v in baseline_report[c].items()} for c in CLASSES}
}

params = dict(n_estimators=450, max_depth=9, min_samples_leaf=10,
              max_features=0.9, class_weight="balanced_subsample",
              random_state=42, n_jobs=-1)
ht_model = RandomForestClassifier(**params)
ht_model.fit(Xtr, htr)

# Conditional second stage: estimate FT result given each possible HT outcome.
def add_ht_onehot(features, ht_values):
    onehot = np.column_stack([(ht_values == r).astype(float) for r in RESULTS])
    return np.column_stack([features, onehot])

ft_model = RandomForestClassifier(**params)
ft_model.fit(add_ht_onehot(Xtr, htr), ftr)

def aligned_proba(model, features, classes):
    raw = model.predict_proba(features)
    out = np.zeros((len(features), len(classes)), dtype=float)
    for j, c in enumerate(model.classes_):
        out[:, classes.index(c)] = raw[:, j]
    return out

p_ht = aligned_proba(ht_model, Xte, RESULTS)
joint = np.zeros((len(Xte), len(CLASSES)), dtype=float)
for hi, h in enumerate(RESULTS):
    conditional = aligned_proba(ft_model, add_ht_onehot(Xte, np.full(len(Xte), h)), RESULTS)
    for fi, f in enumerate(RESULTS):
        joint[:, CLASSES.index(f"{h}/{f}")] = p_ht[:, hi] * conditional[:, fi]

pred = np.asarray(CLASSES)[np.argmax(joint, axis=1)]
cm = confusion_matrix(yte, pred, labels=CLASSES)
report = classification_report(yte, pred, labels=CLASSES, output_dict=True, zero_division=0)
metrics = {
 "rows": int(len(y_ht)), "train_rows": int(train_mask.sum()), "test_rows": int(test_mask.sum()),
 "train_last_date": str(train_end_date), "test_first_date": str(unique_dates[date_cut]),
 "test_last_date": str(unique_dates[-1]),
 "weighted_historical_baseline": metrics_baseline,
 "ht_accuracy": float(accuracy_score(hte, np.asarray(RESULTS)[np.argmax(p_ht, axis=1)])),
 "ft_accuracy": float(accuracy_score(fte, np.asarray(RESULTS)[np.argmax(aligned_proba(ft_model, add_ht_onehot(Xte, hte), RESULTS), axis=1)])),
 "joint_accuracy": float(accuracy_score(yte, pred)),
 "joint_macro_f1": float(f1_score(yte, pred, labels=CLASSES, average="macro", zero_division=0)),
 "joint_log_loss": float(log_loss(yte, joint, labels=CLASSES)),
 "class_distribution": {c:int(np.sum(np.asarray([f"{h}/{f}" for h,f in zip(y_ht,y_ft)])==c)) for c in CLASSES},
 "test_class_distribution": {c:int(np.sum(yte==c)) for c in CLASSES},
 "per_class": {c: {k: float(v) for k,v in report[c].items()} for c in CLASSES},
 "confusion_matrix_labels": CLASSES, "confusion_matrix": cm.tolist()
}
# Direct nine-class model: test whether stronger minority-class weighting
# can recover reversal outcomes without multiplying two stage probabilities.
y_all = np.asarray([f"{h}/{f}" for h, f in zip(y_ht, y_ft)])
ytr9, yte9 = y_all[train_mask], y_all[test_mask]
counts9 = {c: int(np.sum(ytr9 == c)) for c in CLASSES}
class_weights9 = {c: (len(ytr9) / (len(CLASSES) * max(1, counts9[c]))) ** 0.7 for c in CLASSES}
direct_model = RandomForestClassifier(
    n_estimators=650, max_depth=12, min_samples_leaf=5,
    max_features=0.9, class_weight=class_weights9,
    random_state=43, n_jobs=-1
)
direct_model.fit(Xtr, ytr9)
direct_p_raw = direct_model.predict_proba(Xte)
direct_p = np.zeros((len(Xte), len(CLASSES)), dtype=float)
for j, c in enumerate(direct_model.classes_):
    direct_p[:, CLASSES.index(c)] = direct_p_raw[:, j]
direct_pred = np.asarray(CLASSES)[np.argmax(direct_p, axis=1)]
direct_report = classification_report(yte9, direct_pred, labels=CLASSES, output_dict=True, zero_division=0)
metrics["direct_9class"] = {
    "accuracy": float(accuracy_score(yte9, direct_pred)),
    "macro_f1": float(f1_score(yte9, direct_pred, labels=CLASSES, average="macro", zero_division=0)),
    "log_loss": float(log_loss(yte9, direct_p, labels=CLASSES)),
    "predicted_distribution": {c: int(np.sum(direct_pred == c)) for c in CLASSES},
    "per_class": {c: {k: float(v) for k, v in direct_report[c].items()} for c in CLASSES}
}
# Sweep class-weight strengths to find a useful precision/recall balance.
for exponent in (0.9, 1.0, 1.1, 1.2):
    weights = {c: (len(ytr9) / (len(CLASSES) * max(1, counts9[c]))) ** exponent for c in CLASSES}
    candidate = RandomForestClassifier(
        n_estimators=500, max_depth=13, min_samples_leaf=4,
        max_features=0.9, class_weight=weights,
        random_state=50 + int(exponent * 10), n_jobs=-1
    )
    candidate.fit(Xtr, ytr9)
    raw = candidate.predict_proba(Xte)
    probs = np.zeros((len(Xte), len(CLASSES)), dtype=float)
    for j, c in enumerate(candidate.classes_):
        probs[:, CLASSES.index(c)] = raw[:, j]
    labels = np.asarray(CLASSES)[np.argmax(probs, axis=1)]
    rep = classification_report(yte9, labels, labels=CLASSES, output_dict=True, zero_division=0)
    metrics[f"class_weight_exponent_{exponent:.1f}"] = {
        "accuracy": float(accuracy_score(yte9, labels)),
        "macro_f1": float(f1_score(yte9, labels, labels=CLASSES, average="macro", zero_division=0)),
        "log_loss": float(log_loss(yte9, probs, labels=CLASSES)),
        "predicted_distribution": {c: int(np.sum(labels == c)) for c in CLASSES},
        "per_class": {c: {k: float(v) for k, v in rep[c].items()} for c in CLASSES}
    }
# Conditional FT models trained separately for each observed HT result.
conditional_models = {}
conditional_probs = np.zeros((len(Xte), len(CLASSES)), dtype=float)
for hi, ht_result in enumerate(RESULTS):
    mask_ht = htr == ht_result
    model_ft = RandomForestClassifier(
        n_estimators=550, max_depth=12, min_samples_leaf=4,
        max_features=0.9, class_weight="balanced_subsample",
        random_state=70 + hi, n_jobs=-1
    )
    model_ft.fit(Xtr[mask_ht], ftr[mask_ht])
    conditional_models[ht_result] = model_ft
    raw = model_ft.predict_proba(Xte)
    aligned = np.zeros((len(Xte), len(RESULTS)), dtype=float)
    for j, cls in enumerate(model_ft.classes_):
        aligned[:, RESULTS.index(cls)] = raw[:, j]
    for fi, ft_result in enumerate(RESULTS):
        conditional_probs[:, CLASSES.index(f"{ht_result}/{ft_result}")] = p_ht[:, hi] * aligned[:, fi]
conditional_pred = np.asarray(CLASSES)[np.argmax(conditional_probs, axis=1)]
conditional_report = classification_report(yte, conditional_pred, labels=CLASSES, output_dict=True, zero_division=0)
metrics["separate_conditional_balanced"] = {
    "accuracy": float(accuracy_score(yte, conditional_pred)),
    "macro_f1": float(f1_score(yte, conditional_pred, labels=CLASSES, average="macro", zero_division=0)),
    "log_loss": float(log_loss(yte, conditional_probs, labels=CLASSES)),
    "predicted_distribution": {c: int(np.sum(conditional_pred == c)) for c in CLASSES},
    "per_class": {c: {k: float(v) for k, v in conditional_report[c].items()} for c in CLASSES}
}
# Dedicated reversal detector: HT winner loses the full-time match.
is_reversal = np.isin(y_all, ["1/2", "2/1"]).astype(int)
rev_train, rev_test = is_reversal[train_mask], is_reversal[test_mask]
reversal_model = RandomForestClassifier(
    n_estimators=700, max_depth=9, min_samples_leaf=5,
    max_features=0.9, class_weight="balanced_subsample",
    random_state=91, n_jobs=-1
)
reversal_model.fit(Xtr, rev_train)
rev_prob_raw = reversal_model.predict_proba(Xte)
rev_prob = rev_prob_raw[:, list(reversal_model.classes_).index(1)]
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support
rev_pred = (rev_prob >= 0.35).astype(int)
rev_precision, rev_recall, rev_f1, _ = precision_recall_fscore_support(
    rev_test, rev_pred, average="binary", zero_division=0
)
metrics["reversal_detector"] = {
    "positive_support": int(rev_test.sum()),
    "predicted_positive": int(rev_pred.sum()),
    "roc_auc": float(roc_auc_score(rev_test, rev_prob)),
    "average_precision": float(average_precision_score(rev_test, rev_prob)),
    "threshold_0_35": {
        "precision": float(rev_precision), "recall": float(rev_recall), "f1": float(rev_f1)
    }
}
# Gradient-boosted binary reversal detector for comparison.
from sklearn.ensemble import HistGradientBoostingClassifier
positive_weight = float((len(rev_train) - rev_train.sum()) / max(1, rev_train.sum()))
sample_weights = np.where(rev_train == 1, positive_weight, 1.0)
hgb_reversal = HistGradientBoostingClassifier(
    learning_rate=0.05, max_iter=250, max_leaf_nodes=15,
    min_samples_leaf=25, l2_regularization=5.0, random_state=93
)
hgb_reversal.fit(Xtr, rev_train, sample_weight=sample_weights)
hgb_prob = hgb_reversal.predict_proba(Xte)[:, list(hgb_reversal.classes_).index(1)]
hgb_precision, hgb_recall, hgb_f1, _ = precision_recall_fscore_support(
    rev_test, (hgb_prob >= 0.35).astype(int), average="binary", zero_division=0
)
metrics["hist_gradient_reversal"] = {
    "roc_auc": float(roc_auc_score(rev_test, hgb_prob)),
    "average_precision": float(average_precision_score(rev_test, hgb_prob)),
    "threshold_0_35": {
        "precision": float(hgb_precision), "recall": float(hgb_recall), "f1": float(hgb_f1)
    }
}
direction_mask_train = np.isin(ytr9, ["1/2", "2/1"])
direction_mask_test = np.isin(yte9, ["1/2", "2/1"])
direction_y_train = ytr9[direction_mask_train]
direction_y_test = yte9[direction_mask_test]
direction_model = RandomForestClassifier(
    n_estimators=500, max_depth=8, min_samples_leaf=3,
    class_weight="balanced", random_state=92, n_jobs=-1
)
direction_model.fit(Xtr[direction_mask_train], direction_y_train)
direction_pred = direction_model.predict(Xte[direction_mask_test])
direction_report = classification_report(direction_y_test, direction_pred,
    labels=["1/2", "2/1"], output_dict=True, zero_division=0)
metrics["reversal_direction"] = {
    "accuracy": float(accuracy_score(direction_y_test, direction_pred)),
    "per_class": {c: {k: float(v) for k, v in direction_report[c].items()} for c in ["1/2", "2/1"]}
}
# Independent half-time and full-time marginals: test whether disagreement
# between the two outcome models can identify 2/1 and 1/2 transitions.
ft_independent_model = RandomForestClassifier(**params)
ft_independent_model.fit(Xtr, ftr)
p_ft_independent = aligned_proba(ft_independent_model, Xte, RESULTS)
joint_independent = np.zeros((len(Xte), len(CLASSES)), dtype=float)
for hi, h in enumerate(RESULTS):
    for fi, f in enumerate(RESULTS):
        joint_independent[:, CLASSES.index(f"{h}/{f}")] = p_ht[:, hi] * p_ft_independent[:, fi]
independent_pred = np.asarray(CLASSES)[np.argmax(joint_independent, axis=1)]
independent_report = classification_report(yte, independent_pred, labels=CLASSES, output_dict=True, zero_division=0)
independent_reversal = joint_independent[:, CLASSES.index("1/2")] + joint_independent[:, CLASSES.index("2/1")]
metrics["independent_marginal_joint"] = {
    "accuracy": float(accuracy_score(yte, independent_pred)),
    "macro_f1": float(f1_score(yte, independent_pred, labels=CLASSES, average="macro", zero_division=0)),
    "log_loss": float(log_loss(yte, joint_independent, labels=CLASSES)),
    "predicted_distribution": {c: int(np.sum(independent_pred == c)) for c in CLASSES},
    "per_class": {c: {k: float(v) for k, v in independent_report[c].items()} for c in CLASSES},
    "reversal_auc": float(roc_auc_score(rev_test, independent_reversal)),
    "reversal_average_precision": float(average_precision_score(rev_test, independent_reversal)),
    "mean_reversal_probability": float(np.mean(independent_reversal)),
    "mean_reversal_probability_actual": float(np.mean(independent_reversal[rev_test])),
    "mean_reversal_probability_other": float(np.mean(independent_reversal[~rev_test]))
}
artifact = {"version":"HTFT_TEAM_TRANSITION_PROFILE_8", "features":FEATURES,
            "ht_classes":RESULTS, "ft_classes":RESULTS,
            "ht_model":serialize_model(ht_model), "conditional_ft_model":serialize_model(ft_model),
            "direct_9class_model":serialize_model(direct_model),
            "metrics":metrics}
OUT.write_text(json.dumps(artifact, separators=(",", ":")), encoding="utf-8")
METRICS.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(json.dumps(metrics, indent=2))

# Trigger CI to evaluate the independent half-by-half Poisson HTFT method.

# Run the independent HT/FT marginal probability validation.
