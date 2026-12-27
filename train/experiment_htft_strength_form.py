import sys, json, math
from pathlib import Path
from collections import Counter, defaultdict, deque
import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.predict import load_matches, build_features, validate_features
from api.htft_model import predict_htft, COMBOS

LEAGUES = ("france1", "germany1", "italy1", "premier", "spain1")
RESULTS = ("1", "X", "2")
K, HOME_ADV, SCALE = 20.0, 60.0, 400.0

def result(a, b):
    return "1" if a > b else ("2" if a < b else "X")

def mean(rows, idx):
    return float(np.mean([r[idx] for r in rows])) if rows else 0.0

def summarize(hist, venue):
    all_rows = list(hist)
    venue_rows = [r for r in all_rows if r[8] == venue]
    out = []
    for n in (5, 10, 20):
        q = all_rows[-n:]
        out += [mean(q, i) for i in (0, 1, 2, 3, 4, 5, 6, 7)]
    qv = venue_rows[-12:]
    out += [mean(qv, i) for i in (0, 1, 2, 3, 4, 5, 6, 7)]
    # Recent opponent strength and performance adjusted for the opponent faced.
    for n in (5, 10, 20):
        q = all_rows[-n:]
        out += [mean(q, 9), mean(q, 10), mean(q, 12)]
    return out

rows = sorted(load_matches(), key=lambda r: (r.get("match_date", ""), r.get("time", "")))
rows = [r for r in rows if r.get("htft_actual") in COMBOS]
dates = sorted({r["match_date"] for r in rows})
cut = max(1, min(len(dates)-1, int(len(dates) * 0.80)))
train_last = dates[cut-1]
ratings = defaultdict(lambda: 1500.0)
history = defaultdict(lambda: deque(maxlen=40))
X, y, test_rows = [], [], []

# All fixtures on a date are featurized before any results from that date update Elo/form.
for day in dates:
    day_rows = [r for r in rows if r["match_date"] == day]
    pending = []
    for r in day_rows:
        h, a = r["home_team"].strip(), r["away_team"].strip()
        league = r.get("league", "")
        eh, ea = ratings[h], ratings[a]
        exp_home = 1.0 / (1.0 + 10.0 ** (-((eh + HOME_ADV - ea) / SCALE)))
        hs = summarize(history[h], "H")
        aws = summarize(history[a], "A")
        base, _, _ = build_features({
            "league": league, "home_team": h, "away_team": a, "match_date": day
        })
        # Opponent-strength gap, current Elo expectation, and strength-adjusted form.
        feats = [
            eh, ea, eh - ea, exp_home,
            (eh - 1500.0) / SCALE, (ea - 1500.0) / SCALE,
            *hs, *aws,
        ]
        # Differences in corresponding recent form and strength-adjusted measures.
        for i in range(min(len(hs), len(aws))):
            feats.append(hs[i] - aws[i])
        feats += [float(league == code) for code in LEAGUES]
        X.append(feats)
        y.append(r["htft_actual"])
        if day > train_last:
            test_rows.append((r, base))
        try:
            fh, fa = float(r["ft_home"]), float(r["ft_away"])
            hh, ha = float(r["ht_home"]), float(r["ht_away"])
        except (KeyError, TypeError, ValueError):
            continue
        pending.append((h, a, fh, fa, hh, ha, eh, ea))
    for h, a, fh, fa, hh, ha, eh, ea in pending:
        delta = eh + HOME_ADV - ea
        expected = 1.0 / (1.0 + 10.0 ** (-delta / SCALE))
        score = 1.0 if fh > fa else (0.5 if fh == fa else 0.0)
        change = K * (1.0 + min(abs(fh-fa), 3) * 0.15) * (score - expected)
        ratings[h] = eh + change
        ratings[a] = ea - change
        opp_exp_home_gd = max(-1.25, min(1.25, (eh - ea + HOME_ADV) / SCALE * 0.85))
        home_adj_gd = (fh - fa) - opp_exp_home_gd
        away_adj_gd = (fa - fh) + opp_exp_home_gd
        hp = 3 if fh > fa else (1 if fh == fa else 0)
        ap = 3 if fa > fh else (1 if fa == fh else 0)
        # gf, ga, HT gf, HT ga, points, opponent Elo, adjusted GD, adjusted points, venue, adjusted GD, opponent rating, points
        home_expected_points = 3.0 * exp_home
        away_expected_points = 3.0 * (1.0 - exp_home)
        history[h].append((fh, fa, hh, ha, hp, ea, home_adj_gd, hp - 1.0, "H", home_adj_gd, ea, hp, hp - home_expected_points))
        history[a].append((fa, fh, ha, hh, ap, eh, away_adj_gd, ap - 1.0, "A", away_adj_gd, eh, ap, ap - away_expected_points))

X = np.asarray(X, dtype=float)
y = np.asarray(y)
dates_arr = np.asarray([r["match_date"] for r in rows])
train_mask, test_mask = dates_arr <= train_last, dates_arr > train_last
Xtr, Xte, ytr, yte = X[train_mask], X[test_mask], y[train_mask], y[test_mask]
if len(test_rows) != len(yte):
    raise RuntimeError("Test feature rows do not align with the chronological test split.")

counts = Counter(ytr)
weights = {c: math.sqrt(len(ytr) / (len(COMBOS) * counts[c])) for c in counts}
sample_weights = np.asarray([weights[c] for c in ytr])
models = {
    "rf_strength_form": RandomForestClassifier(
        n_estimators=600, max_depth=14, min_samples_leaf=8, max_features=0.85,
        class_weight="balanced_subsample", random_state=81, n_jobs=-1
    ),
    "hist_strength_form": HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.035, max_leaf_nodes=15,
        min_samples_leaf=22, l2_regularization=4.0, random_state=82
    )
}

def score(name, truth, probs):
    pred = np.asarray([COMBOS[i] for i in probs.argmax(axis=1)])
    rev_true = np.isin(truth, ("1/2", "2/1"))
    rev_prob = probs[:, COMBOS.index("1/2")] + probs[:, COMBOS.index("2/1")]
    rev_pred = np.isin(pred, ("1/2", "2/1"))
    lex = sorted(COMBOS)
    lex_probs = probs[:, [COMBOS.index(c) for c in lex]]
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(f1_score(truth, pred, labels=list(COMBOS), average="macro", zero_division=0)),
        "log_loss": float(log_loss(truth, lex_probs, labels=lex)),
        "predicted_distribution": dict(Counter(pred)),
        "reversal": {
            "support": int(rev_true.sum()), "predicted": int(rev_pred.sum()),
            "precision": float((rev_true & rev_pred).sum() / max(1, rev_pred.sum())),
            "recall": float((rev_true & rev_pred).sum() / max(1, rev_true.sum())),
            "auc": float(roc_auc_score(rev_true, rev_prob)),
            "average_precision": float(average_precision_score(rev_true, rev_prob)),
            "mean_probability": float(rev_prob.mean())
        },
        "1_2_auc": float(roc_auc_score(truth == "1/2", probs[:, COMBOS.index("1/2")])),
        "2_1_auc": float(roc_auc_score(truth == "2/1", probs[:, COMBOS.index("2/1")]))
    }

# Strict walk-forward 1X2 marginal: train only on results dated <= train_last.
result_map = {"H": "1", "D": "X", "A": "2", "1": "1", "X": "X", "2": "2"}
ft_train = [
    r for r in load_matches()
    if r.get("match_date", "") <= train_last and r.get("result") in result_map
]
def base_feature_row(r):
    feats, _, _ = build_features({
        "league": r["league"], "home_team": r["home_team"],
        "away_team": r["away_team"], "match_date": r["match_date"]
    })
    return validate_features({"features": feats})
X_ft = np.asarray([base_feature_row(r) for r in ft_train], dtype=float)
y_ft = np.asarray([result_map[r["result"]] for r in ft_train])
ft_model = RandomForestClassifier(
    n_estimators=500, max_depth=10, min_samples_leaf=10,
    max_features=0.8, class_weight=None, random_state=42, n_jobs=-1
).fit(X_ft, y_ft)
ft_class_index = {label: index for index, label in enumerate(ft_model.classes_)}
base_probs = []
for r, _ in test_rows:
    x = np.asarray(base_feature_row(r), dtype=float).reshape(1, -1)
    raw = ft_model.predict_proba(x)[0]
    ft = {label: float(raw[ft_class_index[label]]) if label in ft_class_index else 0.0
          for label in RESULTS}
    joint = predict_htft(r["home_team"], r["away_team"], r["match_date"], ft)
    base_probs.append([joint["probabilities"][c] for c in COMBOS])
base_probs = np.asarray(base_probs)
results = {"production_baseline": score("production_baseline", yte, base_probs), "experiments": {}, "rf_blends": {}}
experiment_probs = {}

for name, model in models.items():
    if name.startswith("hist"):
        model.fit(Xtr, ytr, sample_weight=sample_weights)
    else:
        model.fit(Xtr, ytr)
    raw = model.predict_proba(Xte)
    probs = np.zeros((len(yte), len(COMBOS)))
    for j, label in enumerate(model.classes_):
        probs[:, COMBOS.index(label)] = raw[:, j]
    probs = np.clip(probs, 1e-8, None)
    probs /= probs.sum(axis=1, keepdims=True)
    results["experiments"][name] = score(name, yte, probs)
    experiment_probs[name] = probs
    print(name, json.dumps(results["experiments"][name]))

# Diagnostic blends: retain the production model as the anchor and measure
# whether a small strength/form signal improves the joint distribution.
rf_probs = experiment_probs["rf_strength_form"]
for weight in (0.05, 0.10, 0.15, 0.20, 0.30):
    blended = (1.0 - weight) * base_probs + weight * rf_probs
    blended /= blended.sum(axis=1, keepdims=True)
    key = f"production_plus_rf_{weight:.2f}"
    results["rf_blends"][key] = score(key, yte, blended)
    print(key, json.dumps(results["rf_blends"][key]))

out = {
    "method": "chronological_opponent_strength_adjusted_form",
    "train_last_date": train_last,
    "test_dates": [str(min(dates_arr[test_mask])), str(max(dates_arr[test_mask]))],
    "train_rows": int(train_mask.sum()), "test_rows": int(test_mask.sum()),
    "feature_count": int(X.shape[1]),
    "feature_groups": ["pre_match_elo", "last5_10_20_form", "venue_form", "opponent_elo_strength", "opponent_adjusted_goal_difference_and_points", "form_differences", "league"],
    **results
}
(ROOT / "HTFT_STRENGTH_FORM_METRICS.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
