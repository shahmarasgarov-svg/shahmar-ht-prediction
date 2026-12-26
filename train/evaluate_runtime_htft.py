import sys
from pathlib import Path
from collections import Counter
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.predict import load_matches, build_features, validate_features, LEAGUES
from api.htft_model import predict_htft, COMBOS

# Strict chronological holdout: never use the pre-trained W8 model here,
# because metadata_5994 shows it was trained through 2026-08-30, inside this
# holdout. Train a fresh 1X2 model only on rows dated <= train_last.
rows = sorted(load_matches(), key=lambda x: (x.get('match_date', ''), x.get('time', '')))
dates = sorted({r.get('match_date', '') for r in rows if r.get('match_date')})
cut = max(1, min(len(dates)-1, int(len(dates)*0.80)))
train_last = dates[cut-1]
result_map = {'H': '1', 'D': 'X', 'A': '2', '1': '1', 'X': 'X', '2': '2'}
train = [r for r in rows if r.get('match_date', '') <= train_last and r.get('result') in result_map]
test = [r for r in rows if r.get('match_date', '') > train_last and r.get('htft_actual') in COMBOS]

def feature_row(row):
    features, _, _ = build_features({
        'league': row['league'], 'home_team': row['home_team'],
        'away_team': row['away_team'], 'match_date': row['match_date']
    })
    return validate_features({'features': features})

X_train = np.asarray([feature_row(r) for r in train], dtype=float)
y_train = np.asarray([result_map[r['result']] for r in train])
X_test = np.asarray([feature_row(r) for r in test], dtype=float)
model = RandomForestClassifier(
    n_estimators=500, max_depth=10, min_samples_leaf=10,
    max_features=0.8, class_weight=None, random_state=42, n_jobs=-1
)
model.fit(X_train, y_train)
class_index = {label: i for i, label in enumerate(model.classes_)}

truth, pred_base, probs_base, pred_ft, probs_ft = [], [], [], [], []
global_candidates = {w: [] for w in (0.10, 0.25, 0.40)}
pred_expanded, probs_expanded, pred_expanded_ft, probs_expanded_ft = [], [], [], []
for i, (row, x) in enumerate(zip(test, X_test), 1):
    base = predict_htft(row['home_team'], row['away_team'], row['match_date'], global_weight=0.0)
    p = model.predict_proba(x.reshape(1, -1))[0]
    ft_probs = {label: float(p[class_index[label]]) if label in class_index else 0.0 for label in ('1','X','2')}
    blended = predict_htft(row['home_team'], row['away_team'], row['match_date'], ft_probs, global_weight=0.0)
    for weight in global_candidates:
        candidate = predict_htft(row['home_team'], row['away_team'], row['match_date'], ft_probs, global_weight=weight)
        global_candidates[weight].append([candidate['probabilities'][c] for c in COMBOS])
    expanded = predict_htft(
        row['home_team'], row['away_team'], row['match_date'],
        history_limit=50, venue_limit=30, smoothing=1.2,
        decay=24.0, all_weight=0.5, global_weight=0.0
    )
    expanded_ft = predict_htft(
        row['home_team'], row['away_team'], row['match_date'], ft_probs,
        history_limit=50, venue_limit=30, smoothing=1.2,
        decay=24.0, all_weight=0.5, global_weight=0.0
    )
    truth.append(row['htft_actual'])
    probs_base.append([base['probabilities'][c] for c in COMBOS])
    pred_base.append(max(base['probabilities'], key=base['probabilities'].get))
    probs_ft.append([blended['probabilities'][c] for c in COMBOS])
    pred_ft.append(max(blended['probabilities'], key=blended['probabilities'].get))
    probs_expanded.append([expanded['probabilities'][c] for c in COMBOS])
    pred_expanded.append(max(expanded['probabilities'], key=expanded['probabilities'].get))
    probs_expanded_ft.append([expanded_ft['probabilities'][c] for c in COMBOS])
    pred_expanded_ft.append(max(expanded_ft['probabilities'], key=expanded_ft['probabilities'].get))
    if i % 200 == 0:
        print(f'evaluated {i}/{len(test)}')

truth = np.asarray(truth)
rev_true = np.isin(truth, ['1/2', '2/1'])
def score(name, pred, probs):
    pred, probs = np.asarray(pred), np.asarray(probs)
    rev_prob = probs[:, COMBOS.index('1/2')] + probs[:, COMBOS.index('2/1')]
    rev_pred = np.isin(pred, ['1/2', '2/1'])
    lex = sorted(COMBOS)
    lex_probs = probs[:, [COMBOS.index(c) for c in lex]]
    return {
      'method': name, 'accuracy': float(accuracy_score(truth, pred)),
      'macro_f1': float(f1_score(truth, pred, labels=list(COMBOS), average='macro', zero_division=0)),
      'log_loss': float(log_loss(truth, lex_probs, labels=lex)),
      'predicted_distribution': dict(Counter(pred)),
      'reversal_predicted': int(rev_pred.sum()),
      'reversal_precision': float((rev_true & rev_pred).sum()/max(1, rev_pred.sum())),
      'reversal_recall': float((rev_true & rev_pred).sum()/max(1, rev_true.sum())),
      'reversal_auc': float(roc_auc_score(rev_true, rev_prob)),
      'reversal_average_precision': float(average_precision_score(rev_true, rev_prob)),
      'mean_reversal_probability': float(rev_prob.mean()),
      '1/2_auc': float(roc_auc_score(truth == '1/2', probs[:, COMBOS.index('1/2')])),
      '2/1_auc': float(roc_auc_score(truth == '2/1', probs[:, COMBOS.index('2/1')]))
    }
metrics = {
  'train_last_date': train_last, 'train_rows': int(len(train)),
  'test_rows': int(len(test)), 'reversal_support': int(rev_true.sum()),
  'actual_distribution': dict(Counter(truth)),
  'baseline': score('factorized_team_ht_transition', pred_base, probs_base),
  'strict_walk_forward_ft_blend': score('strict_train_only_1x2_plus_team_ht_transition', pred_ft, probs_ft),
  'expanded_history': score('expanded_50_all_30_venue', pred_expanded, probs_expanded),
  'expanded_history_ft_blend': score('expanded_50_all_30_venue_plus_ft', pred_expanded_ft, probs_expanded_ft),
  'global_prior_candidates': {
    str(weight): score(
      f'team_transition_plus_global_prior_{weight}',
      [COMBOS[int(np.argmax(p))] for p in values],
      values
    ) for weight, values in global_candidates.items()
  },
  'ft_model': {
    'type': 'RandomForestClassifier', 'train_rows': int(len(train)),
    'classes': list(model.classes_), 'parameters': model.get_params()
  }
}
(ROOT/'HTFT_RUNTIME_METRICS.json').write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))
