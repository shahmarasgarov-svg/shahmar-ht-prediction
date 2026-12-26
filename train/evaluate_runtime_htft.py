import sys
from pathlib import Path
from collections import Counter
import json
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.predict import load_matches, build_features, validate_features, load_model, probabilities, W8_PATH
from api.htft_model import predict_htft, COMBOS

rows = sorted(load_matches(), key=lambda x: (x.get('match_date', ''), x.get('time', '')))
dates = sorted({r.get('match_date', '') for r in rows if r.get('match_date')})
cut = max(1, min(len(dates)-1, int(len(dates)*0.80)))
train_last = dates[cut-1]
test = [r for r in rows if r.get('match_date', '') > train_last and r.get('htft_actual') in COMBOS]
truth, pred_base, probs_base, pred_w8, probs_w8 = [], [], [], [], []
w8_model = load_model('W8_MAIN', W8_PATH)
for i, row in enumerate(test, 1):
    base = predict_htft(row['home_team'], row['away_team'], row['match_date'])
    features, match_date, counts = build_features({
        'league': row['league'], 'home_team': row['home_team'],
        'away_team': row['away_team'], 'match_date': row['match_date']
    })
    w8 = probabilities(w8_model, validate_features({'features': features}))
    blended = predict_htft(row['home_team'], row['away_team'], row['match_date'], w8)
    truth.append(row['htft_actual'])
    probs_base.append([base['probabilities'][c] for c in COMBOS])
    pred_base.append(max(base['probabilities'], key=base['probabilities'].get))
    probs_w8.append([blended['probabilities'][c] for c in COMBOS])
    pred_w8.append(max(blended['probabilities'], key=blended['probabilities'].get))
    if i % 200 == 0: print(f'evaluated {i}/{len(test)}')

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
  'train_last_date': train_last, 'test_rows': int(len(test)),
  'reversal_support': int(rev_true.sum()),
  'actual_distribution': dict(Counter(truth)),
  'baseline': score('factorized_team_ht_transition', pred_base, probs_base),
  'w8_blended': score('team_ht_transition_plus_w8_ft', pred_w8, probs_w8)
}
(ROOT/'HTFT_RUNTIME_METRICS.json').write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))