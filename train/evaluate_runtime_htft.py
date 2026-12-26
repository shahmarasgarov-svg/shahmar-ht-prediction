import sys
from pathlib import Path
from collections import Counter
import json
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.predict import load_matches
from api.htft_model import predict_htft, COMBOS

rows = sorted(load_matches(), key=lambda x: (x.get('match_date', ''), x.get('time', '')))
dates = sorted({r.get('match_date', '') for r in rows if r.get('match_date')})
cut = max(1, min(len(dates)-1, int(len(dates)*0.80)))
train_last = dates[cut-1]
test = [r for r in rows if r.get('match_date', '') > train_last and r.get('htft_actual') in COMBOS]
truth, pred, probs = [], [], []
for i, row in enumerate(test, 1):
    result = predict_htft(row['home_team'], row['away_team'], row['match_date'])
    truth.append(row['htft_actual'])
    probs.append([result['probabilities'][c] for c in COMBOS])
    pred.append(max(result['probabilities'], key=result['probabilities'].get))
    if i % 200 == 0: print(f'evaluated {i}/{len(test)}')
truth = np.asarray(truth)
probs = np.asarray(probs)
pred = np.asarray(pred)
rev_true = np.isin(truth, ['1/2', '2/1'])
rev_prob = probs[:, COMBOS.index('1/2')] + probs[:, COMBOS.index('2/1')]
rev_pred = np.isin(pred, ['1/2', '2/1'])
metrics = {
  'method': 'runtime_factorized_team_ht_transition',
  'train_last_date': train_last, 'test_rows': int(len(test)),
  'accuracy': float(accuracy_score(truth, pred)),
  'macro_f1': float(f1_score(truth, pred, labels=list(COMBOS), average='macro', zero_division=0)),
  'log_loss': float(log_loss(truth, probs, labels=list(COMBOS))),
  'actual_distribution': dict(Counter(truth)),
  'predicted_distribution': dict(Counter(pred)),
  'reversal_support': int(rev_true.sum()),
  'reversal_predicted': int(rev_pred.sum()),
  'reversal_precision': float((rev_true & rev_pred).sum()/max(1, rev_pred.sum())),
  'reversal_recall': float((rev_true & rev_pred).sum()/max(1, rev_true.sum())),
  'reversal_auc': float(roc_auc_score(rev_true, rev_prob)),
  'reversal_average_precision': float(average_precision_score(rev_true, rev_prob)),
  'mean_reversal_probability': float(rev_prob.mean()),
}
(ROOT/'HTFT_RUNTIME_METRICS.json').write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))