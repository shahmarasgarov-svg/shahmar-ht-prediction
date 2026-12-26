import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.predict import load_matches
from api.htft_model import predict_htft

rows = load_matches()
if not rows:
    raise RuntimeError("Historical match dataset is empty.")
sample = rows[-1]
result = predict_htft(
    sample["home_team"], sample["away_team"], "2026-12-22"
)
expected = {f"{h}/{f}" for h in ("1", "X", "2") for f in ("1", "X", "2")}
assert set(result["probabilities"]) == expected
assert abs(sum(result["probabilities"].values()) - 1.0) < 0.001
assert set(result["reversal_probabilities"]) == {"1/2", "2/1"}
assert result["reversal_best"] in {"1/2", "2/1"}
assert all(0 <= p <= 1 for p in result["probabilities"].values())
assert abs(sum(result["ht_marginal"].values()) - 1.0) < 0.001
assert abs(sum(result["ft_marginal"].values()) - 1.0) < 0.001
assert abs(result["reversal_total"] - sum(result["reversal_probabilities"].values())) < 0.001
print({
    "best": result["best"],
    "reversal_best": result["reversal_best"],
    "reversal_probabilities": result["reversal_probabilities"],
    "probability_sum": sum(result["probabilities"].values()),
    "method": result["method"]
})

# CI sanity test for the live HTFT predictor.
