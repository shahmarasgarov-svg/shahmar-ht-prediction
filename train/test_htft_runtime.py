import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.predict import load_matches, team_history, num
from api.htft_model import predict_htft

rows = load_matches()
if not rows:
    raise RuntimeError("Historical match dataset is empty.")
sample = rows[-1]
check_date = "2026-12-22"
for team, venue in ((sample["home_team"], None), (sample["home_team"], "home"),
                    (sample["away_team"], None), (sample["away_team"], "away")):
    expected_history = []
    for match in rows:
        if match.get("match_date", "") >= check_date:
            continue
        is_home = match.get("home_team", "").strip().casefold() == team.casefold()
        is_away = match.get("away_team", "").strip().casefold() == team.casefold()
        if not (is_home or is_away):
            continue
        if venue == "home" and not is_home:
            continue
        if venue == "away" and not is_away:
            continue
        if is_home:
            values = (num(match, "ft_home"), num(match, "ft_away"),
                      num(match, "ht_home"), num(match, "ht_away"))
        else:
            values = (num(match, "ft_away"), num(match, "ft_home"),
                      num(match, "ht_away"), num(match, "ht_home"))
        expected_history.append((match.get("match_date", ""), *values))
    expected_history.sort(key=lambda item: item[0], reverse=True)
    assert team_history(team, check_date, venue) == expected_history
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
blended = predict_htft(
    sample["home_team"], sample["away_team"], "2026-12-22",
    ft_probabilities={"1": 0.50, "X": 0.30, "2": 0.20}
)
assert abs(blended["ft_marginal"]["1"] - 0.50) < 0.001
assert abs(blended["ft_marginal"]["X"] - 0.30) < 0.001
assert abs(blended["ft_marginal"]["2"] - 0.20) < 0.001
assert blended["method"] == "team_ht_transition_plus_w8_ft"
expanded = predict_htft(
    sample["home_team"], sample["away_team"], "2026-12-22",
    history_limit=50, venue_limit=30, smoothing=1.2,
    decay=24.0, all_weight=0.5
)
assert abs(sum(expanded["probabilities"].values()) - 1.0) < 0.001
assert expanded["history_limit"] == 50 and expanded["venue_limit"] == 30
print({
    "best": result["best"],
    "reversal_best": result["reversal_best"],
    "reversal_probabilities": result["reversal_probabilities"],
    "probability_sum": sum(result["probabilities"].values()),
    "method": result["method"]
})

# CI sanity test for the live HTFT predictor.
