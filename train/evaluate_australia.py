import csv
import json
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.australia_model import predict_australia, DATA_PATH

with DATA_PATH.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

test = [r for r in rows if r["season"] == "2025-2026"]
train = [r for r in rows if r["season"] in ("2023-2024", "2024-2025")]
if len(test) < 100 or len(train) < 250:
    raise SystemExit("A-League train/test split is incomplete")

actual_1x2 = []
pred_1x2 = []
actual_htft = []
pred_htft = []
for r in test:
    p = predict_australia(r["home_team"], r["away_team"], r["match_date"])
    if not p.get("available"):
        continue
    ht_h, ht_a = map(int, r["ht_result"].split(":"))
    ft_h, ft_a = map(int, r["ft_result"].split(":"))
    actual_1x2.append("1" if ft_h > ft_a else ("2" if ft_h < ft_a else "X"))
    pred_1x2.append(p["one_x_two"])
    ht = "1" if ht_h > ht_a else ("2" if ht_h < ht_a else "X")
    ft = actual_1x2[-1]
    actual_htft.append(ht + "/" + ft)
    pred_htft.append(p["htft"]["probabilities"])

def score(actual, predicted):
    labels = sorted(set(actual))
    accuracy = sum(max(p, key=p.get) == a for a, p in zip(actual, predicted)) / max(1, len(actual))
    logloss = -sum(math.log(max(1e-12, p.get(a, 1e-12))) for a, p in zip(actual, predicted)) / max(1, len(actual))
    brier = sum(sum((p.get(k,0.0) - (1.0 if k == a else 0.0))**2 for k in labels) for a,p in zip(actual,predicted)) / max(1,len(actual))
    return {"n":len(actual),"accuracy":round(accuracy,4),"logloss":round(logloss,4),"brier":round(brier,4)}

metrics = {
    "dataset_rows":len(rows),
    "train_seasons":["2023-2024","2024-2025"],
    "test_season":"2025-2026",
    "one_x_two":score(actual_1x2,pred_1x2),
    "htft_9class":score(actual_htft,pred_htft),
}
Path("AUSTRALIA_ALEAGUE_METRICS.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
print(json.dumps(metrics,indent=2))
if metrics["one_x_two"]["n"] < 100 or metrics["htft_9class"]["n"] < 100:
    raise SystemExit("Not enough out-of-sample predictions")
