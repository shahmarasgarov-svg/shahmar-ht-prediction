import csv
import json
import math
from datetime import date
from pathlib import Path
from http.server import BaseHTTPRequestHandler


ROOT = Path(__file__).resolve().parents[1]
META_PATH = ROOT / "metadata_5994.json"
DATA_PATH = ROOT / "htft_top5_leagues_dataset_CLEAN_5994.csv"
W8_PATH = ROOT / "W8_MAIN_5994.json"
W7_PATH = ROOT / "W7_BACKUP_5994.json"

with META_PATH.open("r", encoding="utf-8") as f:
    META = json.load(f)

FEATURES = META["feature_columns"]
CLASS_ORDER = [str(x) for x in META["class_order"]]
LEAGUES = ["france1", "germany1", "italy1", "premier", "spain1"]
_MODELS = {}
_MATCHES = None
_TEAM_HISTORY_INDEX = None


def load_matches():
    global _MATCHES
    if _MATCHES is None:
        if not DATA_PATH.is_file():
            raise RuntimeError("Historical dataset is missing.")
        with DATA_PATH.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        required = {
            "league", "match_date", "home_team", "away_team",
            "ht_home", "ht_away", "ft_home", "ft_away"
        }
        if not rows or not required.issubset(rows[0].keys()):
            raise RuntimeError("Dataset columns are incomplete.")
        _MATCHES = rows
    return _MATCHES


def load_model(name, path):
    if name not in _MODELS:
        if not path.is_file():
            raise RuntimeError(f"{name} JSON model is missing.")
        with path.open("r", encoding="utf-8") as f:
            model = json.load(f)
        trees = model.get("oblivious_trees", [])
        if not trees:
            raise RuntimeError(f"{name} contains no trees.")
        float_features = model.get("features_info", {}).get("float_features", [])
        if len(float_features) != len(FEATURES):
            raise RuntimeError(f"{name} feature count does not match metadata.")
        model_feature_names = [None] * len(float_features)
        for item in float_features:
            model_feature_names[item["feature_index"]] = item.get("feature_id")
        if model_feature_names != FEATURES:
            raise RuntimeError(f"{name} feature order does not match metadata.")
        for tree in trees:
            depth = len(tree.get("splits", []))
            if depth == 0 or len(tree.get("leaf_values", [])) != (2 ** depth) * len(CLASS_ORDER):
                raise RuntimeError(f"{name} has an unsupported tree layout.")
            if any(split.get("split_type") != "FloatFeature" for split in tree["splits"]):
                raise RuntimeError(f"{name} contains an unsupported split type.")
        _MODELS[name] = model
    return _MODELS[name]


def predict_proba(model, row):
    class_count = len(CLASS_ORDER)
    raw = [0.0] * class_count
    for tree in model["oblivious_trees"]:
        leaf_index = 0
        for depth, split in enumerate(tree["splits"]):
            feature_index = split["float_feature_index"]
            if row[feature_index] > split["border"]:
                leaf_index |= (1 << depth)
        offset = leaf_index * class_count
        leaves = tree["leaf_values"]
        for class_index in range(class_count):
            raw[class_index] += leaves[offset + class_index]

    scale, bias = model.get("scale_and_bias", [1.0, [0.0] * class_count])
    raw = [raw[i] * scale + bias[i] for i in range(class_count)]
    maximum = max(raw)
    exp_values = [math.exp(value - maximum) for value in raw]
    total = sum(exp_values)
    return {label: round(exp_values[i] / total, 6)
            for i, label in enumerate(CLASS_ORDER)}


def num(row, key):
    try:
        value = float(row[key])
        return value if math.isfinite(value) else 0.0
    except (KeyError, TypeError, ValueError):
        return 0.0


def _team_history_index():
    global _TEAM_HISTORY_INDEX
    if _TEAM_HISTORY_INDEX is not None:
        return _TEAM_HISTORY_INDEX
    index = {}
    for match in load_matches():
        match_date = match.get("match_date", "")
        home = match.get("home_team", "").strip().casefold()
        away = match.get("away_team", "").strip().casefold()
        if home:
            index.setdefault(home, []).append((
                match_date, num(match, "ft_home"), num(match, "ft_away"),
                num(match, "ht_home"), num(match, "ht_away"), "home"
            ))
        if away:
            index.setdefault(away, []).append((
                match_date, num(match, "ft_away"), num(match, "ft_home"),
                num(match, "ht_away"), num(match, "ht_home"), "away"
            ))
    for history in index.values():
        history.sort(key=lambda item: item[0], reverse=True)
    _TEAM_HISTORY_INDEX = index
    return index


def team_history(team, before_date, venue=None):
    history = []
    target = team.strip().casefold()
    for item in _team_history_index().get(target, ()):
        if item[0] >= before_date:
            continue
        if venue is not None and item[5] != venue:
            continue
        history.append(item[:5])
    return history


def avg(history, index):
    return round(sum(x[index] for x in history) / len(history), 6) if history else 0.0


def build_features(match):
    league = str(match.get("league", "")).strip().lower()
    home = str(match.get("home_team", "")).strip()
    away = str(match.get("away_team", "")).strip()
    match_date = str(match.get("match_date") or date.today().isoformat())[:10]
    if league not in LEAGUES:
        raise ValueError("league must be one of: " + ", ".join(LEAGUES))
    if not home or not away or home.casefold() == away.casefold():
        raise ValueError("Valid home_team and away_team are required.")
    try:
        date.fromisoformat(match_date)
    except ValueError:
        raise ValueError("match_date must use YYYY-MM-DD format.")

    hh = team_history(home, match_date)
    ah = team_history(away, match_date)
    hv = team_history(home, match_date, "home")
    av = team_history(away, match_date, "away")

    features = {
        "home_last5_gf": avg(hh[:5], 1), "home_last5_ga": avg(hh[:5], 2),
        "home_last20_gf": avg(hh[:20], 1), "home_last20_ga": avg(hh[:20], 2),
        "home_last5_ht_gf": avg(hh[:5], 3), "home_last5_ht_ga": avg(hh[:5], 4),
        "home_last20_ht_gf": avg(hh[:20], 3), "home_last20_ht_ga": avg(hh[:20], 4),
        "home_venue_gf": avg(hv, 1), "home_venue_ga": avg(hv, 2),
        "home_venue_ht_gf": avg(hv, 3), "home_venue_ht_ga": avg(hv, 4),
        "away_last5_gf": avg(ah[:5], 1), "away_last5_ga": avg(ah[:5], 2),
        "away_last20_gf": avg(ah[:20], 1), "away_last20_ga": avg(ah[:20], 2),
        "away_last5_ht_gf": avg(ah[:5], 3), "away_last5_ht_ga": avg(ah[:5], 4),
        "away_last20_ht_gf": avg(ah[:20], 3), "away_last20_ht_ga": avg(ah[:20], 4),
        "away_venue_gf": avg(av, 1), "away_venue_ga": avg(av, 2),
        "away_venue_ht_gf": avg(av, 3), "away_venue_ht_ga": avg(av, 4),
    }
    for code in LEAGUES:
        features["league_" + code] = 1 if league == code else 0
    history_counts = {"home_all": len(hh), "away_all": len(ah), "home_venue": len(hv), "away_venue": len(av)}
    return features, match_date, history_counts


def validate_features(payload):
    raw = payload.get("features")
    if isinstance(raw, list):
        if len(raw) != len(FEATURES):
            raise ValueError(f"Expected {len(FEATURES)} feature values.")
        values = raw
    elif isinstance(raw, dict):
        missing = [key for key in FEATURES if key not in raw]
        extra = [key for key in raw if key not in FEATURES]
        if missing or extra:
            raise ValueError("Feature keys mismatch. Missing: " + ", ".join(missing)
                             + "; unexpected: " + ", ".join(extra))
        values = [raw[key] for key in FEATURES]
    else:
        raise ValueError("'features' must be an object or a 29-value array.")
    clean = []
    for key, value in zip(FEATURES, values):
        if isinstance(value, bool):
            raise ValueError(f"{key} must be numeric.")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be numeric.")
        if not math.isfinite(number):
            raise ValueError(f"{key} must be finite.")
        clean.append(number)
    return clean


def probabilities(model, row):
    return predict_proba(model, row)


class handler(BaseHTTPRequestHandler):
    def _send(self, status, data):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self._send(200, {"ok": True})

    def do_GET(self):
        # Vercel may normalize the path before invoking a legacy Python handler.
        # This file is already mounted only at /api/predict, so do not reject
        # requests based on self.path.
        try:
            rows = load_matches()
            self._send(200, {
                "ok": True, "service": "Shahmar HT Prediction API",
                "models": {"W8_MAIN": W8_PATH.is_file(), "W7_BACKUP": W7_PATH.is_file()},
                "feature_count": len(FEATURES), "class_order": CLASS_ORDER,
                "dataset_rows": len(rows),
                "dataset_as_of": max(m["match_date"] for m in rows),
                "teams": sorted({m["home_team"].strip() for m in rows} | {m["away_team"].strip() for m in rows})
            })
        except Exception as exc:
            self._send(500, {"ok": False, "error": str(exc)})

    def do_POST(self):
        # This function is mounted only at /api/predict by Vercel.
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 100_000:
                raise ValueError("Invalid request size.")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Body must be a JSON object.")
            if "match" in payload:
                features, match_date, history_counts = build_features(payload["match"])
                row = validate_features({"features": features})
            else:
                features = None
                match_date = None
                history_counts = None
                row = validate_features(payload)

            result = {
                "ok": True, "model_used": None, "primary": None,
                "backup": None, "feature_count": len(FEATURES),
                "features": features, "match_date": match_date, "history_counts": history_counts
            }
            w8_error = None
            try:
                result["primary"] = probabilities(load_model("W8_MAIN", W8_PATH), row)
                result["model_used"] = "W8_MAIN"
            except Exception as exc:
                w8_error = str(exc)
            try:
                result["backup"] = probabilities(load_model("W7_BACKUP", W7_PATH), row)
                if result["model_used"] is None:
                    result["model_used"] = "W7_BACKUP"
            except Exception as exc:
                if result["model_used"] is None:
                    raise RuntimeError("Both models failed. W8: " + str(w8_error) + "; W7: " + str(exc))
            used = result["primary"] or result["backup"]
            result["prediction"] = max(used, key=used.get)
            if features and used and match_date:
                from api.htft_model import predict_htft
                match_data = payload["match"]
                result["htft"] = predict_htft(
                    str(match_data["home_team"]).strip(),
                    str(match_data["away_team"]).strip(),
                    match_date,
                    used
                )
            result["dataset_as_of"] = max(m["match_date"] for m in load_matches()) if features else None
            self._send(200, result)
        except ValueError as exc:
            self._send(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self._send(500, {"ok": False, "error": "Prediction service error: " + str(exc)})

    def log_message(self, format, *args):
        return
