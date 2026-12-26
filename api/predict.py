import json
import math
from pathlib import Path
from http.server import BaseHTTPRequestHandler

import numpy as np
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[1]
META_PATH = ROOT / "metadata.json"
W8_PATH = ROOT / "W8_MAIN.cbm"
W7_PATH = ROOT / "W7_BACKUP.cbm"

with META_PATH.open("r", encoding="utf-8") as f:
    META = json.load(f)

FEATURES = META["feature_columns"]
CLASS_ORDER = [str(x) for x in META["class_order"]]
_MODELS = {}


def load_model(name, path):
    if name not in _MODELS:
        model = CatBoostClassifier()
        model.load_model(str(path))
        model_features = list(model.feature_names_ or [])
        if model_features and model_features != FEATURES:
            raise RuntimeError(f"{name} feature order does not match metadata")
        model_classes = [str(x) for x in model.classes_]
        if model_classes != CLASS_ORDER:
            raise RuntimeError(f"{name} class order does not match metadata")
        _MODELS[name] = model
    return _MODELS[name]


def validate_features(payload):
    if not isinstance(payload, dict):
        raise ValueError("Body must be a JSON object with a 'features' object.")
    raw = payload.get("features")
    if isinstance(raw, list):
        if len(raw) != len(FEATURES):
            raise ValueError(f"Expected {len(FEATURES)} feature values.")
        values = raw
    elif isinstance(raw, dict):
        missing = [key for key in FEATURES if key not in raw]
        extra = [key for key in raw if key not in FEATURES]
        if missing or extra:
            raise ValueError(
                "Feature keys mismatch. Missing: "
                + ", ".join(missing)
                + "; unexpected: "
                + ", ".join(extra)
            )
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
    return np.asarray([clean], dtype=float)


def probabilities(model, row):
    values = model.predict_proba(row)[0]
    return {label: round(float(values[i]), 6) for i, label in enumerate(CLASS_ORDER)}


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
        if self.path.rstrip("/") not in ("/api/predict", ""):
            self._send(404, {"ok": False, "error": "Not found"})
            return
        self._send(200, {
            "ok": True,
            "service": "Shahmar HT Prediction API",
            "models": {
                "W8_MAIN": W8_PATH.is_file(),
                "W7_BACKUP": W7_PATH.is_file()
            },
            "feature_count": len(FEATURES),
            "class_order": CLASS_ORDER
        })

    def do_POST(self):
        if self.path.rstrip("/") != "/api/predict":
            self._send(404, {"ok": False, "error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 100_000:
                raise ValueError("Invalid request size.")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            row = validate_features(payload)

            result = {
                "ok": True,
                "model_used": None,
                "primary": None,
                "backup": None,
                "feature_count": len(FEATURES)
            }
            w8_error = None
            try:
                w8 = load_model("W8_MAIN", W8_PATH)
                result["primary"] = probabilities(w8, row)
                result["model_used"] = "W8_MAIN"
            except Exception as exc:
                w8_error = str(exc)

            try:
                w7 = load_model("W7_BACKUP", W7_PATH)
                result["backup"] = probabilities(w7, row)
                if result["model_used"] is None:
                    result["model_used"] = "W7_BACKUP"
            except Exception as exc:
                if result["model_used"] is None:
                    raise RuntimeError(
                        "Both models failed. W8: "
                        + str(w8_error)
                        + "; W7: "
                        + str(exc)
                    )

            result["prediction"] = max(
                result["primary"] or result["backup"],
                key=(result["primary"] or result["backup"]).get
            )
            self._send(200, result)
        except ValueError as exc:
            self._send(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self._send(500, {"ok": False, "error": "Prediction service error: " + str(exc)})

    def log_message(self, format, *args):
        return
