from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "flood_model.joblib"


@lru_cache(maxsize=1)
def load_artifact() -> Dict[str, Any]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model artifact not found. Run `python train_model.py` before starting the app."
        )
    return joblib.load(MODEL_PATH)


def _probability_to_risk_label(probability: float) -> str:
    if probability >= 0.75:
        return "High"
    if probability >= 0.45:
        return "Moderate"
    return "Low"


def _risk_recommendation(risk_label: str) -> str:
    if risk_label == "High":
        return "Issue evacuation guidance, stage relief teams, and notify district control rooms immediately."
    if risk_label == "Moderate":
        return "Monitor the district closely, pre-position relief supplies, and keep alert levels elevated."
    return "Continue routine monitoring and maintain normal preparedness checks."


def predict_risk(payload: Dict[str, float]) -> Dict[str, Any]:
    artifact = load_artifact()
    model = artifact["model"]
    feature_columns = artifact["feature_columns"]
    features = pd.DataFrame([payload], columns=feature_columns)

    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(features)[0][1])
    else:  # pragma: no cover - defensive fallback
        raw_prediction = float(model.predict(features)[0])
        probability = 0.9 if raw_prediction >= 1 else 0.1

    risk_label = _probability_to_risk_label(probability)
    prediction = int(probability >= 0.5)

    return {
        "prediction": prediction,
        "probability": round(probability * 100, 2),
        "risk_label": risk_label,
        "risk_message": "Flood likely" if prediction else "Flood unlikely",
        "recommendation": _risk_recommendation(risk_label),
        "best_model_name": artifact["best_model_name"],
        "best_accuracy": round(float(artifact["best_accuracy"]) * 100, 2),
        "evaluation_results": artifact["evaluation_results"],
        "summary": artifact["summary"],
    }
