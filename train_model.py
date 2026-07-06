from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

FEATURE_COLUMNS = [
    "annual_rainfall",
    "seasonal_rainfall",
    "rainfall_last_24h",
    "cloud_visibility",
    "humidity",
    "river_level",
    "temperature",
    "pressure",
    "wind_speed",
]


def generate_dataset(sample_size: int = 1600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    annual_rainfall = rng.normal(1800, 420, sample_size).clip(650, 3600)
    seasonal_rainfall = (annual_rainfall * rng.uniform(0.24, 0.58, sample_size) + rng.normal(0, 115, sample_size)).clip(120, 2600)
    rainfall_last_24h = rng.normal(95, 48, sample_size).clip(0, 320)
    cloud_visibility = rng.normal(7.4, 2.1, sample_size).clip(0.5, 15)
    humidity = rng.normal(76, 11, sample_size).clip(35, 100)
    river_level = rng.normal(4.0, 1.5, sample_size).clip(0.5, 10)
    temperature = rng.normal(28, 4.2, sample_size).clip(16, 42)
    pressure = rng.normal(1008, 7.2, sample_size).clip(985, 1030)
    wind_speed = rng.normal(11, 4, sample_size).clip(0, 28)

    flood_score = (
        0.0050 * rainfall_last_24h
        + 0.0034 * seasonal_rainfall
        + 0.0012 * annual_rainfall
        + 0.72 * river_level
        + 0.030 * humidity
        - 0.82 * cloud_visibility
        - 0.020 * (pressure - 1000)
        - 0.072 * temperature
        + 0.028 * wind_speed
        + rng.normal(0, 1.25, sample_size)
    )

    flood_threshold = np.quantile(flood_score, 0.61)
    flood_event = (flood_score >= flood_threshold).astype(int)

    return pd.DataFrame(
        {
            "annual_rainfall": annual_rainfall.round(2),
            "seasonal_rainfall": seasonal_rainfall.round(2),
            "rainfall_last_24h": rainfall_last_24h.round(2),
            "cloud_visibility": cloud_visibility.round(2),
            "humidity": humidity.round(2),
            "river_level": river_level.round(2),
            "temperature": temperature.round(2),
            "pressure": pressure.round(2),
            "wind_speed": wind_speed.round(2),
            "flood_event": flood_event,
        }
    )


def build_models(seed: int = 42) -> Dict[str, object]:
    models: Dict[str, object] = {
        "Decision Tree": DecisionTreeClassifier(max_depth=7, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=180, random_state=seed, max_depth=9),
        "K-Nearest Neighbours": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=7)),
            ]
        ),
    }

    return models


def save_model_comparison(results: List[Dict[str, object]]) -> Path:
    names = [item["model"] for item in results]
    scores = [item["accuracy"] * 100 for item in results]
    colors = ["#4fd1c5" if index == int(np.argmax(scores)) else "#93c5fd" for index in range(len(scores))]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(names, scores, color=colors, width=0.62)
    plt.ylim(0, 100)
    plt.ylabel("Accuracy (%)")
    plt.title("Flood Prediction Model Comparison")
    plt.grid(axis="y", linestyle="--", alpha=0.25)

    for bar, score in zip(bars, scores):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{score:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    chart_path = ARTIFACTS_DIR / "model_comparison.png"
    plt.tight_layout()
    plt.savefig(chart_path, dpi=180)
    plt.close()
    return chart_path


def main() -> None:
    data = generate_dataset()
    features = data[FEATURE_COLUMNS]
    target = data["flood_event"]

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    models = build_models()
    results: List[Dict[str, object]] = []

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        results.append(
            {
                "model": model_name,
                "accuracy": round(float(accuracy), 4),
                "report": classification_report(y_test, predictions, output_dict=True),
                "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
            }
        )

    best_result = max(results, key=lambda item: item["accuracy"])
    best_model_name = best_result["model"]
    best_model = models[best_model_name]
    best_model.fit(features, target)

    artifact: Dict[str, Any] = {
        "model": best_model,
        "feature_columns": FEATURE_COLUMNS,
        "best_model_name": best_model_name,
        "best_accuracy": best_result["accuracy"],
        "evaluation_results": results,
        "summary": {
            "rows": int(len(data)),
            "columns": int(len(data.columns)),
            "seed": 42,
        },
    }

    model_path = ARTIFACTS_DIR / "flood_model.joblib"
    metrics_path = ARTIFACTS_DIR / "metrics.json"

    joblib.dump(artifact, model_path)
    metrics_path.write_text(json.dumps({"best_model": best_model_name, "best_accuracy": best_result["accuracy"], "results": results}, indent=2), encoding="utf-8")
    save_model_comparison(results)

    print(f"Saved model to {model_path}")
    print(f"Saved metrics to {metrics_path}")
    print(f"Best model: {best_model_name} ({best_result['accuracy'] * 100:.2f}% accuracy)")


if __name__ == "__main__":
    main()
