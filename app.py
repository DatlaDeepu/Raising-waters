from __future__ import annotations

from typing import Dict

from flask import Flask, jsonify, render_template, request

from flood_predictor import load_artifact, predict_risk

app = Flask(__name__)
app.config["SECRET_KEY"] = "raising-waters-demo"

FIELD_DEFS = [
    {
        "name": "annual_rainfall",
        "label": "Annual Rainfall (mm)",
        "default": 1840,
        "min": 0,
        "max": 5000,
        "step": 1,
        "hint": "Total rainfall across the year.",
    },
    {
        "name": "seasonal_rainfall",
        "label": "Seasonal Rainfall (mm)",
        "default": 720,
        "min": 0,
        "max": 3500,
        "step": 1,
        "hint": "Rainfall concentrated in the active season.",
    },
    {
        "name": "rainfall_last_24h",
        "label": "Rainfall in the Last 24 Hours (mm)",
        "default": 105,
        "min": 0,
        "max": 350,
        "step": 1,
        "hint": "Recent rainfall intensity.",
    },
    {
        "name": "cloud_visibility",
        "label": "Cloud Visibility (km)",
        "default": 6.4,
        "min": 0,
        "max": 20,
        "step": 0.1,
        "hint": "Lower visibility can indicate heavy cloud cover.",
    },
    {
        "name": "humidity",
        "label": "Humidity (%)",
        "default": 78,
        "min": 0,
        "max": 100,
        "step": 1,
        "hint": "Atmospheric moisture level.",
    },
    {
        "name": "river_level",
        "label": "River Level (m)",
        "default": 4.6,
        "min": 0,
        "max": 15,
        "step": 0.1,
        "hint": "Current river or canal height.",
    },
    {
        "name": "temperature",
        "label": "Temperature (°C)",
        "default": 28.2,
        "min": 0,
        "max": 50,
        "step": 0.1,
        "hint": "Surface air temperature.",
    },
    {
        "name": "pressure",
        "label": "Pressure (hPa)",
        "default": 1006.5,
        "min": 950,
        "max": 1040,
        "step": 0.1,
        "hint": "Atmospheric pressure.",
    },
    {
        "name": "wind_speed",
        "label": "Wind Speed (km/h)",
        "default": 12.0,
        "min": 0,
        "max": 50,
        "step": 0.1,
        "hint": "Wind speed at the monitoring site.",
    },
]


def default_values() -> Dict[str, float]:
    return {field["name"]: field["default"] for field in FIELD_DEFS}


def parse_payload(form_data) -> Dict[str, float]:
    payload: Dict[str, float] = {}
    for field in FIELD_DEFS:
        raw_value = form_data.get(field["name"], field["default"])
        payload[field["name"]] = float(raw_value)
    return payload


@app.route("/", methods=["GET", "POST"])
def index():
    values = default_values()
    prediction = None
    setup_error = None
    artifact = None

    try:
        artifact = load_artifact()
    except FileNotFoundError as exc:
        setup_error = str(exc)

    if request.method == "POST" and setup_error is None:
        values = parse_payload(request.form)
        prediction = predict_risk(values)
    elif request.method == "POST" and setup_error is not None:
        values = parse_payload(request.form)

    return render_template(
        "index.html",
        field_defs=FIELD_DEFS,
        values=values,
        prediction=prediction,
        artifact=artifact,
        setup_error=setup_error,
    )


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(force=True, silent=False)
    prediction = predict_risk(parse_payload(payload))
    return jsonify(prediction)


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True)
