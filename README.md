# Rising Waters

A Flask-based flood prediction project that uses weather and river-condition features to classify flood risk with machine learning.

## Project Links

- Demo link: add your live demo URL here before mentor review
- GitHub link: add your repository URL here before mentor review

## What It Does

- Trains and compares multiple classifiers: Decision Tree, Random Forest, K-Nearest Neighbours, and XGBoost when available
- Picks the best-performing model automatically
- Serves predictions through a clean Flask web app
- Surfaces model performance and scenario guidance for flood-response teams
- Generates a comparison chart and metrics summary for quick review

## Tech Stack

- Python 3.8+
- Flask
- NumPy
- pandas
- scikit-learn
- Matplotlib
- joblib
- XGBoost optional, with a fallback if it is not installed

## Folder Layout

```text
Rising waters/
  app.py
  flood_predictor.py
  train_model.py
  artifacts/
  static/
  templates/
```

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Train the model and generate artifacts:

```bash
python train_model.py
```

3. Start the Flask app:

```bash
python app.py
```

4. Open the local site in your browser:

```text
http://127.0.0.1:5000
```

## Input Features

- Annual rainfall
- Seasonal rainfall
- Rainfall in the last 24 hours
- Cloud visibility
- Humidity
- River level
- Temperature
- Pressure
- Wind speed

## Notes

- The training script uses a synthetic starter dataset so the project works immediately in a clean workspace.
- Replace the generated dataset with a real historical flood dataset when you are ready for final evaluation or deployment.
- The app is structured to be easy to deploy on IBM Cloud or any Flask-friendly hosting platform.

## Review Readiness

Before sharing with your mentor, update the demo and GitHub links at the top of this file so the project can be reviewed end-to-end.
