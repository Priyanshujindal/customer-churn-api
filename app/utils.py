"""
utils.py — Helper functions shared by the Flask API (app/main.py).

Handles loading the trained model + preprocessing pipeline once, converting
a raw customer JSON payload into the single-row DataFrame the pipeline
expects, and running a prediction end to end.
"""

import json
from pathlib import Path

import joblib
import pandas as pd

APP_DIR = Path(__file__).resolve().parent

MODEL_PATH = APP_DIR / "model.pkl"
TRANSFORMER_PATH = APP_DIR / "transformer.pkl"
METADATA_PATH = APP_DIR / "model_metadata.json"

# Fields the /predict endpoint expects inside the "customer" object. This is
# X's column set after training-time drops (customerID, Churn, and the
# stray index column removed) — i.e. exactly what transformer.pkl was fit on.
REQUIRED_FIELDS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "tenure_years", "spend_per_month",
]


def load_artifacts():
    """Load the trained model and preprocessing pipeline from disk."""
    if not MODEL_PATH.exists() or not TRANSFORMER_PATH.exists():
        raise FileNotFoundError(
            "model.pkl / transformer.pkl not found in app/. "
            "Run `python train_model.py` from the project root first."
        )
    model = joblib.load(MODEL_PATH)
    transformer = joblib.load(TRANSFORMER_PATH)
    return model, transformer


def load_metadata():
    if METADATA_PATH.exists():
        with open(METADATA_PATH) as f:
            return json.load(f)
    return None


def customer_json_to_dataframe(customer: dict) -> pd.DataFrame:
    """Convert the raw customer JSON dict into a single-row DataFrame with
    the same columns (and dtypes-friendly values) the pipeline was fit on."""
    missing = [f for f in REQUIRED_FIELDS if f not in customer]
    if missing:
        raise ValueError(f"Missing required field(s) in customer payload: {missing}")

    row = {field: customer[field] for field in REQUIRED_FIELDS}
    df = pd.DataFrame([row])

    # Same coercion the training pipeline applies, so a string like " " or
    # a stray non-numeric value doesn't crash inference.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    return df


def predict_churn(customer: dict, model, transformer) -> dict:
    """Run the full preprocess -> predict flow for one customer and return
    the churn probability and label."""
    df = customer_json_to_dataframe(customer)
    X_transformed = transformer.transform(df)

    probability = float(model.predict_proba(X_transformed)[0, 1])
    prediction = "Yes" if probability >= 0.5 else "No"

    return {
        "churn_probability": round(probability, 4),
        "churn_prediction": prediction,
    }
