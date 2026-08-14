"""
train_model.py — Trains the churn model and saves the artifacts the Flask
API expects: app/model.pkl and app/transformer.pkl.

Follows the preprocessing steps given in the assignment instructions
exactly (drop customerID, coerce TotalCharges to numeric, map Churn to
0/1, impute + one-hot encode via a ColumnTransformer), then fits a
RandomForestClassifier on the transformed features.

Run once (and again any time the model is retrained):
    python train_model.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

THIS_DIR = Path(__file__).resolve().parent
DATA_PATH = THIS_DIR / "gold_churn_data.csv"
APP_DIR = THIS_DIR / "app"

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)

# The gold CSV carries a stray pandas index column from a previous export —
# drop it, it isn't a real feature and isn't part of the /predict JSON schema.
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

# ---------------------------------------------------------------------------
# Creating X and y  (per assignment instructions)
# ---------------------------------------------------------------------------
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Step 1: Drop the 'customerID' column
X = X.drop(columns=["customerID"])

# Step 2: Convert 'TotalCharges' to numeric (handles spaces or non-numeric values)
X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")

# Step 3: Convert target column 'y' to binary values
y = y.map({"Yes": 1, "No": 0})

# Step 4: Identify column types
categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

print(f"Numerical columns   ({len(numerical_cols)}): {numerical_cols}")
print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")

# Step 5: Define preprocessing pipeline (no model yet)
# NOTE: modern scikit-learn renamed OneHotEncoder's `sparse` kwarg to
# `sparse_output`; using that here so this runs on current sklearn while
# producing the same dense-array behavior the assignment code describes.
preprocessor = ColumnTransformer(transformers=[
    ("num", SimpleImputer(strategy="mean"), numerical_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
])

# Step 6: Split BEFORE fitting the preprocessor, so no test-set information
# leaks into the imputer means / encoder categories.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train_cleaned = preprocessor.fit_transform(X_train)
X_test_cleaned = preprocessor.transform(X_test)

# ---------------------------------------------------------------------------
# Train the model
# ---------------------------------------------------------------------------
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    random_state=42,
    class_weight="balanced",
)
model.fit(X_train_cleaned, y_train)

y_pred = model.predict(X_test_cleaned)
metrics = {
    "accuracy": round(accuracy_score(y_test, y_pred), 4),
    "precision": round(precision_score(y_test, y_pred), 4),
    "recall": round(recall_score(y_test, y_pred), 4),
    "f1_score": round(f1_score(y_test, y_pred), 4),
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
}
print("Test metrics:", json.dumps(metrics, indent=2))

# ---------------------------------------------------------------------------
# Save artifacts — app/model.pkl and app/transformer.pkl, as required by
# the submission structure
# ---------------------------------------------------------------------------
APP_DIR.mkdir(exist_ok=True)
joblib.dump(model, APP_DIR / "model.pkl")
joblib.dump(preprocessor, APP_DIR / "transformer.pkl")

with open(APP_DIR / "model_metadata.json", "w") as f:
    json.dump({
        "numerical_cols": numerical_cols,
        "categorical_cols": categorical_cols,
        "feature_order": numerical_cols + categorical_cols,
        "test_metrics": metrics,
    }, f, indent=2)

print(f"Saved model to        {APP_DIR / 'model.pkl'}")
print(f"Saved transformer to  {APP_DIR / 'transformer.pkl'}")
