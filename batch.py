"""
batch.py — Batch scoring script

Reads a CSV of customers, sends each row as JSON to the running
/predict endpoint (http://localhost:8000/predict), collects the
responses, and writes scored_customers.csv. Logs total requests,
failures, and the average predicted churn probability to
logs/batch_log.txt.

Usage:
    python batch.py --input test_data/all_customers.csv
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import requests

THIS_DIR = Path(__file__).resolve().parent
LOG_DIR = THIS_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

API_URL = "http://localhost:8000/predict"
OUTPUT_PATH = THIS_DIR / "scored_customers.csv"

# Columns that belong in the request payload sent to /predict. Everything
# else in the input CSV (customerID, Churn, any stray index column) is
# metadata, not a model feature, and is dropped before the request but
# customerID is kept alongside the result in the output file.
FEATURE_FIELDS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "tenure_years", "spend_per_month",
]

# ---------------------------------------------------------------------------
# Logging — per assignment spec: total requests, failures, average probability
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "batch_log.txt"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("batch_scoring")


def row_to_payload(row: pd.Series) -> dict:
    customer = {}
    for field in FEATURE_FIELDS:
        value = row[field]
        # Make values JSON-serializable (numpy int64/float64 -> native types)
        if pd.isna(value):
            value = None
        elif hasattr(value, "item"):
            value = value.item()
        customer[field] = value
    return {"customer": customer}


def run_batch(input_path: Path, api_url: str = API_URL, output_path: Path = OUTPUT_PATH):
    df = pd.read_csv(input_path)

    missing = [c for c in FEATURE_FIELDS if c not in df.columns]
    if missing:
        logger.error(f"Input file is missing required columns: {missing}")
        sys.exit(1)

    has_customer_id = "customerID" in df.columns

    total_requests = 0
    failures = 0
    probabilities = []
    results = []

    for idx, row in df.iterrows():
        total_requests += 1
        customer_id = row["customerID"] if has_customer_id else f"row_{idx}"
        payload = row_to_payload(row)

        try:
            resp = requests.post(api_url, json=payload, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                probabilities.append(data["churn_probability"])
                results.append({
                    "customerID": customer_id,
                    "churn_probability": data["churn_probability"],
                    "churn_prediction": data["churn_prediction"],
                    "status": "success",
                })
                logger.info(f"[{idx + 1}/{len(df)}] {customer_id}: "
                            f"probability={data['churn_probability']} "
                            f"prediction={data['churn_prediction']}")
            else:
                failures += 1
                error_detail = resp.text[:200]
                results.append({
                    "customerID": customer_id,
                    "churn_probability": None,
                    "churn_prediction": None,
                    "status": f"failed (HTTP {resp.status_code})",
                })
                logger.error(f"[{idx + 1}/{len(df)}] {customer_id}: "
                             f"HTTP {resp.status_code} - {error_detail}")

        except requests.exceptions.RequestException as e:
            failures += 1
            results.append({
                "customerID": customer_id,
                "churn_probability": None,
                "churn_prediction": None,
                "status": f"failed (exception: {e})",
            })
            logger.error(f"[{idx + 1}/{len(df)}] {customer_id}: request exception - {e}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_path, index=False)

    avg_probability = round(sum(probabilities) / len(probabilities), 4) if probabilities else None

    logger.info("=" * 60)
    logger.info("BATCH SCORING SUMMARY")
    logger.info(f"Total requests:        {total_requests}")
    logger.info(f"Successful:            {total_requests - failures}")
    logger.info(f"Failures:              {failures}")
    logger.info(f"Average churn probability: {avg_probability}")
    logger.info(f"Output written to:     {output_path}")
    logger.info("=" * 60)

    print(f"Done. {total_requests - failures}/{total_requests} scored successfully "
          f"({failures} failures). Average churn probability: {avg_probability}. "
          f"Results written to {output_path}")

    return {
        "total_requests": total_requests,
        "failures": failures,
        "average_probability": avg_probability,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Batch-score customers via the churn /predict API")
    parser.add_argument("--input", required=True, type=Path, help="Path to input customers CSV")
    parser.add_argument("--api-url", default=API_URL, help="URL of the /predict endpoint")
    parser.add_argument("--output", default=OUTPUT_PATH, type=Path, help="Path to write scored_customers.csv")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_batch(args.input, args.api_url, args.output)
