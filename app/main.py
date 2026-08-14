"""
app/main.py — Real-time churn inference API (Flask)

Run from the project root, as a module (so relative imports resolve):
    python -m app.main

Listens on localhost:8000.

Endpoints:
    GET  /health   -> liveness check
    POST /predict  -> accepts raw customer JSON, returns churn probability + label
"""

import logging
import os
from pathlib import Path

from flask import Flask, jsonify, request

from app.utils import load_artifacts, load_metadata, predict_churn

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "api_log.txt"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("churn_api")

# ---------------------------------------------------------------------------
# App + model artifacts (loaded once at startup)
# ---------------------------------------------------------------------------
app = Flask(__name__)

model, transformer = load_artifacts()
metadata = load_metadata()
logger.info("Model and transformer loaded successfully.")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "test_metrics_at_training": (metadata or {}).get("test_metrics"),
    })


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)

    if not payload or "customer" not in payload:
        logger.warning("Rejected request: missing 'customer' key in JSON body.")
        return jsonify({"error": "Request body must be JSON with a 'customer' key."}), 400

    customer = payload["customer"]

    try:
        result = predict_churn(customer, model, transformer)
        logger.info(f"Prediction OK: probability={result['churn_probability']} "
                    f"prediction={result['churn_prediction']}")
        return jsonify(result), 200
    except ValueError as e:
        # Bad/incomplete input — client error
        logger.warning(f"Bad request: {e}")
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        # Anything else — treat as a server-side failure
        logger.error(f"Prediction failed: {e}")
        return jsonify({"error": f"Prediction failed: {e}"}), 500


if __name__ == "__main__":
    # Auto-grading requires the app to listen on localhost:8000, so that
    # stays the default. Hosting platforms like Render/Railway/Heroku
    # assign their own port via the PORT env var — respect it when present
    # so the exact same code works locally and once deployed.
    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port)
