# Customer Churn API & Frontend

## Overview

This application predicts customer churn using a trained Random Forest classifier and a scikit-learn preprocessing pipeline (`SimpleImputer` + `OneHotEncoder`). It provides:

- **Real-time REST API ([app/main.py](app/main.py))**: A Flask service exposing `GET /health` for liveness and training metrics, and `POST /predict` to return churn probability and a `Yes`/`No` prediction for a single customer.
- **Interactive Web UI ([frontend.py](frontend.py))**: A Streamlit frontend where users can enter customer profile, service, and billing details to get live predictions from the Flask API.
- **Batch Scoring ([batch.py](batch.py))**: A CLI script that scores a CSV of customers against `/predict`, writes results to `scored_customers.csv`, and logs summary statistics.

## Workflow

```mermaid
flowchart LR
    data["gold_churn_data.csv"] --> train["train_model.py"]
    train --> artifacts["transformer.pkl & model.pkl"]
    artifacts --> api["Flask API (app/main.py)"]

    ui["Streamlit UI (frontend.py)"] -- "POST /predict" --> api
    batch["Batch Script (batch.py)"] -- "POST /predict" --> api

    api -- "JSON prediction" --> ui
    api -- "JSON prediction" --> batch
    batch --> out["scored_customers.csv"]
```

## Project structure

```
customer-churn-api/
│
├── app/
│   ├── __init__.py          # empty, makes 'app' a module
│   ├── main.py              # Flask application (run via `python -m app.main`)
│   ├── model.pkl            # trained churn model
│   ├── model_metadata.json  # training feature lists and test metrics
│   ├── transformer.pkl      # preprocessing pipeline (ColumnTransformer)
│   └── utils.py             # JSON -> DataFrame + prediction helpers
│
├── test_data/
│   ├── sample_input.json    # JSON input for /predict
│   └── all_customers.csv    # CSV input for batch scoring
│
├── frontend.py              # Streamlit UI (run via `streamlit run frontend.py`)
├── batch.py                 # batch scoring script
├── train_model.py           # trains the model + pipeline, writes app/model.pkl & transformer.pkl
├── requirements.txt
├── Procfile                 # Render/Heroku process definition
├── render.yaml              # Render Blueprint configuration
├── runtime.txt              # Python runtime version
├── README.md
└── .gitignore
```

## Setup

```bash
pip install -r requirements.txt
```

`app/model.pkl` and `app/transformer.pkl` are already trained and included.
To retrain from scratch (needs `gold_churn_data.csv` in the project root):

```bash
python train_model.py
```

## 1. Run the API

From the project root:

```bash
python -m app.main
```

The server listens on `localhost:8000`.

- `GET /health` — liveness check, returns training-time test metrics
- `POST /predict` — accepts raw customer JSON and returns a churn prediction

Example:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @test_data/sample_input.json
```

Response:

```json
{
  "churn_probability": 0.7256,
  "churn_prediction": "Yes"
}
```

Internally, `/predict` converts the incoming `customer` object into a
single-row DataFrame, applies `transformer.pkl` (the same
`SimpleImputer` + `OneHotEncoder` pipeline fit during training), and
passes the transformed array to `model.pkl`.

## 2. Run the Streamlit frontend

With the Flask API running in another terminal (or pointing to a deployed API URL):

```bash
streamlit run frontend.py
```

The UI opens at `http://localhost:8501`. You can configure the backend URL via
the **Flask API URL** field in the sidebar or the `CHURN_API_URL` environment
variable (defaults to `http://localhost:8000`).

## 3. Run batch scoring

With the API running in another terminal:

```bash
python batch.py --input test_data/all_customers.csv
```

This sends each row in the input CSV to `/predict`, writes
`scored_customers.csv` (customerID, churn_probability, churn_prediction,
status), and logs total requests, failures, and the average predicted
churn probability to `logs/batch_log.txt`.

**Verified:** running this against `test_data/all_customers.csv` (100
customers) scored 100/100 successfully with 0 failures; average predicted
churn probability was 0.393.

## Model performance (held-out test set)

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 0.754  |
| Precision | 0.526  |
| Recall    | 0.773  |
| F1 Score  | 0.626  |
