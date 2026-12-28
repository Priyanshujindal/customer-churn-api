"""
frontend.py — Simple Streamlit frontend for the Customer Churn API.

Run (with the Flask API running on localhost:8000):
    streamlit run frontend.py
"""

import os
import requests
import streamlit as st

DEFAULT_API_URL = os.environ.get("CHURN_API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
)

st.title("Customer Churn Predictor")
st.caption("Simple Streamlit UI backed by the Flask `/predict` API.")

# ---------------------------------------------------------------------------
# Sidebar: API connection & health check
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("API Settings")
    api_url = st.text_input("Flask API URL", value=DEFAULT_API_URL).rstrip("/")

    if st.button("Check API Health"):
        try:
            with st.spinner("Checking API health (Render free tier may take ~30-60s to wake up)..."):
                resp = requests.get(f"{api_url}/health", timeout=60)
            resp.raise_for_status()
            data = resp.json()
            st.success(f"API is {data.get('status', 'ok')}")
            metrics = data.get("test_metrics_at_training")
            if metrics:
                st.json(metrics)
        except requests.RequestException as exc:
            st.error(f"Could not reach API: {exc}")
            st.info("Start the backend with: `python -m app.main`")

# ---------------------------------------------------------------------------
# Customer input form
# ---------------------------------------------------------------------------
with st.form("churn_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Customer Profile")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_label = st.selectbox("Senior Citizen", ["No", "Yes"])
        senior_citizen = 1 if senior_label == "Yes" else 0
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=1, step=1)

    with col2:
        st.subheader("Services")
        phone_service = st.selectbox("Phone Service", ["No", "Yes"])
        multiple_lines = st.selectbox("Multiple Lines", ["No phone service", "No", "Yes"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    with col3:
        st.subheader("Billing & Charges")
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input(
            "Monthly Charges ($)", min_value=0.0, value=29.85, step=1.0, format="%.2f"
        )
        total_charges = st.number_input(
            "Total Charges ($)", min_value=0.0, value=29.85, step=5.0, format="%.2f"
        )

    submitted = st.form_submit_button("Predict Churn", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Prediction request & result display
# ---------------------------------------------------------------------------
if submitted:
    tenure_years = tenure / 12.0
    spend_per_month = (total_charges / tenure) if tenure > 0 else monthly_charges

    payload = {
        "customer": {
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": int(tenure),
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": float(monthly_charges),
            "TotalCharges": float(total_charges),
            "tenure_years": float(tenure_years),
            "spend_per_month": float(spend_per_month),
        }
    }

    try:
        with st.spinner("Predicting churn (if Render is waking from sleep, this may take up to ~60s)..."):
            resp = requests.post(f"{api_url}/predict", json=payload, timeout=60)
        if resp.status_code != 200:
            st.error(f"API error ({resp.status_code}): {resp.text}")
        else:
            result = resp.json()
            prob = float(result["churn_probability"])
            pred = result["churn_prediction"]

            res_col1, res_col2 = st.columns(2)
            with res_col1:
                st.metric("Churn Prediction", pred)
            with res_col2:
                st.metric("Churn Probability", f"{prob:.1%}")

            st.progress(min(max(prob, 0.0), 1.0))

            if pred == "Yes":
                st.warning("This customer is likely to churn.")
            else:
                st.success("This customer is likely to stay.")

            with st.expander("View Request & Response JSON"):
                st.json({"request": payload, "response": result})
    except requests.RequestException as exc:
        st.error(f"Failed to connect to the Flask API at {api_url}: {exc}")
        st.info("Make sure the API is running in another terminal: `python -m app.main`")
