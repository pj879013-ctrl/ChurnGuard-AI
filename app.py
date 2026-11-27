
import json
import joblib
import pandas as pd
import streamlit as st

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Load trained model
model = joblib.load(BASE_DIR / "models" / "churn_model.pkl")

with open(BASE_DIR / "models" / "model_metrics.json") as f:
    metrics = json.load(f)

st.set_page_config(
    page_title="ChurnGuard AI",
    page_icon="📊",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
h1 {
    color: #183153;
}
div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e4e8f0;
}
</style>
""", unsafe_allow_html=True)

st.title("📊 ChurnGuard AI")
st.subheader("Customer Churn Prediction System")

st.write(
    "Analyze customer information and estimate "
    "the probability of customer churn."
)

# Sidebar
st.sidebar.title("About ChurnGuard")
st.sidebar.info(
    "An AI/ML application that predicts customer "
    "churn using machine learning."
)

st.sidebar.write("Selected model:")
st.sidebar.success(metrics["best_model"])

# Dashboard metrics
st.header("Model Performance")

best_metrics = metrics["metrics"][metrics["best_model"]]

c1, c2, c3, c4 = st.columns(4)

c1.metric("Accuracy", f"{best_metrics['accuracy']:.1%}")
c2.metric("Precision", f"{best_metrics['precision']:.1%}")
c3.metric("Recall", f"{best_metrics['recall']:.1%}")
c4.metric("ROC-AUC", f"{best_metrics['roc_auc']:.1%}")

st.divider()

# Prediction form
st.header("🔍 Customer Churn Prediction")

with st.form("customer_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Has Partner", ["Yes", "No"])
        dependents = st.selectbox("Has Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)

    with col2:
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )
        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )
        security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )
        backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

    with col3:
        protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )
        support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )
        tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )
        movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

    st.subheader("Billing Information")

    col4, col5, col6 = st.columns(3)

    with col4:
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

    with col5:
        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    with col6:
        monthly = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            max_value=200.0,
            value=70.0
        )

    total = st.number_input(
        "Total Charges",
        min_value=0.0,
        max_value=20000.0,
        value=float(monthly * tenure)
    )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )

if submitted:

    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }])

    prediction = model.predict(customer)[0]
    probability = model.predict_proba(customer)[0][1]

    st.divider()
    st.header("Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        if prediction == 1:
            st.error("⚠️ Predicted: Customer may churn")
        else:
            st.success("✅ Predicted: Customer may stay")

    with col2:
        st.metric(
            "Estimated Churn Probability",
            f"{probability:.1%}"
        )

    st.progress(float(probability))

    st.caption(
        "This is a model estimate, not a guarantee "
        "of future customer behavior."
    )
