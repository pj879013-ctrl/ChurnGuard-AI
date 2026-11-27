import json
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.inspection import permutation_importance

# ---------------------------------------------------------
# ChurnGuard AI - Customer Churn Prediction Dashboard
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"
HISTORY_PATH = BASE_DIR / "models" / "prediction_history.csv"

st.set_page_config(
    page_title="ChurnGuard | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------- DESIGN -------------------------
st.markdown(
    """
    <style>
    :root {
        --navy: #182c59;
        --blue: #6479d7;
        --pale: #eef2ff;
        --ink: #1f2b46;
    }
    .stApp {
        background: #f2f4fb;
        color: var(--ink);
    }
    .block-container {
        padding-top: 1.15rem;
        padding-bottom: 2.5rem;
        max-width: 1500px;
    }
    [data-testid="stSidebar"] {
        background: #aebefa;
        border-right: 1px solid #9baeea;
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.2rem;
    }
    [data-testid="stSidebar"] * {
        color: #17264b;
    }
    .brand-small {
        font-size: 1.25rem;
        font-weight: 800;
        color: #17264b;
        padding: .5rem .35rem 1.3rem;
    }
    .page-heading {
        color: #1d2d53;
        font-size: 1.75rem;
        font-weight: 800;
        margin: .2rem 0 .15rem;
    }
    .page-subtitle {
        color: #687795;
        margin-bottom: 1.1rem;
        font-size: .92rem;
    }
    div[data-testid="stMetric"] {
        background: #fff;
        border: 1px solid #e5e9f4;
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 3px 12px rgba(35,54,100,.07);
        min-height: 112px;
    }
    div[data-testid="stMetric"] label {
        color: #65728c;
        font-size: .86rem;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #1c2d53;
        font-size: 1.75rem;
        font-weight: 750;
    }
    .panel-title {
        color: #263657;
        font-size: 1.02rem;
        font-weight: 750;
        margin-bottom: .45rem;
    }
    div.stButton > button,
    div.stFormSubmitButton > button {
        background: #6479d7;
        color: white;
        border: 0;
        border-radius: 9px;
        font-weight: 650;
    }
    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background: #4f63bd;
        color: white;
    }
    div[data-testid="stRadio"] label {
        font-weight: 650;
    }
    .note {
        background: #e9efff;
        border-left: 4px solid #6479d7;
        border-radius: 8px;
        padding: 11px 14px;
        color: #34466e;
        font-size: .9rem;
    }
    footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------- LOAD DATA -------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    data.columns = data.columns.str.strip()
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data["MonthlyCharges"] = pd.to_numeric(data["MonthlyCharges"], errors="coerce")
    data["Churn"] = data["Churn"].astype(str).str.strip()
    return data


@st.cache_data
def load_metrics():
    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def get_history():
    if HISTORY_PATH.exists():
        try:
            return pd.read_csv(HISTORY_PATH)
        except (pd.errors.EmptyDataError, OSError):
            return pd.DataFrame()
    return pd.DataFrame()


def save_prediction(record):
    previous = get_history()
    updated = pd.concat([previous, pd.DataFrame([record])], ignore_index=True)
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    updated.to_csv(HISTORY_PATH, index=False)


def chart_style(ax):
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#e4e8f1")
    ax.spines["bottom"].set_color("#e4e8f1")
    ax.grid(axis="y", color="#e9edf5", linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#697792", labelsize=9)


def churn_probability_for_positive_class(trained_model, customer):
    probabilities = trained_model.predict_proba(customer)[0]
    classes = list(trained_model.classes_)
    positive_index = classes.index(1) if 1 in classes else classes.index("Yes")
    return float(probabilities[positive_index])



@st.cache_data(show_spinner=False)
def calculate_global_feature_importance():
    # A reproducible sample keeps the analysis reasonably quick.
    sample_size = min(500, len(df))
    sample = df.sample(n=sample_size, random_state=42).copy()

    target = sample["Churn"].map({"No": 0, "Yes": 1})
    features = sample.drop(columns=["Churn", "customerID"])

    result = permutation_importance(
        model,
        features,
        target,
        scoring="f1",
        n_repeats=3,
        random_state=42,
        n_jobs=-1,
    )

    importance = pd.DataFrame({
        "Feature": features.columns,
        "Importance": result.importances_mean,
    })
    return importance.sort_values("Importance", ascending=False)


# Check that all required files are present before loading.
required_paths = [DATA_PATH, MODEL_PATH, METRICS_PATH]
missing_files = [
    str(path.relative_to(BASE_DIR))
    for path in required_paths
    if not path.exists()
]
if missing_files:
    st.error("Required project files are missing: " + ", ".join(missing_files))
    st.info(
        "Check the data/ and models/ folders. "
        "Run train_model.py to generate the model and metrics files."
    )
    st.stop()

model = load_model()
df = load_data()
metrics_data = load_metrics()

best_name = metrics_data.get("best_model", "Trained model")
all_metrics = metrics_data.get("metrics", {})
best_metrics = all_metrics.get(best_name, {})

total_customers = len(df)
churned_customers = int((df["Churn"] == "Yes").sum())
active_customers = int((df["Churn"] == "No").sum())
churn_rate = (
    churned_customers / total_customers * 100 if total_customers else 0
)
active_rate = (
    active_customers / total_customers * 100 if total_customers else 0
)
average_tenure = float(df["tenure"].mean())


# ------------------------- NAVIGATION -------------------------
with st.sidebar:
    st.markdown(
        '<div class="brand-small">◈ ChurnGuard AI</div>',
        unsafe_allow_html=True,
    )
    st.caption("CUSTOMER INTELLIGENCE")
    page = st.radio(
        "Navigation",
        ["Dashboard", "Analytics", "Predict", "History", "Reports", "Settings"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("MODEL STATUS")
    st.success("Trained model loaded")
    st.caption(f"Selected: {best_name}")


# Top search/header strip
header_left, header_right = st.columns([5, 1])
with header_left:
    search_text = st.text_input(
        "Search dashboard",
        placeholder="⌕  Search customer insights, analytics...",
        label_visibility="collapsed",
    )
with header_right:
    st.markdown(
        '<div style="text-align:right;padding:.45rem .4rem;'
        'color:#56678e;font-weight:700;">● ANALYST</div>',
        unsafe_allow_html=True,
    )

st.markdown(
    f'<div class="page-heading">{page}</div>'
    '<div class="page-subtitle">'
    'Monitor customer retention and understand churn patterns.'
    '</div>',
    unsafe_allow_html=True,
)


# ------------------------- DASHBOARD -------------------------
if page == "Dashboard":
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Total Customers", f"{total_customers:,}")
    metric2.metric(
        "Active Customers",
        f"{active_customers:,}",
        f"{active_rate:.1f}% of dataset",
    )
    metric3.metric(
        "Churn Rate",
        f"{churn_rate:.1f}%",
        f"{churned_customers:,} churned customers",
    )

    st.write("")
    chart_left, chart_right = st.columns(2)

    with chart_left:
        st.markdown(
            '<div class="panel-title">Customer tenure profile</div>',
            unsafe_allow_html=True,
        )
        tenure_bins = pd.cut(
            df["tenure"],
            bins=[-1, 12, 24, 36, 48, 60, 72],
            labels=["0–12", "13–24", "25–36", "37–48", "49–60", "61–72"],
        )
        tenure_counts = tenure_bins.value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(6.2, 3.25))
        ax.plot(
            tenure_counts.index.astype(str),
            tenure_counts.values,
            color="#6479d7",
            linewidth=2.8,
            marker="o",
            markersize=5,
        )
        ax.fill_between(
            range(len(tenure_counts)),
            tenure_counts.values,
            color="#9baaf0",
            alpha=.22,
        )
        ax.set_ylabel("Customers", color="#697792")
        chart_style(ax)
        fig.patch.set_facecolor("white")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with chart_right:
        st.markdown(
            '<div class="panel-title">Churn rate by contract</div>',
            unsafe_allow_html=True,
        )
        contract_rate = (
            df.groupby("Contract")["Churn"]
            .apply(lambda values: (values == "Yes").mean() * 100)
            .sort_values(ascending=False)
        )
        fig, ax = plt.subplots(figsize=(6.2, 3.25))
        palette = ["#6479d7", "#8799e8", "#aab7f2"]
        bars = ax.bar(
            contract_rate.index,
            contract_rate.values,
            color=palette[:len(contract_rate)],
            width=.58,
        )
        ax.set_ylabel("Churn rate (%)", color="#697792")
        chart_style(ax)
        for bar, value in zip(bars, contract_rate.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                f"{value:.1f}%",
                ha="center",
                fontsize=9,
                color="#445477",
            )
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    lower_left, lower_right = st.columns(2)
    with lower_left:
        st.markdown(
            '<div class="panel-title">Average monthly charges</div>',
            unsafe_allow_html=True,
        )
        monthly_summary = (
            df.groupby("Churn")["MonthlyCharges"].mean().reindex(["No", "Yes"])
        )
        fig, ax = plt.subplots(figsize=(6.2, 2.8))
        ax.bar(
            ["Active", "Churned"],
            monthly_summary.values,
            color=["#9eafef", "#6479d7"],
            width=.55,
        )
        ax.set_ylabel("Monthly charges ($)")
        chart_style(ax)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with lower_right:
        st.markdown(
            '<div class="panel-title">Model performance snapshot</div>',
            unsafe_allow_html=True,
        )
        score1, score2 = st.columns(2)
        score1.metric("ROC-AUC", f"{best_metrics.get('roc_auc', 0):.1%}")
        score2.metric("Churn F1-score", f"{best_metrics.get('f1_score', 0):.1%}")
        st.caption(
            f"Selected model: {best_name}. Scores are from the held-out test split."
        )
        st.caption(f"Average customer tenure: {average_tenure:.1f} months.")

    st.markdown(
        '<div class="note">Dataset-based snapshot: this sample contains '
        'historical customer records. It does not include a month-by-month '
        'revenue or signup timeline, so the charts use available customer '
        'and billing fields rather than inventing time-series values.</div>',
        unsafe_allow_html=True,
    )


# ------------------------- ANALYTICS -------------------------
elif page == "Analytics":
    chart_left, chart_right = st.columns(2)

    with chart_left:
        st.markdown("#### Customer churn distribution")
        churn_counts = (
            df["Churn"].value_counts().reindex(["No", "Yes"]).fillna(0)
        )
        fig, ax = plt.subplots(figsize=(5.5, 4))
        ax.pie(
            churn_counts.values,
            labels=["Active", "Churned"],
            autopct="%1.1f%%",
            colors=["#9eafef", "#6479d7"],
            startangle=90,
            wedgeprops={"width": .42, "edgecolor": "white"},
        )
        fig.patch.set_facecolor("white")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with chart_right:
        st.markdown("#### Average tenure by churn status")
        tenure_values = (
            df.groupby("Churn")["tenure"].mean().reindex(["No", "Yes"])
        )
        fig, ax = plt.subplots(figsize=(5.5, 4))
        bars = ax.bar(
            ["Active", "Churned"],
            tenure_values.values,
            color=["#9eafef", "#6479d7"],
            width=.55,
        )
        ax.set_ylabel("Average tenure (months)")
        chart_style(ax)
        for bar, value in zip(bars, tenure_values.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + .5,
                f"{value:.1f}",
                ha="center",
                color="#445477",
            )
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("#### Churn rate by internet service")
    internet_rate = (
        df.groupby("InternetService")["Churn"]
        .apply(lambda values: (values == "Yes").mean() * 100)
    )
    fig, ax = plt.subplots(figsize=(9, 3.5))
    internet_palette = ["#6479d7", "#8799e8", "#aab7f2"]
    bars = ax.bar(
        internet_rate.index,
        internet_rate.values,
        color=internet_palette[:len(internet_rate)],
        width=.55,
    )
    ax.set_ylabel("Churn rate (%)")
    chart_style(ax)
    for bar, value in zip(bars, internet_rate.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + .5,
            f"{value:.1f}%",
            ha="center",
            color="#445477",
        )
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown("#### Monthly charges distribution")
    fig, ax = plt.subplots(figsize=(9, 3))
    for churn_label, color, display_label in [
        ("No", "#9eafef", "Active"),
        ("Yes", "#6479d7", "Churned"),
    ]:
        subset = df.loc[
            df["Churn"] == churn_label, "MonthlyCharges"
        ].dropna()
        ax.hist(
            subset,
            bins=24,
            alpha=.62,
            label=display_label,
            color=color,
        )
    ax.set_xlabel("Monthly charges ($)")
    ax.set_ylabel("Customers")
    chart_style(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ------------------------- PREDICT -------------------------
elif page == "Predict":
    st.markdown(
        "Enter a customer's details to estimate their churn probability."
    )

    with st.form("customer_prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox(
                "Senior citizen",
                [0, 1],
                format_func=lambda value: "Yes" if value else "No",
            )
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            phone = st.selectbox("Phone service", ["Yes", "No"])
            multiple = st.selectbox(
                "Multiple lines",
                ["Yes", "No", "No phone service"],
            )

        with col2:
            internet = st.selectbox(
                "Internet service", ["DSL", "Fiber optic", "No"]
            )
            security = st.selectbox(
                "Online security", ["Yes", "No", "No internet service"]
            )
            backup = st.selectbox(
                "Online backup", ["Yes", "No", "No internet service"]
            )
            protection = st.selectbox(
                "Device protection", ["Yes", "No", "No internet service"]
            )
            support = st.selectbox(
                "Tech support", ["Yes", "No", "No internet service"]
            )
            tv = st.selectbox(
                "Streaming TV", ["Yes", "No", "No internet service"]
            )
            movies = st.selectbox(
                "Streaming movies", ["Yes", "No", "No internet service"]
            )

        with col3:
            contract = st.selectbox(
                "Contract", ["Month-to-month", "One year", "Two year"]
            )
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            payment = st.selectbox(
                "Payment method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly = st.number_input(
                "Monthly charges ($)", 0.0, 200.0, 70.0, 1.0
            )
            total_charges = st.number_input(
                "Total charges ($)", 0.0, 20000.0, 840.0, 10.0
            )

        submitted = st.form_submit_button(
            "Analyze customer",
            use_container_width=True,
        )

    if submitted:
        customer = pd.DataFrame(
            [
                {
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
                    "TotalCharges": total_charges,
                }
            ]
        )

        try:
            prediction = int(model.predict(customer)[0])
            probability = churn_probability_for_positive_class(model, customer)
        except Exception as error:
            st.error(f"Prediction could not be completed: {error}")
            st.stop()

        prediction_label = "May churn" if prediction == 1 else "May stay"

        # Risk bands are presentation labels based on the model probability.
        if probability < 0.30:
            risk_level = "Low"
            risk_message = "The model estimates a relatively low churn probability."
        elif probability < 0.70:
            risk_level = "Medium"
            risk_message = "The model estimates a moderate churn probability."
        else:
            risk_level = "High"
            risk_message = "The model estimates a relatively high churn probability."

        st.markdown("#### Prediction result")
        result_col, probability_col, risk_col = st.columns(3)
        with result_col:
            if prediction == 1:
                st.warning("⚠️ Model estimate: Customer may churn")
            else:
                st.success("✅ Model estimate: Customer may stay")

        with probability_col:
            st.metric("Estimated churn probability", f"{probability:.1%}")

        with risk_col:
            st.metric("Risk category", f"{risk_level} risk")

        st.progress(probability)
        st.caption(risk_message)
        st.caption(
            "Risk bands are simple presentation thresholds, not calibrated business "
            "decisions. This estimate is not a guarantee of future behavior."
        )

        st.markdown("#### Customer profile indicators")
        st.write(
            "These are profile characteristics that are commonly associated with "
            "churn patterns in this dataset. They are descriptive indicators, "
            "not a feature-level explanation of the model's decision."
        )
        indicators = []
        if contract == "Month-to-month":
            indicators.append("Month-to-month contract")
        if tenure <= 12:
            indicators.append("Short customer tenure (12 months or less)")
        if payment == "Electronic check":
            indicators.append("Electronic check payment method")
        if monthly >= float(df["MonthlyCharges"].median()):
            indicators.append("Monthly charges at or above the dataset median")

        if indicators:
            for item in indicators:
                st.markdown(f"- {item}")
        else:
            st.write("None of the selected profile indicators were identified.")

        save_prediction(
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "prediction": prediction_label,
                "churn_probability": round(probability, 4),
                "risk_category": risk_level,
                "tenure_months": tenure,
                "monthly_charges": monthly,
                "contract": contract,
            }
        )
        st.success("Prediction saved to local history.")



# ------------------------- HISTORY -------------------------
elif page == "History":
    prediction_history = get_history()

    st.markdown("#### Saved customer predictions")
    if prediction_history.empty:
        st.info(
            "No saved predictions yet. Visit Predict to create your first record."
        )
    else:
        st.metric("Saved predictions", len(prediction_history))
        st.dataframe(
            prediction_history.iloc[::-1],
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Download prediction history (CSV)",
            prediction_history.to_csv(index=False).encode("utf-8"),
            "customer_churn_prediction_history.csv",
            "text/csv",
        )


# ------------------------- REPORTS -------------------------
elif page == "Reports":
    st.markdown("#### Model evaluation report")
    st.write(f"**Selected model:** {best_name}")

    if best_metrics:
        report = pd.DataFrame(
            [
                {
                    "Metric": metric_name.replace("_", " ").title(),
                    "Score": f"{score:.4f}",
                }
                for metric_name, score in best_metrics.items()
            ]
        )
        st.dataframe(
            report,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Detailed metrics for the selected model were not found.")

    st.markdown("#### Model comparison")
    comparison = pd.DataFrame(all_metrics).T
    if not comparison.empty:
        st.dataframe(
            comparison.style.format("{:.3f}"),
            use_container_width=True,
        )
    else:
        st.info("No model comparison data was found in model_metrics.json.")

    st.caption(
        "Evaluation scores are calculated on the held-out test split used during training."
    )

    st.markdown("#### Model explainability: influential customer features")
    st.write(
        "This analysis estimates which input features most affect the model's "
        "churn F1-score overall. It uses permutation importance on a reproducible "
        "sample of up to 500 dataset rows. It explains global model behavior, "
        "not the reason for one individual customer's prediction."
    )

    try:
        with st.spinner("Calculating feature importance (the first run may take a little while)..."):
            feature_importance = calculate_global_feature_importance()

        top_features = feature_importance.head(10).sort_values(
            "Importance", ascending=True
        )

        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.barh(
            top_features["Feature"],
            top_features["Importance"],
            color="#6479d7",
        )
        ax.set_xlabel("Mean decrease in churn F1-score after shuffling")
        ax.set_title("Top 10 globally influential features")
        chart_style(ax)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.dataframe(
            feature_importance.head(10).reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Higher positive values indicate a stronger contribution to predictive "
            "performance in this sample. Near-zero or negative values indicate little "
            "measured benefit in this run. Results can vary with the sample."
        )
    except Exception as error:
        st.error(f"Feature importance could not be calculated: {error}")
        st.info(
            "The rest of the dashboard remains available. Check that the saved model "
            "and dataset are from the same training setup."
        )

    st.markdown("#### Project information")
    st.write("**Dataset:** Telco Customer Churn")
    st.write(f"**Number of customer records:** {total_customers:,}")
    st.write("**Algorithm selected:** " + str(best_name))
    st.caption(
        "This is an educational machine-learning prototype. "
        "Predictions should not be treated as certainty about future customer behavior."
    )


# ------------------------- SETTINGS -------------------------
elif page == "Settings":
    st.markdown("#### Project information")
    st.write("**Project:** ChurnGuard AI - Customer Churn Prediction")
    st.write("**Dataset:** Telco Customer Churn")
    st.write(f"**Rows loaded:** {total_customers:,}")
    st.write("**Model file:** models/churn_model.pkl")
    st.write("**Metrics file:** models/model_metrics.json")
    st.write("**History file:** models/prediction_history.csv")

    st.markdown("#### Local prediction history")
    st.caption(
        "Clearing history removes saved prediction records from this computer. "
        "It does not delete the trained model or original dataset."
    )
    if st.button("Clear prediction history"):
        if HISTORY_PATH.exists():
            HISTORY_PATH.unlink()
            st.success("Local prediction history cleared.")
            st.rerun()
        else:
            st.info("There is no prediction history to clear.")


# ------------------------- FOOTER -------------------------
st.markdown("---")
st.caption(
    "ChurnGuard AI | Customer churn analytics prototype | "
    "Python • Scikit-learn • Streamlit"
)
