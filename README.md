# ChurnGuard AI – Customer Churn Prediction

An AI-powered Customer Churn Prediction application built using Python, Machine Learning, Pandas, Scikit-learn, and Streamlit.

## 🚀 Live Demo

**Try the application:** [Open ChurnGuard AI](https://churnguard-ai-k3jxdezgnep7earvd2g9ty.streamlit.app/)

## 📌 Project Overview

ChurnGuard AI predicts whether a telecom customer is likely to leave a service. It uses machine learning classification models to estimate customer churn probability and classify customers into risk categories.

The application provides an interactive dashboard for exploring customer data, analyzing churn patterns, and making predictions.

## ✨ Key Features

- Interactive customer churn dashboard
- Customer churn prediction
- Low, Medium, and High risk classification
- Customer profile indicators
- Churn analytics and visualizations
- Prediction history with CSV download
- Model performance reports
- Global feature importance using permutation importance
- Settings and dataset information

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data processing |
| NumPy | Numerical computing |
| Scikit-learn | Machine Learning |
| Streamlit | Web application |
| Matplotlib | Data visualization |
| Joblib | Model serialization |

## 🤖 Machine Learning Models

Two classification models were trained and compared:

1. Logistic Regression
2. Random Forest Classifier

Logistic Regression was selected based on its higher churn-class F1 score.

## 📊 Model Performance

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 73.81% | 76.37% |
| Precision | 50.43% | 54.85% |
| Recall | 78.34% | 62.03% |
| F1 Score | 61.36% | 58.22% |
| ROC-AUC | 84.13% | 82.25% |

**Selected Model:** Logistic Regression

The model was selected based on churn-class F1 score, rather than accuracy alone.

## 📂 Project Structure

```text
Customer_Churn_Prediction/
│
├── data/
│   └── Telco-Customer-Churn.csv
│
├── models/
│   ├── churn_model.pkl
│   └── model_metrics.json
│
├── app.py
├── app_v2.py
├── train_model.py
├── test_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/pj879013-ctrl/ChurnGuard-AI.git
```

### 2. Open the project folder

```bash
cd ChurnGuard-AI
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
python -m streamlit run app_v2.py
```

Open the local URL displayed in your terminal.

## 📈 Risk Classification

The application uses the following probability thresholds:

- **Low Risk:** Below 30%
- **Medium Risk:** 30% to 69%
- **High Risk:** 70% and above

These are application-defined risk categories, not guaranteed predictions of customer behavior.

## 🔍 Model Explainability

The Reports section includes global permutation feature importance to show which features most influence model performance.

This provides a global view of model behavior, not an explanation of every individual prediction.

## ⚠️ Limitations

- The model is trained on the IBM Telco Customer Churn dataset.
- Predictions are estimates, not guarantees.
- Model performance may vary on real-world customer data.
- Feature importance does not establish causation.
- Further validation is required before using predictions for business decisions.

## 👩‍💻 Author

**Pratiksha Jadhav**

GitHub: [pj879013-ctrl](https://github.com/pj879013-ctrl)

## ⭐ Support

If you find this project useful, consider giving the repository a star on GitHub.

---

*ChurnGuard AI – Turning Customer Data into Actionable Insights.*
