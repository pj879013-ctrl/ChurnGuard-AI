
import pandas as pd
import joblib
import os

MODEL_PATH = "models/churn_model.pkl"
DATA_PATH = "data/Telco-Customer-Churn.csv"

print("CHECKING CHURNGUARD AI MODEL")
print("-" * 40)

# Check files
if not os.path.exists(MODEL_PATH):
    print("ERROR: Model file not found!")
    raise SystemExit

if not os.path.exists(DATA_PATH):
    print("ERROR: Dataset not found!")
    raise SystemExit

# Load model
model = joblib.load(MODEL_PATH)
print("SUCCESS: Model loaded")

# Load sample customer data
df = pd.read_csv(DATA_PATH)
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

X = df.drop(columns=["Churn", "customerID"])

# Predict one customer
customer = X.iloc[[0]]
prediction = model.predict(customer)[0]
probabilities = model.predict_proba(customer)[0]

classes = list(model.classes_)
positive_index = classes.index(1) if 1 in classes else classes.index("Yes")

churn_probability = probabilities[positive_index] * 100

print("SUCCESS: Prediction completed")
print("Predicted class:", prediction)
print(f"Churn probability: {churn_probability:.2f}%")
print("-" * 40)
print("MODEL TEST PASSED")
