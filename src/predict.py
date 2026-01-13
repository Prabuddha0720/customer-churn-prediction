import pandas as pd
import joblib
import os

def predict_churn():
    # Load model & scaler
    model = joblib.load(os.path.join("models", "churn_model.pkl"))
    scaler = joblib.load(os.path.join("models", "scaler.pkl"))

    # Dummy new customer data (1 customer)
    new_customer = {
        "gender": 1,
        "SeniorCitizen": 0,
        "Partner": 1,
        "Dependents": 0,
        "tenure": 12,
        "PhoneService": 1,
        "MultipleLines": 0,
        "InternetService": 1,
        "OnlineSecurity": 0,
        "OnlineBackup": 1,
        "DeviceProtection": 0,
        "TechSupport": 0,
        "StreamingTV": 1,
        "StreamingMovies": 1,
        "Contract": 0,
        "PaperlessBilling": 1,
        "PaymentMethod": 2,
        "MonthlyCharges": 70.5,
        "TotalCharges": 850.0
    }

    df = pd.DataFrame([new_customer])

    # Scale data
    df_scaled = scaler.transform(df)

    prediction = model.predict(df_scaled)

    if prediction[0] == 1:
        print("🔴 Customer WILL CHURN")
    else:
        print("🟢 Customer will NOT churn")

if __name__ == "__main__":
    predict_churn()
