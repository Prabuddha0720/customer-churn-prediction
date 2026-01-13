import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def train_and_save_model():
    data_path = os.path.join("data", "processed", "clean_data.csv")
    model_path = os.path.join("models", "churn_model.pkl")
    scaler_path = os.path.join("models", "scaler.pkl")

    df = pd.read_csv(data_path)

    df.drop("customerID", axis=1, inplace=True)

    for col in df.select_dtypes(include="object").columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    print("Model trained & saved successfully!")
    print("Accuracy:", acc)
    print("Saved:")
    print("models/churn_model.pkl")
    print("models/scaler.pkl")

if __name__ == "__main__":
    train_and_save_model()

