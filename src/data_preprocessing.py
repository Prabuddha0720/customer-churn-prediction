import pandas as pd
import os

def preprocess_data():
    input_path = os.path.join("data", "raw", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    output_path = os.path.join("data", "processed", "clean_data.csv")

    df = pd.read_csv(input_path)

    # Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Handle missing values
    df.fillna(df.median(numeric_only=True), inplace=True)

    # Convert target to binary
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    df.to_csv(output_path, index=False)

    print("Data preprocessing completed!")
    print("Clean data saved to data/processed/clean_data.csv")

if __name__ == "__main__":
    preprocess_data()
