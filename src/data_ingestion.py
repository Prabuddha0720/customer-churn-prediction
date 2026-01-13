import pandas as pd
import os

def load_data():
    file_path = os.path.join("data", "raw", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df = pd.read_csv(file_path)

    print("Data loaded successfully!")
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    return df

if __name__ == "__main__":
    load_data()
