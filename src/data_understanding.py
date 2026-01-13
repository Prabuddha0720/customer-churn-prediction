import pandas as pd
import os

# data load function
def load_data():
    file_path = os.path.join("data", "raw", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df = pd.read_csv(file_path)
    return df

if __name__ == "__main__":
    df = load_data()

    print("----- First 5 rows -----")
    print(df.head())

    print("\n----- Column Names -----")
    print(df.columns)

    print("\n----- Data Info -----")
    print(df.info())

    print("\n----- Target Value Counts -----")
    print(df["Churn"].value_counts())
