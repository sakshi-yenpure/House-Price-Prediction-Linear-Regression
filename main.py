import pandas as pd
from src.manual_regression import run_manual_regression
from src.sklearn_regression import run_sklearn_regression

df = pd.read_csv("data/homeprices.csv")
print("\nDataset Loaded:\n", df)

print("\nRunning Manual Linear Regression...")
run_manual_regression(df)

print("\nRunning Scikit-Learn Linear Regression...")
run_sklearn_regression(df)

print("\nProject Completed. Check images/ and data/prediction.csv")