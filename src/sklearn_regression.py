import numpy as np
from sklearn.linear_model import LinearRegression
from src.utils import save_predictions_csv

def run_sklearn_regression(df):
    x = df[['area']].values
    y = df['price'].values

    model = LinearRegression()
    model.fit(x, y)

    m = model.coef_[0]
    b = model.intercept_

    print(f"\nScikit-Learn Regression Equation:\nPrice = {m:.4f} * Area + {b:.4f}")

    # Predictions
    areas = np.array([[1000], [1500], [2300], [3500]])
    preds = model.predict(areas)

    print("\nPredictions (Scikit-Learn):")
    for a, p in zip(areas.flatten(), preds):
        print(f"Area {a} → ${p:.2f}")