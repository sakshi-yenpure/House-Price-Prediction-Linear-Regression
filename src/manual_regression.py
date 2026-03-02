import numpy as np
from src.utils import save_scatter_plot, save_regression_line, save_predictions_csv

def run_manual_regression(df):
    x = df['area'].values
    y = df['price'].values
    
    n = len(x)
    
    #slope m & intercept b formulas
    m = (n * np.sum(x * y) - np.sum(x) * np.sum(y)) / (n * np.sum(x * x) - (np.sum(x) ** 2))
    b = (np.sum(y) - m * np.sum(x)) / n

    print(f"\nManual Regression Equation:\nPrice = {m:.4f} * Area + {b:.4f}")

    save_scatter_plot(df)
    save_regression_line(df, m, b)

    #predict new values
    areas = np.array([1000, 1500, 2300, 3500])
    predictions = m * areas + b

    print("\nPredictions (Manual):")
    for a, p in zip(areas, predictions):
        print(f"Area {a} → ${p:.2f}")

    save_predictions_csv(areas, predictions)