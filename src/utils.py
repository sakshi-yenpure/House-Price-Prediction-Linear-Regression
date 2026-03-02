import matplotlib.pyplot as plt
import pandas as pd

def save_scatter_plot(df):
    plt.figure()
    plt.scatter(df['area'], df['price'])
    plt.xlabel("Area (sq ft)")
    plt.ylabel("Price ($)")
    plt.title("Scatter Plot: Area vs Price")
    plt.savefig("images/scatterplot.png")
    plt.close()


def save_regression_line(df, m, b):
    plt.figure()
    plt.scatter(df['area'], df['price'])
    x = df['area']
    y_pred = m * x + b
    plt.plot(x, y_pred)
    plt.xlabel("Area (sq ft)")
    plt.ylabel("Price ($)")
    plt.title("Regression Line")
    plt.savefig("images/regression_line.png")
    plt.close()


def save_predictions_csv(areas, predictions):
    df = pd.DataFrame({"area": areas, "predicted_price": predictions})
    df.to_csv("data/prediction.csv", index=False)