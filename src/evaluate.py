import pandas as pd
import matplotlib.pyplot as plt


def plot_actual_vs_predicted(store=1, item=1):
    df = pd.read_csv("reports/predictions_2017.csv.gz", parse_dates=["date"])
    sub = df[(df.store == store) & (df.item == item)].set_index("date")
    sub[["actual", "naive", "random_forest", "gradient_boosting"]].iloc[:90].plot(figsize=(12, 5))
    plt.title(f"Actual vs predicted: store {store}, item {item} (first 90 days of 2017)")
    plt.ylabel("Units sold")
    plt.savefig("reports/figures/actual_vs_predicted.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    plot_actual_vs_predicted()