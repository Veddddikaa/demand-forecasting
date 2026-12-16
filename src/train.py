import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.features import make_features, FEATURES

SPLIT_DATE = "2017-01-01"  # train: 2013-2016, test: 2017


def mape(y, p):
    mask = y > 0  # sales can be 0, which would divide by zero
    return np.mean(np.abs((y[mask] - p[mask]) / y[mask])) * 100


def score(name, y, p):
    return {
        "model": name,
        "MAE": round(mean_absolute_error(y, p), 3),
        "RMSE": round(float(np.sqrt(mean_squared_error(y, p))), 3),
        "MAPE_%": round(mape(y.values, np.asarray(p)), 2),
    }


def main():
    raw = pd.read_csv("data/raw/train.csv", parse_dates=["date"])
    df = make_features(raw)

    train = df[df.date < SPLIT_DATE]
    test = df[df.date >= SPLIT_DATE].copy()
    X_train, y_train = train[FEATURES], train["sales"]
    X_test, y_test = test[FEATURES], test["sales"]

    # Naive baseline: same weekday last week
    test["naive"] = test["lag_7"]

    # Random Forest
    rf = RandomForestRegressor(
        n_estimators=100, max_depth=15, min_samples_leaf=10, n_jobs=-1, random_state=42
    )
    rf.fit(X_train, y_train)
    test["random_forest"] = rf.predict(X_test)

    # Gradient Boosting (sklearn's fast histogram version)
    gb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, random_state=42)
    gb.fit(X_train, y_train)
    test["gradient_boosting"] = gb.predict(X_test)

    # Evaluate
    results = pd.DataFrame([
        score("Naive (lag_7)", y_test, test["naive"]),
        score("Random Forest", y_test, test["random_forest"]),
        score("Gradient Boosting", y_test, test["gradient_boosting"]),
    ])
    print(results.to_string(index=False))
    results.to_csv("reports/results.csv", index=False)

    # Save predictions for the dashboard (compressed so it's small enough to commit)
    out = test[["date", "store", "item", "sales", "naive", "random_forest", "gradient_boosting"]]
    out = out.rename(columns={"sales": "actual"}).round(2)
    out.to_csv("reports/predictions_2017.csv.gz", index=False)


if __name__ == "__main__":
    main()