import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

LAGS = [7, 14, 28]
WINDOWS = [7, 28]
FEATURES = (
    ["store", "item", "dayofweek", "month", "day", "weekofyear", "is_weekend", "is_holiday"]
    + [f"lag_{l}" for l in LAGS]
    + [f"roll_mean_{w}" for w in WINDOWS]
)


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build calendar, lag and rolling features. All lags are >= 7 days,
    so this models a 7-day-ahead forecast with no data leakage."""
    df = df.sort_values(["store", "item", "date"]).copy()

    df["dayofweek"] = df.date.dt.dayofweek
    df["month"] = df.date.dt.month
    df["day"] = df.date.dt.day
    df["weekofyear"] = df.date.dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df.dayofweek >= 5).astype(int)

    holidays = USFederalHolidayCalendar().holidays(df.date.min(), df.date.max())
    df["is_holiday"] = df.date.isin(holidays).astype(int)

    grp = df.groupby(["store", "item"])["sales"]
    for lag in LAGS:
        df[f"lag_{lag}"] = grp.shift(lag)
    for w in WINDOWS:
        df[f"roll_mean_{w}"] = grp.transform(lambda s: s.shift(7).rolling(w).mean())

    return df.dropna().reset_index(drop=True)