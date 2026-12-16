# Retail Demand Forecasting

Forecasts daily product demand 7 days ahead using calendar, lag and rolling-window features.
Random Forest and Gradient Boosting are compared against a naive baseline, and the results
are explored in an interactive Streamlit dashboard built with Plotly.

## Problem
Retailers need accurate demand forecasts to avoid stockouts and overstock.
This project predicts daily unit sales for each store and item.

## Dataset
[Kaggle: Store Item Demand Forecasting Challenge](https://www.kaggle.com/c/demand-forecasting-kernels-only):
5 years of daily sales (2013-2017) across 10 stores and 50 items, 913,000 rows.
Download `train.csv` into `data/raw/` (not included in this repo).

## Approach
1. **EDA** of trend, weekly and yearly seasonality (`notebooks/01_eda.ipynb`)
2. **Features:** day of week, month, day, week of year, weekend flag, US federal holiday flag,
   lags (7, 14, 28 days) and rolling means (7 and 28 days). Every feature uses data at least
   7 days old, so there is no leakage and the setup mimics a 7-day-ahead forecast.
3. **Time-based split:** train on 2013-2016, test on 2017 (no random shuffling).
4. **Models:** naive baseline (same weekday last week), Random Forest, Gradient Boosting.
5. **Dashboard:** interactive Streamlit app for exploring forecasts and errors (see below).

## Results (2017 test set, 182,500 rows)
| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| Naive (lag_7) | 8.841 | 11.597 | 17.94% |
| Random Forest | 6.280 | 8.183 | 12.89% |
| **Gradient Boosting** | **6.113** | **7.936** | **12.64%** |

Gradient Boosting reduces MAPE from 17.94% to 12.64%, about 30% lower error than the baseline.

![Actual vs predicted](reports/figures/actual_vs_predicted.png)

**Limitations:** the models follow weekly and seasonal patterns but cannot predict extreme
single-day spikes, which are largely random noise at the store-item level.

## Dashboard
Built with Streamlit and Plotly. Pick a store, an item and any combination of models in the sidebar.

| Tab | What it shows |
|---|---|
| **Forecast** | Interactive line chart of actual vs the selected models, with hover values and a range slider to zoom into any date window. A table beneath shows MAE and MAPE for the chosen store and item. |
| **Model comparison** | Bar chart of MAPE, MAE or RMSE for each model across all stores and items. |
| **Monthly totals** | Grouped bars of actual vs predicted monthly units for the selected store and item. |
| **3D error surface** | Gradient Boosting MAPE across every store and item combination. Drag to rotate. Peaks mark the hardest series to forecast. |

![Dashboard](reports/figures/app_screenshot.png)

## How to run
```bash
git clone https://github.com/<your-username>/demand-forecasting.git
cd demand-forecasting
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Dashboard (works immediately, predictions are included in the repo)
streamlit run app/streamlit_app.py

# To retrain, place train.csv in data/raw/ first
python -m src.train
python -m src.evaluate
```

## Tech stack
Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Plotly, Streamlit

## Project structure
```
src/         features.py, train.py, evaluate.py
notebooks/   01_eda.ipynb
app/         streamlit_app.py
reports/     results.csv, predictions_2017.csv.gz, figures/
```

## Next steps
Hyperparameter tuning, multi-step forecasting, and external features such as promotions and weather.