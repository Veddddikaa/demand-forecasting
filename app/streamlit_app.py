import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Demand Forecasting", layout="wide")
st.title("Retail Demand Forecasting")

MODELS = ["naive", "random_forest", "gradient_boosting"]
LABELS = {
    "naive": "Naive (lag_7)",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}


@st.cache_data
def load():
    preds = pd.read_csv("reports/predictions_2017.csv.gz", parse_dates=["date"])
    results = pd.read_csv("reports/results.csv")
    return preds, results


df, results = load()

store = st.sidebar.selectbox("Store", sorted(df.store.unique()))
item = st.sidebar.selectbox("Item", sorted(df.item.unique()))
chosen = st.sidebar.multiselect(
    "Compare models against actual",
    options=MODELS,
    default=["gradient_boosting"],
    format_func=lambda m: LABELS[m],
)
sub = df[(df.store == store) & (df.item == item)]

tab1, tab2, tab3, tab4 = st.tabs(
    ["Forecast", "Model comparison", "Monthly totals", "3D error surface"]
)

# 1. Interactive line chart with model dropdown
with tab1:
    if not chosen:
        st.info("Select at least one model in the sidebar to compare against actual.")
    cols = ["actual"] + chosen
    long = sub.melt(id_vars="date", value_vars=cols,
                    var_name="series", value_name="units")
    long["series"] = long["series"].replace(LABELS)
    fig = px.line(long, x="date", y="units", color="series",
                  title=f"Store {store}, item {item}: actual vs predicted (2017)")
    fig.update_xaxes(rangeslider_visible=True)
    st.caption("Tip: drag the handles on the mini chart below the dates to zoom into a date range. Double-click the chart to reset.")
    st.plotly_chart(fig, width="stretch")

    # Per-model error for this store and item
    if chosen:
        rows = []
        for m in chosen:
            y, p = sub["actual"], sub[m]
            nz = y > 0
            rows.append({
                "Model": LABELS[m],
                "MAE": round((y - p).abs().mean(), 3),
                "MAPE_%": round(((y[nz] - p[nz]).abs() / y[nz]).mean() * 100, 2),
            })
        st.caption("Error for the selected store and item:")
        st.dataframe(pd.DataFrame(rows), hide_index=True)

    # Per-model error for this store and item
    if chosen:
        rows = []
        for m in chosen:
            y, p = sub["actual"], sub[m]
            nz = y > 0
            rows.append({
                "Model": LABELS[m],
                "MAE": round((y - p).abs().mean(), 3),
                "MAPE_%": round(((y[nz] - p[nz]).abs() / y[nz]).mean() * 100, 2),
            })
        st.caption("Error for the selected store and item:")
        st.dataframe(pd.DataFrame(rows), hide_index=True)

# 2. Bar chart of model metrics
with tab2:
    metric = st.radio("Metric", ["MAPE_%", "MAE", "RMSE"], horizontal=True)
    fig = px.bar(results, x="model", y=metric, color="model", text=metric,
                 title=f"{metric} by model (2017 test set, all stores and items)")
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(results, hide_index=True)

# 3. Monthly totals as grouped bars (follows the model dropdown)
with tab3:
    monthly = (sub.set_index("date")[["actual"] + chosen]
               .resample("MS").sum().reset_index())
    monthly["month"] = monthly["date"].dt.strftime("%b")
    long = monthly.melt(id_vars=["date", "month"], value_vars=["actual"] + chosen,
                        var_name="series", value_name="units")
    long["series"] = long["series"].replace(LABELS)
    fig = px.bar(long, x="month", y="units", color="series", barmode="group",
                 title=f"Monthly units, store {store}, item {item}")
    st.plotly_chart(fig, width="stretch")

# 4. 3D surface of Gradient Boosting error across all stores and items
with tab4:
    d = df[df.actual > 0].copy()
    d["ape"] = (d.actual - d.gradient_boosting).abs() / d.actual * 100
    grid = d.pivot_table(index="store", columns="item", values="ape", aggfunc="mean")
    fig = go.Figure(go.Surface(z=grid.values, x=grid.columns, y=grid.index,
                               colorscale="Viridis",
                               colorbar=dict(title="MAPE %")))
    fig.update_layout(
        title="Gradient Boosting MAPE by store and item",
        scene=dict(xaxis_title="Item", yaxis_title="Store", zaxis_title="MAPE %"),
        height=600,
    )
    st.plotly_chart(fig, width="stretch")
    st.caption("Higher peaks are store-item combinations that are harder to forecast. "
               "Drag to rotate.")