import pandas as pd
import streamlit as st

st.set_page_config(page_title="Demand Forecasting", layout="wide")
st.title("Retail Demand Forecasting")


@st.cache_data
def load():
    return pd.read_csv("reports/predictions_2017.csv.gz", parse_dates=["date"])


df = load()
store = st.sidebar.selectbox("Store", sorted(df.store.unique()))
item = st.sidebar.selectbox("Item", sorted(df.item.unique()))

sub = df[(df.store == store) & (df.item == item)].set_index("date")
st.line_chart(sub[["actual", "naive", "random_forest", "gradient_boosting"]])

st.subheader("Model comparison (all stores and items)")
st.dataframe(pd.read_csv("reports/results.csv"), hide_index=True)