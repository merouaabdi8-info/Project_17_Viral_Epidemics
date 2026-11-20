
import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="Viral Epidemics Dashboard",
    page_icon="🦠",
    layout="wide"
)

# Project data files
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

st.title("🦠 Viral Epidemics Prediction Dashboard")
st.markdown(
    "An integrated dashboard combining LSTM, "
    "DistilBERT and Decision Tree results."
)

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose an agent",
    ["Overview", "Agent A - LSTM", "Agent B - DistilBERT"]
)

def load_csv(filename):
    path = DATA_DIR / filename
    if path.exists():
        return pd.read_csv(path)
    return None

def show_dataset(df, title):
    st.subheader(title)

    if df is None:
        st.warning("Dataset not found.")
        return

    st.metric("Number of records", len(df))
    st.dataframe(df, use_container_width=True)

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if numeric_columns:
        selected = st.selectbox(
            "Choose a variable to visualize",
            numeric_columns,
            key=title
        )
        st.line_chart(df[selected])

if page == "Overview":
    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Agents", "3")
    col2.metric("Datasets", "2")
    col3.metric("Models", "LSTM / DistilBERT / Tree")

    st.info(
        "This dashboard presents hospitalization forecasts, "
        "daily symptom indicators and risk classification."
    )

    st.markdown("### Project Architecture")
    st.write("Agent A: LSTM - Hospitalization forecasting")
    st.write("Agent B: DistilBERT - Symptom analysis")
    st.write("Agent C: Decision Tree - Risk classification")

elif page == "Agent A - LSTM":
    df = load_csv("member_a_lstm_integration.csv")
    show_dataset(df, "Hospitalization Forecasts - LSTM")

elif page == "Agent B - DistilBERT":
    df = load_csv("daily_dsi_france.csv")
    show_dataset(df, "Daily Symptom Index - DistilBERT")

st.sidebar.markdown("---")
st.sidebar.caption("Project 17 - Viral Epidemics")
