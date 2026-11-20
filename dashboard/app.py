
import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="Viral Epidemics Dashboard",
    page_icon="🦠",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

st.title("🦠 Viral Epidemics Prediction Dashboard")
st.caption("Integrated system: LSTM • DistilBERT • Decision Tree")

# Load datasets
@st.cache_data
def load_data(filename):
    path = DATA_DIR / filename
    if path.exists():
        return pd.read_csv(path)
    return None

lstm_df = load_data("member_a_lstm_integration.csv")
dsi_df = load_data("daily_dsi_france.csv")
risk_df = load_data("agent_c_risk_results.csv")
validation_df = load_data("agent_c_validation_metrics.csv")
# Navigation
page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Agent A - LSTM",
     "Agent B - DistilBERT", "Agent C - Decision Tree"]
)

if page == "Overview":
    st.header("Project Overview")

    c1, c2, c3 = st.columns(3)
    c1.metric("AI Agents", "3")
    c2.metric("Datasets", "2")
    c3.metric("Models", "3")

    st.markdown("### System Architecture")

    st.info("Agent A: LSTM - Hospitalization forecasting")
    st.info("Agent B: DistilBERT - Symptom analysis")
    st.info("Agent C: Decision Tree - Risk classification")

    if lstm_df is not None:
        st.metric("Hospitalization records", len(lstm_df))

    if dsi_df is not None:
        st.metric("Daily symptom records", len(dsi_df))

elif page == "Agent A - LSTM":
    st.header("Hospitalization Forecasts - LSTM")

    if lstm_df is not None:
        st.metric("Number of records", len(lstm_df))
        st.dataframe(lstm_df, use_container_width=True)

        numeric_cols = lstm_df.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_cols:
            selected = st.selectbox(
                "Select a variable",
                numeric_cols
            )
            st.line_chart(lstm_df.set_index(
                lstm_df.columns[0]
            )[selected])
    else:
        st.warning("LSTM dataset not found.")

elif page == "Agent B - DistilBERT":
    st.header("Daily Symptom Index - DistilBERT")

    if dsi_df is not None:
        dsi_df["date"] = pd.to_datetime(dsi_df["date"])

        c1, c2, c3 = st.columns(3)
        c1.metric("Number of days", len(dsi_df))
        c2.metric("Total tweets", int(dsi_df["total_tweets"].sum()))
        c3.metric("Symptom tweets", int(dsi_df["symptom_tweets"].sum()))

        st.subheader("Daily Symptom Index Evolution")

        chart_df = dsi_df.set_index("date")[["DSI_France"]]
        st.line_chart(chart_df)

        st.subheader("Dataset")
        st.dataframe(dsi_df, use_container_width=True)

    else:
        st.warning("DSI dataset not found.")


elif page == "Agent C - Decision Tree":
    st.header("Risk Classification - Decision Tree")

    if risk_df is not None:
        risk_labels = {
            0: "Normal",
            1: "Vigilance",
            2: "Restrictions",
            3: "Confinement"
        }

        # Convert numeric classes to readable labels
        for col in ["Actual_Risk", "Predicted_Risk"]:
            if col in risk_df.columns:
                risk_df[col] = pd.to_numeric(
                    risk_df[col], errors="coerce"
                )

        actual_counts = (
            risk_df["Actual_Risk"]
            .map(risk_labels)
            .value_counts()
            .reindex(risk_labels.values(), fill_value=0)
        )

        predicted_counts = (
            risk_df["Predicted_Risk"]
            .map(risk_labels)
            .value_counts()
            .reindex(risk_labels.values(), fill_value=0)
        )

        st.subheader("Risk Distribution")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Records", len(risk_df))
        c2.metric("Normal", int(actual_counts["Normal"]))
        c3.metric("Vigilance", int(actual_counts["Vigilance"]))
        c4.metric("Restrictions", int(actual_counts["Restrictions"]))

        st.metric(
            "Confinement",
            int(actual_counts["Confinement"])
        )

        st.subheader("Actual vs Predicted Risk")

        comparison = pd.DataFrame({
            "Actual Risk": actual_counts,
            "Predicted Risk": predicted_counts
        })

        st.bar_chart(comparison)

        st.subheader("Prediction Results")
        st.dataframe(risk_df, use_container_width=True)

        if actual_counts["Normal"] == len(risk_df):
            st.warning(
                "All test records belong to the Normal class. "
                "The other risk classes are not represented in this test set. "
                "Therefore, model performance on those classes cannot "
                "be evaluated from these results."
            )

    else:
        st.warning("Agent C results not found.")


st.sidebar.markdown("---")
st.sidebar.caption("Project 17 - Viral Epidemics")

