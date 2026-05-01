import pandas as pd
import plotly.express as px
import streamlit as st

from src.modeling import evaluate_models, prepare_model_data, train_models
from src.pipeline import run_prediction_pipeline


st.set_page_config(
    page_title="Predictive Scheduling and No-Show Analysis",
    page_icon="📅",
    layout="wide",
)

def _render_overview(predictions_df: pd.DataFrame) -> None:
    """Show high-level project metrics."""
    no_show_rate = predictions_df["no_show"].mean()
    high_risk_count = (predictions_df["risk_level"] == "High").sum()

    col1, col2, col3 = st.columns(3)
    col1.metric("Appointments", len(predictions_df))
    col2.metric("Observed No-Show Rate", f"{no_show_rate:.1%}")
    col3.metric("High-Risk Appointments", int(high_risk_count))


def _render_trends(predictions_df: pd.DataFrame) -> None:
    """Show no-show trends across time features."""
    day_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]

    trend_by_day = (
        predictions_df.groupby("appointment_day_of_week", dropna=False)["no_show"]
        .mean()
        .reset_index()
    )
    trend_by_day["appointment_day_of_week"] = pd.Categorical(
        trend_by_day["appointment_day_of_week"], categories=day_order, ordered=True
    )
    trend_by_day = trend_by_day.sort_values("appointment_day_of_week")

    trend_by_hour = (
        predictions_df.groupby("appointment_hour", dropna=False)["no_show"]
        .mean()
        .reset_index()
        .sort_values("appointment_hour")
    )

    col1, col2 = st.columns(2)

    with col1:
        fig_day = px.bar(
            trend_by_day,
            x="appointment_day_of_week",
            y="no_show",
            title="No-Show Rate by Day of Week",
            labels={
                "appointment_day_of_week": "Day of Week",
                "no_show": "No-Show Rate",
            },
        )
        fig_day.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig_day, use_container_width=True)

    with col2:
        fig_hour = px.line(
            trend_by_hour,
            x="appointment_hour",
            y="no_show",
            markers=True,
            title="No-Show Rate by Appointment Hour",
            labels={
                "appointment_hour": "Appointment Hour",
                "no_show": "No-Show Rate",
            },
        )
        fig_hour.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig_hour, use_container_width=True)


def _render_model_results(metrics_df: pd.DataFrame, evaluation_results: dict) -> None:
    """Display model comparison metrics and confusion matrices."""
    st.subheader("Model Performance")
    st.dataframe(metrics_df, use_container_width=True)

    for model_name, result in evaluation_results.items():
        st.markdown(f"**{model_name} Confusion Matrix**")
        confusion_df = pd.DataFrame(
            result["confusion_matrix"],
            index=["Actual No-Show: 0", "Actual No-Show: 1"],
            columns=["Predicted 0", "Predicted 1"],
        )
        st.dataframe(confusion_df, use_container_width=False)


def _render_high_risk_table(predictions_df: pd.DataFrame) -> None:
    """Show appointments most likely to become no-shows."""
    high_risk_df = (
        predictions_df[predictions_df["risk_level"] == "High"]
        .sort_values("no_show_probability", ascending=False)
        .reset_index(drop=True)
    )

    st.subheader("High-Risk Appointments")
    if high_risk_df.empty:
        st.info("No high-risk appointments were identified in this dataset.")
        return

    columns_to_show = [
        "appointment_id",
        "patient_id",
        "appointment_date",
        "appointment_time",
        "appointment_type",
        "no_show_probability",
        "risk_level",
    ]
    st.dataframe(high_risk_df[columns_to_show], use_container_width=True)


def _render_download(predictions_df: pd.DataFrame) -> None:
    """Provide a downloadable CSV of scored appointments."""
    csv_bytes = predictions_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Predictions CSV",
        data=csv_bytes,
        file_name="appointment_predictions.csv",
        mime="text/csv",
    )


def main() -> None:
    """Run the Streamlit application."""
    st.title("Predictive Scheduling and No-Show Analysis")
    st.write(
        "Upload appointment data to clean it, engineer features, train models, "
        "score no-show risk, and explore the results in an interactive dashboard."
    )

    with st.sidebar:
        st.header("Data Input")
        st.write("You can test the app with the sample file in `data/sample_appointments.csv`.")
        uploaded_file = st.file_uploader("Upload appointment CSV", type=["csv"])

    if uploaded_file is None:
        st.info("Upload a CSV file to begin the analysis.")
        return

    raw_df = pd.read_csv(uploaded_file)
    pipeline_result = run_prediction_pipeline(raw_df)

    model_df = prepare_model_data(pipeline_result.feature_df)
    models = train_models(model_df.X_train, model_df.y_train)
    evaluation_results, metrics_df, best_model_name = evaluate_models(
        models=models,
        X_test=model_df.X_test,
        y_test=model_df.y_test,
    )

    best_model = models[best_model_name]
    scored_df = pipeline_result.feature_df.copy()
    probabilities = best_model.predict_proba(model_df.X_full)[:, 1]
    scored_df["no_show_probability"] = probabilities
    scored_df["risk_level"] = scored_df["no_show_probability"].apply(
        pipeline_result.assign_risk_level
    )

    st.subheader("Dataset Preview")
    st.dataframe(raw_df.head(), use_container_width=True)

    st.subheader("Cleaned and Engineered Data Preview")
    st.dataframe(scored_df.head(), use_container_width=True)

    _render_overview(scored_df)
    _render_trends(scored_df)
    _render_model_results(metrics_df, evaluation_results)
    _render_high_risk_table(scored_df)
    _render_download(scored_df)

    st.caption(
        f"Best model selected for scoring: {best_model_name}. "
        "Metrics are based on the holdout test split."
    )


if __name__ == "__main__":
    main()
