"""Saved cancellation model and instance-level explanation interface."""

from pathlib import Path

import pandas as pd
import streamlit as st

from app.training import (
    CATEGORICAL_FEATURES,
    DEFAULT_MODEL_PATH,
    INPUT_RANGES,
    NUMERIC_FEATURES,
    SOURCE_FEATURES,
    load_model_artifact,
    predict_and_explain,
)


@st.cache_resource
def _load_saved_model(path: str):
    return load_model_artifact(Path(path))


def _options(data: pd.DataFrame, column: str, fallback: str) -> list[str]:
    if column in data:
        values = data[column].dropna().astype(str).unique().tolist()
        if values:
            return sorted(values)
    return [fallback]


def render(data: pd.DataFrame) -> None:
    st.title("Cancellation risk & explanations")
    st.write(
        "Estimate a booking's cancellation score with the saved, calibrated HotelSigns "
        "pipeline. Use the result as decision support, not as a guarantee."
    )
    try:
        artifact = _load_saved_model(str(DEFAULT_MODEL_PATH))
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        st.stop()

    record = {}
    with st.form("hotelsigns_cancellation_input"):
        st.subheader("Booking details")
        categorical = [column for column in SOURCE_FEATURES if column in CATEGORICAL_FEATURES]
        categorical_columns = st.columns(3)
        for index, column in enumerate(categorical):
            fallback = "Unknown"
            choices = _options(data, column, fallback)
            with categorical_columns[index % len(categorical_columns)]:
                record[column] = st.selectbox(
                    column.replace("_", " ").title(),
                    options=choices,
                    key=f"predict_{column}",
                )

        numeric_columns = [
            column for column in SOURCE_FEATURES if column in NUMERIC_FEATURES
        ]
        numeric_inputs = st.columns(3)
        for index, column in enumerate(numeric_columns):
            if column in data:
                default = pd.to_numeric(data[column], errors="coerce").median()
            else:
                default = 0
            if pd.isna(default):
                default = 0
            lower, upper = INPUT_RANGES[column]
            with numeric_inputs[index % len(numeric_inputs)]:
                if column == "adr":
                    record[column] = st.number_input(
                        column.replace("_", " ").title(),
                        min_value=float(lower),
                        max_value=float(upper),
                        value=min(max(float(default), float(lower)), float(upper)),
                        step=5.0,
                    )
                else:
                    record[column] = st.number_input(
                        column.replace("_", " ").title(),
                        min_value=int(lower),
                        max_value=int(upper),
                        value=min(max(int(default), int(lower)), int(upper)),
                    )
        submitted = st.form_submit_button("Estimate cancellation score")

    if submitted:
        try:
            result = predict_and_explain(artifact, record)
        except ValueError as error:
            st.error(str(error))
            return

        st.metric(
            "Calibrated cancellation score",
            f"{result['cancellation_score']:.1%}",
            help="A calibrated score from the training workflow; it is not a certainty.",
        )
        st.caption(
            "Calibration is estimated on training folds and assessed on a held-out test set. "
            "Scores can still be wrong and should not be used as the sole basis for decisions."
        )
        explanation = pd.DataFrame(result["feature_effects"])
        explanation["observed_value"] = explanation["observed_value"].astype(str)
        explanation["baseline_value"] = explanation["baseline_value"].astype(str)
        explanation["direction"] = explanation["score_change"].map(
            lambda value: "Higher than baseline" if value > 0 else "Lower than baseline"
        )
        explanation["score_change"] = explanation["score_change"].map(
            lambda value: f"{value:+.1%}"
        )
        st.subheader("Why this score differs from a typical booking")
        st.dataframe(
            explanation[
                [
                    "feature",
                    "observed_value",
                    "baseline_value",
                    "score_change",
                    "direction",
                ]
            ],
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Local explanation method: replace one field at a time with its training-set "
            "median or most frequent value and measure the score change. This is a model "
            "sensitivity explanation, not a causal effect; the individual changes do not sum "
            "to the final score."
        )

    st.divider()
    st.subheader("Global feature influence")
    global_importance = pd.DataFrame(artifact["global_importance"]).head(10)
    st.bar_chart(
        global_importance.set_index("feature")["importance_mean"],
        horizontal=True,
    )
    st.caption(
        "Permutation importance is the mean decrease in held-out F1 after shuffling a "
        "feature. Negative values can occur; correlated fields can share or mask importance."
    )

    metrics = artifact["test_metrics"]
    score_columns = st.columns(4)
    score_columns[0].metric("Test F1", f"{metrics['f1']:.3f}")
    score_columns[1].metric("Test ROC-AUC", f"{metrics['roc_auc']:.3f}")
    score_columns[2].metric("Test Brier score", f"{metrics['brier_score']:.3f}")
    score_columns[3].metric(
        "Test errors",
        f"{metrics['false_positives'] + metrics['false_negatives']:,}",
        "false positives + false negatives",
    )
    st.caption(
        "The saved artifact contains the complete fitted preprocessing, calibration, "
        "classifier, feature schema, and explanation reference values."
    )
