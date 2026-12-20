"""Reproducible model comparison, error analysis, calibration, and XAI results."""

import json

import pandas as pd
import streamlit as st

from app.training import DEFAULT_REPORT_PATH


def render() -> None:
    st.title("Model performance")
    if not DEFAULT_REPORT_PATH.is_file():
        st.error(
            "The evaluation report is missing. Run `python -m scripts.train_model` "
            "from the project root."
        )
        return

    results = json.loads(DEFAULT_REPORT_PATH.read_text(encoding="utf-8"))
    comparison = pd.DataFrame(results["model_comparison"])
    st.subheader("Training-fold comparison")
    st.caption(
        "Three-fold stratified cross-validation on training data. The held-out test set "
        "was not used for model selection."
    )
    columns = [
        "model",
        "model_complexity",
        "cv_f1_mean",
        "cv_f1_std",
        "cv_accuracy_mean",
        "cv_precision_mean",
        "cv_recall_mean",
        "cv_roc_auc_mean",
        "cv_fit_seconds",
    ]
    st.dataframe(
        comparison[columns].style.format(
            {
                "cv_f1_mean": "{:.3f}",
                "cv_f1_std": "{:.3f}",
                "cv_accuracy_mean": "{:.3f}",
                "cv_precision_mean": "{:.3f}",
                "cv_recall_mean": "{:.3f}",
                "cv_roc_auc_mean": "{:.3f}",
                "cv_fit_seconds": "{:.2f}",
            },
            na_rep="—",
        ),
        hide_index=True,
        width="stretch",
    )
    selected = results["selection"]
    st.info(
        f"Selected: **{selected['selected_candidate']}**. "
        f"Selection metric: {selected['selection_metric']}. "
        f"Tuned parameters: `{selected['tuned_parameters']}`."
    )
    st.caption(
        "The tuned candidate is retained in the comparison even when its cross-validation "
        "score is lower; selection follows the validation evidence."
    )

    metrics = results["test_metrics"]
    st.subheader("Final held-out test evaluation")
    metric_columns = st.columns(6)
    for column, label, key, format_string in zip(
        metric_columns,
        ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Brier score"],
        ["accuracy", "precision", "recall", "f1", "roc_auc", "brier_score"],
        ["{:.1%}", "{:.1%}", "{:.1%}", "{:.3f}", "{:.3f}", "{:.3f}"],
    ):
        column.metric(label, format_string.format(metrics[key]))

    matrix = pd.DataFrame(
        metrics["confusion_matrix"],
        index=["Actual not canceled", "Actual canceled"],
        columns=["Predicted not canceled", "Predicted canceled"],
    )
    left, right = st.columns([1, 1.3])
    with left:
        st.markdown("**Confusion matrix**")
        st.dataframe(matrix, width="stretch")
        st.write(
            f"False positives: **{metrics['false_positives']:,}**  \n"
            f"False negatives: **{metrics['false_negatives']:,}**"
        )
    with right:
        curve = pd.DataFrame(metrics["calibration_curve"])
        st.markdown("**Reliability: mean score vs observed cancellation fraction**")
        st.line_chart(
            curve.set_index("mean_predicted_probability")[
                "observed_positive_fraction"
            ]
        )
        st.caption(
            "Brier score evaluates probabilistic error; calibration is imperfect and the "
            "score is not a guarantee."
        )

    st.subheader("Error analysis by segment")
    error_analysis = results["error_analysis"]
    segment_columns = st.columns(2)
    with segment_columns[0]:
        st.markdown("**Market segment**")
        st.dataframe(
            pd.DataFrame(error_analysis["by_market_segment"]),
            hide_index=True,
            width="stretch",
        )
    with segment_columns[1]:
        st.markdown("**Lead-time group**")
        st.dataframe(
            pd.DataFrame(error_analysis["by_lead_time_group"]),
            hide_index=True,
            width="stretch",
        )
    st.caption(error_analysis["interpretation"])

    st.subheader("Global explanation")
    importance = pd.DataFrame(results["global_explanation"]).head(10)
    st.bar_chart(
        importance.set_index("feature")["importance_mean"],
        horizontal=True,
    )
    st.caption(
        "Permutation importance is the mean decrease in F1 when a feature is shuffled on "
        "a sample from the held-out test data. It is an association, not a causal effect."
    )

    st.subheader("Local explanation example")
    local = results["local_explanation"]
    st.metric(
        "Example calibrated cancellation score",
        f"{local['predicted_cancellation_score']:.1%}",
    )
    local_frame = pd.DataFrame(local["feature_effects"]).head(10)
    local_frame["observed_value"] = local_frame["observed_value"].astype(str)
    local_frame["baseline_value"] = local_frame["baseline_value"].astype(str)
    st.dataframe(local_frame, hide_index=True, width="stretch")
    st.caption(local["interpretation"])
