"""Verify the cleaned data and saved prediction artifact without retraining."""

from __future__ import annotations

import json

import pandas as pd

from app.training import (
    DEFAULT_DATA_PATH,
    DEFAULT_REPORT_PATH,
    DEFAULT_MODEL_PATH,
    SOURCE_FEATURES,
    clean_model_data,
    load_model_artifact,
    predict_and_explain,
)


def main() -> None:
    raw = pd.read_csv(DEFAULT_DATA_PATH)
    cleaned, audit = clean_model_data(raw)
    artifact = load_model_artifact()
    report = json.loads(DEFAULT_REPORT_PATH.read_text(encoding="utf-8"))
    sample = cleaned.iloc[0]
    record = {column: sample[column] for column in SOURCE_FEATURES}
    prediction = predict_and_explain(artifact, record)

    required_metrics = {"accuracy", "precision", "recall", "f1", "roc_auc", "brier_score"}
    if not required_metrics.issubset(report["test_metrics"]):
        raise ValueError("Evaluation report is missing required classification metrics.")
    if not 0 <= prediction["cancellation_score"] <= 1:
        raise ValueError("Saved model returned a score outside [0, 1].")
    if list(artifact["feature_columns"]) != report["dataset"]["features"]:
        raise ValueError("Saved model schema does not match the evaluation report.")

    print("HotelSigns validation passed.")
    print(f"Raw rows: {len(raw):,}; cleaned rows: {len(cleaned):,}")
    print(f"Removed exact duplicates: {audit['exact_duplicates_removed']:,}")
    print(f"Saved model: {DEFAULT_MODEL_PATH}")
    print(f"Sample cancellation score: {prediction['cancellation_score']:.1%}")
    print(f"Test metrics: {json.dumps(report['test_metrics'], sort_keys=True)}")


if __name__ == "__main__":
    main()
