"""Reproducible cancellation-model training and prediction helpers."""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.inspection import permutation_importance


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "data" / "hotel_bookings_updated_2024.csv"
DEFAULT_MODEL_PATH = ROOT / "models" / "hotelsigns_cancellation_pipeline.joblib"
DEFAULT_REPORT_PATH = ROOT / "reports" / "model_evaluation.json"

CATEGORICAL_FEATURES = [
    "hotel",
    "city",
    "arrival_date_month",
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
]
NUMERIC_FEATURES = [
    "lead_time",
    "arrival_date_year",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "adr",
    "total_of_special_requests",
    "total_guests",
    "total_stay_nights",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
SOURCE_FEATURES = [
    "hotel",
    "city",
    "arrival_date_month",
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
    "lead_time",
    "arrival_date_year",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "adr",
    "total_of_special_requests",
]
NON_NEGATIVE_FEATURES = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "adr",
    "total_of_special_requests",
]
INPUT_RANGES = {
    "lead_time": (0, 3650),
    "arrival_date_year": (2000, 2100),
    "arrival_date_week_number": (1, 53),
    "arrival_date_day_of_month": (1, 31),
    "stays_in_weekend_nights": (0, 365),
    "stays_in_week_nights": (0, 365),
    "adults": (0, 50),
    "children": (0, 20),
    "babies": (0, 10),
    "is_repeated_guest": (0, 1),
    "previous_cancellations": (0, 1000),
    "previous_bookings_not_canceled": (0, 1000),
    "adr": (0, 10000),
    "total_of_special_requests": (0, 50),
}


def clean_model_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply documented, conservative quality rules before model splitting."""
    data = frame.copy()
    before_rows = len(data)
    duplicates = int(data.duplicated().sum())
    data = data.drop_duplicates().copy()

    required = set(SOURCE_FEATURES + ["is_canceled"])
    missing_columns = sorted(required.difference(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_columns)}")

    data["is_canceled"] = pd.to_numeric(data["is_canceled"], errors="coerce")
    invalid_target = data["is_canceled"].isna() | ~data["is_canceled"].isin([0, 1])
    invalid_target_count = int(invalid_target.sum())
    data = data.loc[~invalid_target].copy()

    for column in NUMERIC_FEATURES:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    negative_adr = data["adr"] < 0
    negative_adr_count = int(negative_adr.sum())
    data = data.loc[~negative_adr].copy()

    invalid_counts: dict[str, int] = {}
    for column in NON_NEGATIVE_FEATURES:
        negative = data[column] < 0
        invalid_counts[column] = int(negative.sum())
        data.loc[negative, column] = np.nan

    missing_children = int(data["children"].isna().sum())
    data["children"] = data["children"].fillna(0)
    zero_guest = data[["adults", "children", "babies"]].fillna(0).sum(axis=1).eq(0)
    zero_guest_count = int(zero_guest.sum())
    data = data.loc[~zero_guest].copy()

    data["total_guests"] = data[["adults", "children", "babies"]].sum(axis=1, min_count=1)
    data["total_stay_nights"] = data[
        ["stays_in_weekend_nights", "stays_in_week_nights"]
    ].sum(axis=1, min_count=1)
    data["is_canceled"] = data["is_canceled"].astype("int8")
    excluded_columns = [
        "reservation_status",
        "reservation_status_date",
        "agent",
        "company",
        "country",
        "assigned_room_type",
        "booking_changes",
        "required_car_parking_spaces",
    ]
    data = data.drop(columns=excluded_columns, errors="ignore")

    audit = {
        "rows_before": before_rows,
        "rows_after": len(data),
        "exact_duplicates_removed": duplicates,
        "invalid_target_rows_removed": invalid_target_count,
        "negative_adr_rows_removed": negative_adr_count,
        "negative_count_values_set_missing": invalid_counts,
        "missing_children_filled_with_zero": missing_children,
        "zero_guest_rows_removed": zero_guest_count,
        "target_leakage_columns_excluded": [
            "reservation_status",
            "reservation_status_date",
        ],
        "identity_or_high_cardinality_columns_excluded": [
            "agent",
            "company",
            "country",
        ],
        "post_booking_columns_excluded": [
            "assigned_room_type",
            "booking_changes",
            "required_car_parking_spaces",
        ],
        "feature_engineering": {
            "total_guests": "adults + children + babies",
            "total_stay_nights": "stays_in_weekend_nights + stays_in_week_nights",
        },
    }
    return data.reset_index(drop=True), audit


def _build_pipeline(estimator: Any) -> Pipeline:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=20,
                    sparse_output=False,
                ),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", estimator)])


def _baseline_estimators() -> dict[str, Any]:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
        ),
    }


def _complexity_description(model_name: str, stage: str = "default", params=None) -> str:
    if stage == "tuned":
        return f"Random Forest; tuned parameters {params}"
    if model_name == "Logistic Regression":
        return "Linear classifier; maximum 1,000 solver iterations"
    if model_name == "Decision Tree":
        return "Single decision tree; default depth"
    return "100 decision trees; default depth"


def _tuning_grid(model_name: str) -> dict[str, list[Any]]:
    if model_name == "Logistic Regression":
        return {"classifier__C": [0.1, 1.0, 5.0]}
    if model_name == "Decision Tree":
        return {
            "classifier__max_depth": [8, None],
            "classifier__min_samples_leaf": [1, 8],
        }
    return {
        "classifier__n_estimators": [80],
        "classifier__max_depth": [18, None],
        "classifier__min_samples_leaf": [4, 8],
    }


def train_and_evaluate(
    csv_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Compare three baselines, tune on training folds, then evaluate once on holdout."""
    raw = pd.read_csv(csv_path)
    data, cleaning_audit = clean_model_data(raw)
    features = data[FEATURE_COLUMNS]
    target = data["is_canceled"]
    train_x, test_x, train_y, test_y = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    comparisons: list[dict[str, Any]] = []
    pipelines: dict[str, Pipeline] = {}
    for name, estimator in _baseline_estimators().items():
        pipeline = _build_pipeline(estimator)
        started = perf_counter()
        scores = cross_validate(
            pipeline,
            train_x,
            train_y,
            cv=folds,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
        )
        elapsed = perf_counter() - started
        pipelines[name] = pipeline
        comparisons.append(
            {
                "model": name,
                "stage": "default",
                "model_complexity": _complexity_description(name),
                "cv_f1_mean": float(scores["test_f1"].mean()),
                "cv_f1_std": float(scores["test_f1"].std()),
                "cv_accuracy_mean": float(scores["test_accuracy"].mean()),
                "cv_precision_mean": float(scores["test_precision"].mean()),
                "cv_recall_mean": float(scores["test_recall"].mean()),
                "cv_roc_auc_mean": float(scores["test_roc_auc"].mean()),
                "cv_fit_seconds": float(scores["fit_time"].mean()),
                "total_cv_seconds": elapsed,
            }
        )

    best_baseline = max(comparisons, key=lambda row: row["cv_f1_mean"])
    winner_name = best_baseline["model"]
    tuner = GridSearchCV(
        pipelines[winner_name],
        param_grid=_tuning_grid(winner_name),
        scoring=scoring,
        cv=folds,
        n_jobs=1,
        refit="f1",
        return_train_score=False,
    )
    tuning_started = perf_counter()
    tuner.fit(train_x, train_y)
    tuned_cv_seconds = perf_counter() - tuning_started
    comparisons.append(
        {
            "model": f"{winner_name} (tuned)",
            "stage": "tuned",
            "model_complexity": _complexity_description(
                winner_name,
                stage="tuned",
                params=tuner.best_params_,
            ),
            "cv_f1_mean": float(tuner.best_score_),
            "cv_f1_std": float(tuner.cv_results_["std_test_f1"][tuner.best_index_]),
            "cv_accuracy_mean": float(
                tuner.cv_results_["mean_test_accuracy"][tuner.best_index_]
            ),
            "cv_precision_mean": float(
                tuner.cv_results_["mean_test_precision"][tuner.best_index_]
            ),
            "cv_recall_mean": float(
                tuner.cv_results_["mean_test_recall"][tuner.best_index_]
            ),
            "cv_roc_auc_mean": float(
                tuner.cv_results_["mean_test_roc_auc"][tuner.best_index_]
            ),
            "cv_fit_seconds": float(
                tuner.cv_results_["mean_fit_time"][tuner.best_index_]
            ),
            "total_cv_seconds": tuned_cv_seconds,
            "best_parameters": tuner.best_params_,
        }
    )

    tuned_wins = float(tuner.best_score_) >= float(best_baseline["cv_f1_mean"])
    selected_pipeline = (
        tuner.best_estimator_ if tuned_wins else pipelines[winner_name]
    )
    calibrated_model = CalibratedClassifierCV(
        estimator=selected_pipeline,
        method="sigmoid",
        cv=folds,
        ensemble=False,
    )
    calibrated_model.fit(train_x, train_y)

    # This is the single final holdout evaluation; model selection used training CV only.
    probabilities = calibrated_model.predict_proba(test_x)[:, 1]
    predictions = (probabilities >= 0.5).astype("int8")
    matrix = confusion_matrix(test_y, predictions, labels=[0, 1])
    observed_fraction, mean_probability = calibration_curve(
        test_y,
        probabilities,
        n_bins=10,
        strategy="quantile",
    )
    test_metrics = {
        "accuracy": float(accuracy_score(test_y, predictions)),
        "precision": float(precision_score(test_y, predictions, zero_division=0)),
        "recall": float(recall_score(test_y, predictions, zero_division=0)),
        "f1": float(f1_score(test_y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(test_y, probabilities)),
        "brier_score": float(brier_score_loss(test_y, probabilities)),
        "confusion_matrix": matrix.tolist(),
        "classification_report": classification_report(
            test_y,
            predictions,
            output_dict=True,
            zero_division=0,
        ),
        "calibration_curve": {
            "mean_predicted_probability": [float(x) for x in mean_probability],
            "observed_positive_fraction": [float(y) for y in observed_fraction],
        },
        "false_positives": int(matrix[0, 1]),
        "false_negatives": int(matrix[1, 0]),
    }

    error_frame = test_x.copy()
    error_frame["actual"] = test_y.to_numpy()
    error_frame["predicted"] = predictions
    error_frame["lead_time_group"] = pd.cut(
        error_frame["lead_time"],
        [-1, 7, 30, 90, 180, 365, math.inf],
        labels=["0-7", "8-30", "31-90", "91-180", "181-365", "366+"],
    )

    def summarize_errors(column: str) -> list[dict[str, Any]]:
        summaries = []
        for group, subset in error_frame.groupby(column, observed=False, dropna=False):
            actual_cancellations = int((subset["actual"] == 1).sum())
            false_negatives = int(
                ((subset["actual"] == 1) & (subset["predicted"] == 0)).sum()
            )
            false_positives = int(
                ((subset["actual"] == 0) & (subset["predicted"] == 1)).sum()
            )
            summaries.append(
                {
                    "group": str(group),
                    "bookings": int(len(subset)),
                    "false_negatives": false_negatives,
                    "false_positives": false_positives,
                    "cancellation_recall": (
                        float(1 - false_negatives / actual_cancellations)
                        if actual_cancellations
                        else None
                    ),
                }
            )
        return sorted(
            (row for row in summaries if row["bookings"] >= 100),
            key=lambda row: (
                row["cancellation_recall"]
                if row["cancellation_recall"] is not None
                else 1
            ),
        )

    error_analysis = {
        "threshold": 0.5,
        "by_market_segment": summarize_errors("market_segment"),
        "by_city": summarize_errors("city"),
        "by_lead_time_group": summarize_errors("lead_time_group"),
        "interpretation": (
            "Group-level cancellation recall can vary with sample composition. "
            "Groups are descriptive slices, not causal explanations."
        ),
    }

    importance = permutation_importance(
        calibrated_model,
        test_x,
        test_y,
        scoring="f1",
        n_repeats=3,
        random_state=42,
        n_jobs=1,
        max_samples=min(2000, len(test_x)),
    )
    global_importance = [
        {"feature": FEATURE_COLUMNS[index], "importance_mean": float(value)}
        for index, value in enumerate(importance.importances_mean)
    ]
    global_importance.sort(key=lambda row: row["importance_mean"], reverse=True)

    baseline_values = {}
    for column in NUMERIC_FEATURES:
        baseline_values[column] = float(train_x[column].median())
    for column in CATEGORICAL_FEATURES:
        modes = train_x[column].mode(dropna=True)
        baseline_values[column] = str(modes.iloc[0]) if not modes.empty else "Unknown"
    local_row = test_x.iloc[[0]].copy()
    local_probability = float(calibrated_model.predict_proba(local_row)[:, 1][0])
    local_effects = []
    for feature in FEATURE_COLUMNS:
        perturbed = local_row.copy()
        perturbed.loc[:, feature] = baseline_values[feature]
        changed_probability = float(calibrated_model.predict_proba(perturbed)[:, 1][0])
        local_effects.append(
            {
                "feature": feature,
                "baseline_value": baseline_values[feature],
                "observed_value": local_row.iloc[0][feature],
                "probability_change": local_probability - changed_probability,
            }
        )
    local_effects.sort(key=lambda row: abs(row["probability_change"]), reverse=True)

    result: dict[str, Any] = {
        "dataset": {
            "source_file": csv_path.name,
            "rows_before_cleaning": int(len(raw)),
            "rows_after_cleaning": int(len(data)),
            "features": FEATURE_COLUMNS,
            "target": "is_canceled",
            "class_counts": {
                str(int(key)): int(value) for key, value in target.value_counts().sort_index().items()
            },
            "class_rate": float(target.mean()),
            "train_rows": int(len(train_x)),
            "test_rows": int(len(test_x)),
        },
        "cleaning": cleaning_audit,
        "model_comparison": comparisons,
        "selection": {
            "selected_baseline": winner_name,
            "selected_candidate": (
                f"{winner_name} (tuned)" if tuned_wins else winner_name
            ),
            "tuned_parameters": tuner.best_params_,
            "selection_metric": "3-fold mean F1 on training data",
            "final_model": (
                "Sigmoid-calibrated tuned estimator"
                if tuned_wins
                else "Sigmoid-calibrated default estimator"
            ),
            "tuned_candidate_selected": tuned_wins,
        },
        "test_metrics": test_metrics,
        "error_analysis": error_analysis,
        "global_explanation": global_importance,
        "local_explanation": {
            "method": "one-feature-at-a-time baseline perturbation",
            "interpretation": (
                "Probability change versus replacing one feature with its training-set "
                "median or most frequent value. These are associations, not causal effects, "
                "and do not add up to the prediction."
            ),
            "predicted_cancellation_score": local_probability,
            "reference_example": {
                feature: (
                    value.item() if isinstance(value, np.generic) else value
                )
                for feature, value in local_row.iloc[0].to_dict().items()
            },
            "feature_effects": local_effects,
        },
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "artifact_version": 1,
        "model": calibrated_model,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "baseline_values": baseline_values,
        "global_importance": global_importance,
        "selection": result["selection"],
        "test_metrics": test_metrics,
    }
    joblib.dump(artifact, model_path, compress=3)
    report_path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
            default=lambda value: (
                value.item() if isinstance(value, np.generic) else str(value)
            ),
        ),
        encoding="utf-8",
    )
    return result


def load_model_artifact(path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Saved HotelSigns model not found at {path}. "
            "Run `python -m scripts.train_model` first."
        )
    try:
        artifact = joblib.load(path)
    except (OSError, EOFError, ImportError, AttributeError, pickle.UnpicklingError) as error:
        raise ValueError(f"Unable to load the saved HotelSigns model at {path}: {error}") from error
    required_keys = {"model", "feature_columns", "baseline_values"}
    if not isinstance(artifact, dict) or not required_keys.issubset(artifact):
        raise ValueError(f"Model artifact at {path} has an unsupported structure.")
    return artifact


def _validated_features(record: dict[str, Any]) -> pd.DataFrame:
    missing = [column for column in SOURCE_FEATURES if column not in record]
    if missing:
        raise ValueError(f"Missing required input fields: {', '.join(missing)}")
    row = pd.DataFrame([{column: record[column] for column in SOURCE_FEATURES}])
    for column in NUMERIC_FEATURES:
        if column not in row:
            continue
        row[column] = pd.to_numeric(row[column], errors="coerce")
        value = row.at[0, column]
        if pd.isna(value) or not np.isfinite(value):
            raise ValueError(f"{column.replace('_', ' ').title()} must be a finite number.")
        lower, upper = INPUT_RANGES[column]
        if value < lower or value > upper:
            raise ValueError(
                f"{column.replace('_', ' ').title()} must be between {lower} and {upper}."
            )
        if column not in {"adr"} and not float(value).is_integer():
            raise ValueError(f"{column.replace('_', ' ').title()} must be a whole number.")
    if row.loc[0, ["adults", "children", "babies"]].sum() <= 0:
        raise ValueError("At least one guest is required.")
    for column in CATEGORICAL_FEATURES:
        value = row.at[0, column]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{column.replace('_', ' ').title()} is required.")
        row[column] = value.strip()
    row["total_guests"] = row[["adults", "children", "babies"]].sum(axis=1)
    row["total_stay_nights"] = row[
        ["stays_in_weekend_nights", "stays_in_week_nights"]
    ].sum(axis=1)
    return row[FEATURE_COLUMNS]


def predict_and_explain(
    artifact: dict[str, Any],
    record: dict[str, Any],
    top_n: int = 6,
) -> dict[str, Any]:
    """Predict and return model-agnostic baseline contrasts for one valid booking."""
    features = _validated_features(record)
    expected = artifact["feature_columns"]
    if list(features.columns) != list(expected):
        raise ValueError("Input schema does not match the saved HotelSigns model.")

    model = artifact["model"]
    score = float(model.predict_proba(features)[:, 1][0])
    baseline = artifact["baseline_values"]
    effects = []
    for column in expected:
        perturbed = features.copy()
        perturbed.loc[:, column] = baseline[column]
        baseline_score = float(model.predict_proba(perturbed)[:, 1][0])
        effects.append(
            {
                "feature": column,
                "observed_value": features.iloc[0][column],
                "baseline_value": baseline[column],
                "score_change": score - baseline_score,
            }
        )
    effects.sort(key=lambda item: abs(item["score_change"]), reverse=True)
    return {
        "cancellation_score": score,
        "explanation_method": "one-feature-at-a-time baseline perturbation",
        "feature_effects": effects[:top_n],
        "score_label": "calibrated cancellation score",
    }
