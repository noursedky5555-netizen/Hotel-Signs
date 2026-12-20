"""Build the reproducible report, EDA figures, notebook, demo guide, and slide deck."""

from __future__ import annotations

import json
import math
import uuid
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

from app.training import DEFAULT_DATA_PATH, clean_model_data


ROOT = Path(__file__).resolve().parents[1]
REPORT_FILE = ROOT / "reports" / "model_evaluation.json"
FIGURES = ROOT / "reports" / "figures"
REPORT_PATH = ROOT / "docs" / "PROJECT_REPORT.md"
DEMO_PATH = ROOT / "docs" / "DEMO.md"
PRESENTATION_PATH = ROOT / "presentation" / "HotelSigns_Project.pptx"
NOTEBOOK_PATH = ROOT / "notebook" / "HotelSigns_Analysis.ipynb"
LOGO_PATH = ROOT / "assets" / "logo.png"
DARK_LOGO_PATH = ROOT / "assets" / "logo_dark.png"

INK = RGBColor(25, 51, 47)
TEAL = RGBColor(31, 118, 107)
CORAL = RGBColor(201, 95, 74)
PAPER = RGBColor(238, 243, 239)
MUTED = RGBColor(99, 116, 109)
WHITE = RGBColor(255, 255, 255)
TEAM = [
    ("Nour Eldin Yasser Mahmoud", "692400778"),
    ("Nancy hussein", "692400618"),
    ("Seril gamal", "692400587"),
    ("Omar Ahmed Seif", "692400416"),
    ("Mohamed Ahmed Ali", "692400656"),
]
CHART_TEAL = "#1f766b"
CHART_CORAL = "#c95f4a"


def _save_figure(name: str) -> Path:
    target = FIGURES / name
    target.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(target, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()
    return target


def _eda_values(raw: pd.DataFrame, cleaned: pd.DataFrame) -> dict:
    hotel_type = raw["hotel"].astype(str).str.split(" - ").str[0]
    hotel_rates = raw.assign(hotel_type=hotel_type).groupby("hotel_type")[
        "is_canceled"
    ].agg(rate="mean", bookings="size")
    lead_bins = pd.cut(
        raw["lead_time"],
        [-1, 7, 30, 90, 180, 365, math.inf],
        labels=["0-7", "8-30", "31-90", "91-180", "181-365", "366+"],
    )
    lead_rates = raw.groupby(lead_bins, observed=False)["is_canceled"].agg(
        rate="mean",
        bookings="size",
    )
    deposit_rates = raw.groupby("deposit_type")["is_canceled"].agg(
        rate="mean",
        bookings="size",
    )
    market_rates = raw.groupby("market_segment")["is_canceled"].agg(
        rate="mean",
        bookings="size",
    )
    iqr_outliers = {}
    for column in [
        "lead_time",
        "adr",
        "stays_in_weekend_nights",
        "stays_in_week_nights",
    ]:
        values = pd.to_numeric(cleaned[column], errors="coerce").dropna()
        q1, q3 = values.quantile([0.25, 0.75])
        spread = q3 - q1
        outliers = (values < q1 - 1.5 * spread) | (values > q3 + 1.5 * spread)
        iqr_outliers[column] = {
            "count": int(outliers.sum()),
            "percent": float(outliers.mean() * 100),
            "q1": float(q1),
            "q3": float(q3),
        }
    return {
        "hotel_rates": hotel_rates,
        "lead_rates": lead_rates,
        "deposit_rates": deposit_rates,
        "market_rates": market_rates,
        "iqr_outliers": iqr_outliers,
    }


def _build_figures(raw: pd.DataFrame, cleaned: pd.DataFrame, results: dict) -> dict[str, Path]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    values = _eda_values(raw, cleaned)
    figures = {}

    counts = raw["is_canceled"].value_counts().reindex([0, 1])
    plt.figure(figsize=(7, 4))
    plt.bar(["Completed", "Canceled"], counts.values, color=[CHART_TEAL, CHART_CORAL])
    plt.ylabel("Bookings")
    plt.title("Booking outcome distribution")
    for index, value in enumerate(counts.values):
        plt.text(index, value, f"{value:,}", ha="center", va="bottom")
    figures["target"] = _save_figure("target_distribution.png")

    numeric = ["lead_time", "adr", "total_stay_nights"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, column in zip(axes, numeric):
        axis.hist(cleaned[column].dropna(), bins=40, color=CHART_TEAL, alpha=0.85)
        axis.set_title(column.replace("_", " ").title())
        axis.set_ylabel("Bookings")
    fig.suptitle("Univariate numerical distributions")
    figures["distributions"] = _save_figure("numeric_distributions.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, column in zip(axes, ["lead_time", "adr"]):
        samples = [
            cleaned.loc[cleaned["is_canceled"] == label, column].dropna()
            for label in [0, 1]
        ]
        axis.boxplot(samples, showfliers=False)
        axis.set_xticks([1, 2], ["Not canceled", "Canceled"])
        axis.set_title(column.replace("_", " ").title())
    fig.suptitle("Numeric spread by booking outcome (outliers hidden for legibility)")
    figures["boxplot"] = _save_figure("boxplot_spread.png")

    deposit_counts = raw["deposit_type"].value_counts()
    plt.figure(figsize=(7, 4))
    plt.bar(
        deposit_counts.index.astype(str),
        deposit_counts.values,
        color=CHART_TEAL,
    )
    plt.ylabel("Bookings")
    plt.title("Booking count by deposit type")
    figures["deposit_counts"] = _save_figure("deposit_type_counts.png")

    deposit = values["deposit_rates"].sort_values("rate")
    plt.figure(figsize=(8, 4.5))
    plt.barh(deposit.index.astype(str), deposit["rate"] * 100, color=CHART_CORAL)
    plt.xlabel("Cancellation rate (%)")
    plt.title("Cancellation rate by deposit type")
    figures["deposit"] = _save_figure("deposit_cancellation_rate.png")

    lead = values["lead_rates"]
    plt.figure(figsize=(8, 4.5))
    plt.plot(lead.index.astype(str), lead["rate"] * 100, marker="o", color=CHART_TEAL)
    plt.ylabel("Cancellation rate (%)")
    plt.xlabel("Lead-time group (days)")
    plt.title("Cancellation rate by booking lead time")
    plt.grid(axis="y", alpha=0.25)
    figures["lead"] = _save_figure("lead_time_cancellation_rate.png")

    hotels = values["hotel_rates"].sort_values("rate")
    plt.figure(figsize=(7, 4.5))
    plt.bar(hotels.index.astype(str), hotels["rate"] * 100, color=[CHART_TEAL, CHART_CORAL])
    plt.ylabel("Cancellation rate (%)")
    plt.title("Cancellation rate by hotel type")
    figures["hotel"] = _save_figure("hotel_type_cancellation_rate.png")

    scatter = cleaned.sample(min(5000, len(cleaned)), random_state=42)
    plt.figure(figsize=(8, 4.5))
    plt.scatter(
        scatter["lead_time"],
        scatter["adr"],
        c=scatter["is_canceled"],
        cmap="coolwarm",
        alpha=0.35,
        s=10,
    )
    plt.xlabel("Lead time (days)")
    plt.ylabel("ADR")
    plt.title("Lead time vs ADR (5,000-row sample; color = cancellation)")
    figures["scatter"] = _save_figure("lead_time_adr_scatter.png")

    corr_columns = [
        "is_canceled",
        "lead_time",
        "adr",
        "stays_in_weekend_nights",
        "stays_in_week_nights",
        "adults",
        "children",
        "total_of_special_requests",
        "previous_cancellations",
    ]
    correlation = cleaned[corr_columns].corr(numeric_only=True)
    plt.figure(figsize=(9, 7))
    image = plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(image, label="Pearson correlation")
    plt.xticks(range(len(corr_columns)), corr_columns, rotation=55, ha="right")
    plt.yticks(range(len(corr_columns)), corr_columns)
    for row in range(len(corr_columns)):
        for column in range(len(corr_columns)):
            plt.text(
                column,
                row,
                f"{correlation.iloc[row, column]:.2f}",
                ha="center",
                va="center",
                fontsize=7,
            )
    plt.title("Numeric feature and target correlations")
    figures["correlation"] = _save_figure("correlation_heatmap.png")

    comparisons = results["model_comparison"]
    plt.figure(figsize=(8, 4.5))
    labels = [row["model"] for row in comparisons]
    scores = [row["cv_f1_mean"] for row in comparisons]
    plt.barh(
        labels,
        scores,
        color=[
            CHART_TEAL if row["stage"] == "default" else CHART_CORAL
            for row in comparisons
        ],
    )
    plt.xlabel("Mean training cross-validation F1")
    plt.title("Default and tuned model comparison")
    figures["models"] = _save_figure("model_comparison.png")

    matrix = np.array(results["test_metrics"]["confusion_matrix"])
    plt.figure(figsize=(5.5, 4.5))
    image = plt.imshow(matrix, cmap="Blues")
    plt.colorbar(image, label="Bookings")
    plt.xticks([0, 1], ["Predicted not canceled", "Predicted canceled"], rotation=12)
    plt.yticks([0, 1], ["Actual not canceled", "Actual canceled"])
    for row in range(2):
        for column in range(2):
            plt.text(column, row, f"{matrix[row, column]:,}", ha="center", va="center")
    plt.title("Final held-out test confusion matrix")
    figures["confusion"] = _save_figure("confusion_matrix.png")

    global_importance = pd.DataFrame(results["global_explanation"]).head(10).sort_values(
        "importance_mean"
    )
    plt.figure(figsize=(8, 5))
    plt.barh(
        global_importance["feature"],
        global_importance["importance_mean"],
        color=CHART_TEAL,
    )
    plt.xlabel("Mean decrease in F1 when shuffled")
    plt.title("Global permutation importance")
    figures["importance"] = _save_figure("global_feature_importance.png")

    curve = results["test_metrics"]["calibration_curve"]
    plt.figure(figsize=(5.5, 5))
    plt.plot(
        curve["mean_predicted_probability"],
        curve["observed_positive_fraction"],
        marker="o",
        label="Held-out test bins",
        color=CHART_TEAL,
    )
    plt.plot([0, 1], [0, 1], linestyle="--", color=CHART_CORAL, label="Ideal calibration")
    plt.xlabel("Mean predicted score")
    plt.ylabel("Observed cancellation fraction")
    plt.title("Probability reliability")
    plt.legend()
    figures["calibration"] = _save_figure("calibration_curve.png")
    return figures


def _write_report(results: dict, raw: pd.DataFrame, cleaned: pd.DataFrame) -> None:
    values = _eda_values(raw, cleaned)
    audit = results["cleaning"]
    metrics = results["test_metrics"]
    comparisons = results["model_comparison"]
    outliers = values["iqr_outliers"]
    cv_table = "\n".join(
        "| {model} | {complexity} | {f1:.3f} ± {std:.3f} | {accuracy} | {precision} | {recall} | {auc} | {fit} |".format(
            model=row["model"],
            complexity=row["model_complexity"],
            f1=row["cv_f1_mean"],
            std=row["cv_f1_std"] or 0,
            accuracy=(
                f"{row['cv_accuracy_mean']:.3f}"
                if row["cv_accuracy_mean"] is not None
                else "—"
            ),
            precision=(
                f"{row['cv_precision_mean']:.3f}"
                if row["cv_precision_mean"] is not None
                else "—"
            ),
            recall=(
                f"{row['cv_recall_mean']:.3f}"
                if row["cv_recall_mean"] is not None
                else "—"
            ),
            auc=(
                f"{row['cv_roc_auc_mean']:.3f}"
                if row["cv_roc_auc_mean"] is not None
                else "—"
            ),
            fit=(
                f"{row['cv_fit_seconds']:.2f}"
                if row["cv_fit_seconds"] is not None
                else "—"
            ),
        )
        for row in comparisons
    )
    deposit = values["deposit_rates"]
    lead = values["lead_rates"]
    hotel = values["hotel_rates"]
    market = values["market_rates"].sort_values("rate", ascending=False)
    confusion = metrics["confusion_matrix"]
    fn_rate = metrics["false_negatives"] / max(1, int(confusion[1][0] + confusion[1][1]))
    segment_error_text = "\n".join(
        f"- `{row['group']}` market segment: cancellation recall "
        f"{row['cancellation_recall']:.1%} (n={row['bookings']:,}, "
        f"false negatives={row['false_negatives']:,})."
        for row in results["error_analysis"]["by_market_segment"][:3]
        if row["cancellation_recall"] is not None
    )
    lead_error_text = "\n".join(
        f"- `{row['group']}` lead-time group: cancellation recall "
        f"{row['cancellation_recall']:.1%} (n={row['bookings']:,})."
        for row in results["error_analysis"]["by_lead_time_group"][:3]
        if row["cancellation_recall"] is not None
    )
    top_global = results["global_explanation"][:5]
    top_local = results["local_explanation"]["feature_effects"][:5]
    missing_rows = raw.isna().sum().sort_values(ascending=False)
    missing_text = "\n".join(
        f"- `{column}`: {int(count):,} missing ({count / len(raw):.2%})"
        for column, count in missing_rows[missing_rows > 0].items()
    )
    outlier_text = "\n".join(
        f"- `{column}`: {item['count']:,} IQR outliers ({item['percent']:.2f}%). "
        "Kept as potentially valid long-tail bookings."
        for column, item in outliers.items()
    )
    global_text = "\n".join(
        f"- `{row['feature']}`: mean F1 decrease {row['importance_mean']:.3f} when permuted."
        for row in top_global
    )
    local_text = "\n".join(
        f"- `{row['feature']}` = {row['observed_value']}: score change "
        f"{row['probability_change']:+.1%} versus the training baseline."
        for row in top_local
    )
    report = f"""# HotelSigns — Hotel Booking Cancellation Prediction

## Executive summary

HotelSigns is an end-to-end classification project for estimating whether a hotel booking
will be canceled. The selected model is a sigmoid-calibrated Random Forest pipeline
containing imputation, scaling, categorical encoding, feature engineering, and the fitted
classifier. On the untouched stratified test split it achieved accuracy **{metrics['accuracy']:.1%}**,
precision **{metrics['precision']:.1%}**, recall **{metrics['recall']:.1%}**, F1 **{metrics['f1']:.3f}**,
ROC-AUC **{metrics['roc_auc']:.3f}**, and Brier score **{metrics['brier_score']:.3f}**.

## 1. Problem definition and data understanding

- **Problem:** identify cancellation exposure early enough to support planning and follow-up.
- **Intended users:** hotel revenue-management and operations teams.
- **ML task:** supervised binary classification; target `is_canceled` (1 = canceled).
- **Measurable success:** compare three baselines using stratified 3-fold CV and F1, tune
  only on training folds, then report F1, accuracy, precision, recall, ROC-AUC, confusion
  matrix and Brier score once on a held-out test partition.
- **Dataset:** `{DEFAULT_DATA_PATH.name}`, **{len(raw):,} rows × {raw.shape[1]} columns** before cleaning.
  The target cancellation rate is **{raw['is_canceled'].mean():.1%}**.
- **Source and license:** [Kaggle — Hotel Booking Reservation](https://www.kaggle.com/datasets/kundanbedmutha/hotel-booking-reservation),
  uploaded by Kundan Sagar Bedmutha and listed under **CC BY 4.0**. The Kaggle page describes
  the data as an updated/cleaned version of UCI Hotel Booking Demand. It does not document
  the collection method for this modified file; the CSV itself contains 2024 dates and
  city-coded hotel names, so provenance beyond the Kaggle description cannot be verified.
- **Identifiers and leakage:** `agent`, `company`, and `country` are excluded from model
  inputs; `reservation_status` and `reservation_status_date` describe the outcome and are
  excluded. `assigned_room_type`, `booking_changes`, and `required_car_parking_spaces`
  are also excluded as post-booking information. No direct personal identifiers are
  present in the selected feature set.
- **Limitations:** observational booking data; historical rates and categories may not
  generalize to other hotels, periods, or intervention policies. Associations do not
  establish causality.

### Data inspection

The CSV has `{raw.shape[0]:,}` records and `{raw.shape[1]}` columns. Exact duplicate count:
**{int(raw.duplicated().sum())}**. Target counts: non-canceled **{int((raw['is_canceled'] == 0).sum()):,}**,
canceled **{int((raw['is_canceled'] == 1).sum()):,}**. The target is moderately imbalanced,
so F1, recall, precision and ROC-AUC are reported alongside accuracy.

## 2. Data cleaning

| Quality check | Evidence | Action |
|---|---:|---|
| Exact duplicate rows | {audit['exact_duplicates_removed']:,} | None removed |
| Missing `children` | {audit['missing_children_filled_with_zero']:,} | Filled with zero (missing count treated as no recorded child) |
| Missing `country` | {int(raw['country'].isna().sum()):,} ({raw['country'].isna().mean():.2%}) | Excluded from model features |
| Missing `agent` | {int(raw['agent'].isna().sum()):,} ({raw['agent'].isna().mean():.2%}) | Excluded (identifier/high-cardinality) |
| Missing `company` | {int(raw['company'].isna().sum()):,} ({raw['company'].isna().mean():.2%}) | Excluded (94% missing) |
| Negative ADR | {audit['negative_adr_rows_removed']:,} | Removed as invalid price |
| Zero-guest bookings | {audit['zero_guest_rows_removed']:,} | Removed as invalid bookings |
| Other negative model counts | {sum(audit['negative_count_values_set_missing'].values()):,} | Set missing and imputed within training folds |

Cleaning retained **{len(cleaned):,} rows** from **{len(raw):,}**. Feature-field missing values
remaining after the documented child-count treatment are handled by median (numeric) or
most-frequent (categorical) imputers fitted inside each training pipeline, never on the
test data. Outlier review used the 1.5×IQR rule:

{outlier_text}

These are long-tail booking observations; they were retained because the fields are
plausible operational values and no domain rule supports capping them. Tree models do
not require a skew correction; the numeric scaler is fitted in the training pipeline for
the logistic-regression baseline.

## 3. Exploratory data analysis

Figures are saved under `reports/figures/`; each plot is interpreted below.

### Univariate

- `target_distribution.png`: cancellation is **{raw['is_canceled'].mean():.1%}** of the
  source data, making a single accuracy figure insufficient.
- `numeric_distributions.png`: lead time, ADR, and stay duration have long right tails.
  Sample skewness: lead time **{raw['lead_time'].skew():.2f}**, ADR **{raw['adr'].skew():.2f}**,
  week-night stay duration **{raw['stays_in_week_nights'].skew():.2f}**.
- `boxplot_spread.png` compares lead-time and ADR spread by cancellation outcome;
  fliers are hidden for readability and outlier counts are documented above.
- `deposit_type_counts.png` shows the count imbalance across an important categorical
  input; `lead_time_adr_scatter.png` samples a numerical feature relationship by target.
- Deposit-type frequencies are highly uneven: refundable bookings total only
  **{int(deposit.loc['Refundable', 'bookings']):,}**, so their observed cancellation rate
  (**{deposit.loc['Refundable', 'rate']:.1%}**) is less stable than the large groups.

### Bivariate and multivariate findings

1. **Deposit policy is strongly associated with cancellation:** the `Non Refund` group
   cancels at **{deposit.loc['Non Refund', 'rate']:.1%}** (n={int(deposit.loc['Non Refund', 'bookings']):,}),
   versus **{deposit.loc['No Deposit', 'rate']:.1%}** for `No Deposit`
   (n={int(deposit.loc['No Deposit', 'bookings']):,}). This is a descriptive association
   and may reflect how policies are assigned, not a causal effect.
2. **Longer booking lead time aligns with higher cancellation:** bookings made 0–7 days
   ahead cancel at **{lead.loc['0-7', 'rate']:.1%}**, compared with
   **{lead.loc['366+', 'rate']:.1%}** for bookings 366+ days ahead (n={int(lead.loc['366+', 'bookings']):,}).
   Consider lead time in risk review, while noting that the longest band is smaller.
3. **Hotel type has different observed cancellation rates:** City Hotel records cancel at
   **{hotel.loc['City Hotel', 'rate']:.1%}** (n={int(hotel.loc['City Hotel', 'bookings']):,})
   and Resort Hotel records at **{hotel.loc['Resort Hotel', 'rate']:.1%}**
   (n={int(hotel.loc['Resort Hotel', 'bookings']):,}). Segment mix may explain part of
   this gap; city itself is not a causal factor.
4. **Market-segment variation and rare categories:** `Groups` cancels at
   **{market.loc['Groups', 'rate']:.1%}** (n={int(market.loc['Groups', 'bookings']):,});
   the `Undefined` category has only **{int(market.loc['Undefined', 'bookings']):,}** records.
   `OneHotEncoder(min_frequency=20)` groups rare categories and ignores unseen values.
- `correlation_heatmap.png` shows Pearson correlations among numeric predictors and the
  target. Engineered `total_guests` and `total_stay_nights` are deterministic sums of
  component fields; this multicollinearity is documented. Tree-based selection is not
  coefficient-sensitive to it, and regularization is used for the linear baseline.

## 4. Data preprocessing

- **Split:** stratified 80/20 train/test split with seed 42. The held-out test set has
  **{results['dataset']['test_rows']:,}** rows and is not used for model selection.
- **Inputs:** {len(results['dataset']['features'])} fields, listed in the saved model
  artifact. `is_canceled` is the target and excluded from X.
- **Feature engineering:** `total_guests = adults + children + babies`;
  `total_stay_nights = weekend nights + week nights`.
- **Preprocessing:** median numeric imputation, standard scaling for numeric inputs,
  most-frequent categorical imputation, one-hot encoding with `handle_unknown='ignore'`
  and rare-category threshold 20. Each transformation is fit within training CV folds.
- **No class balancing:** the target split retains the original class ratio; scores and
  recall are reported explicitly rather than hiding class imbalance.

## 5–8. Model building, evaluation, tuning, and selection

All three baselines use the same schema and preprocessing. Three-fold stratified CV
uses only training data. The tuned Random Forest search explored
`n_estimators={results['selection']['tuned_parameters'].get('classifier__n_estimators')}`,
`max_depth ∈ {{18, None}}`, and `min_samples_leaf ∈ {{4, 8}}`.

| Candidate | Model complexity | CV F1 mean ± SD | CV accuracy | CV precision | CV recall | CV ROC-AUC | Mean fit seconds/fold |
|---|---|---:|---:|---:|---:|---:|---:|
{cv_table}

The tuned candidate was **not selected**: its training-CV F1
({comparisons[-1]['cv_f1_mean']:.3f}) was below the default Random Forest
({comparisons[2]['cv_f1_mean']:.3f}). The final model therefore uses the default
100-tree Random Forest, wrapped in sigmoid calibration. This follows validation
evidence rather than choosing a tuned model automatically.

### Final held-out test metrics

| Accuracy | Precision | Recall | F1 | ROC-AUC | Brier |
|---:|---:|---:|---:|---:|---:|
| {metrics['accuracy']:.3f} | {metrics['precision']:.3f} | {metrics['recall']:.3f} | {metrics['f1']:.3f} | {metrics['roc_auc']:.3f} | {metrics['brier_score']:.3f} |

Confusion matrix (rows = actual 0/1; columns = predicted 0/1):

| | Predicted not canceled | Predicted canceled |
|---|---:|---:|
| Actual not canceled | {confusion[0][0]:,} | {confusion[0][1]:,} |
| Actual canceled | {confusion[1][0]:,} | {confusion[1][1]:,} |

Error analysis at threshold 0.5 found **{metrics['false_positives']:,} false positives**
and **{metrics['false_negatives']:,} false negatives**. The false-negative share among
actual cancellations is **{fn_rate:.1%}**. A manager prioritizing cancellation discovery
may prefer a lower decision threshold, but changing it requires validation against
business costs and should not be inferred from this report.

Lowest cancellation recall by market segment (groups with at least 100 test bookings):

{segment_error_text}

Lead-time groups with the weakest recall:

{lead_error_text}

These slices highlight where errors concentrate in this split. They are descriptive and
should be monitored for future data shifts.

The sigmoid-calibrated score has a held-out Brier score of **{metrics['brier_score']:.3f}**.
The reliability plot compares binned mean scores with observed cancellation fractions.
Calibration is imperfect and scores are not guarantees.

## 9. Explainable AI

- **Global:** permutation importance shuffles one original input at a time and measures
  the F1 decrease on a 2,000-row sample from the held-out test set:

{global_text}

- **Local:** a one-feature-at-a-time baseline perturbation compares an individual booking
  with the training median or most-frequent value for each field:

{local_text}

These explanations show model sensitivity, not causal impact. Correlated fields can
share or mask importance, and the local changes do not sum to the final score.

## 10. Streamlit application and deployment

The **Cancellation Predictor** loads `models/hotelsigns_cancellation_pipeline.joblib`,
which contains the complete fitted preprocessing, calibrated model, input schema,
baseline reference values, evaluation summary, and global explanation data.
It validates required fields, numeric bounds, categorical values, and handles unseen
categories using the fitted encoder. It displays the calibrated score, global
permutation importance, and local baseline-perturbation explanation.

Run locally:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run main.py
```

Train and rebuild submission artifacts:

```powershell
python -m scripts.train_model
python -m scripts.build_submission
```

## 11. Final submission contents

- Organized Streamlit source: `app/`, `main.py`, and `scripts/`.
- Dataset provenance and license: `data/DATASET.md`.
- Requirements: `requirements.txt`.
- Written analysis: this report and `notebook/HotelSigns_Analysis.ipynb`.
- Comparison, error analysis, calibration, and XAI results: `reports/model_evaluation.json`
  and `reports/figures/`.
- Saved fitted pipeline: `models/hotelsigns_cancellation_pipeline.joblib`.
- Presentation/demo: `presentation/HotelSigns_Project.pptx` and `docs/DEMO.md`.
- App launch instructions: `README.md` and this report.

## References

- Bedmutha, K. S. (2025). *Hotel Booking Reservation*, Kaggle dataset, version 1.
  https://www.kaggle.com/datasets/kundanbedmutha/hotel-booking-reservation
- Kaggle dataset page lists the license as Creative Commons Attribution 4.0 International
  (CC BY 4.0): https://creativecommons.org/licenses/by/4.0/
- Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets.
  *Data in Brief*, 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")


def _add_text(
    slide,
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    size: int = 17,
    color: RGBColor = INK,
    bold: bool = False,
    align=PP_ALIGN.LEFT,
) -> None:
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.06)
    frame.margin_right = Inches(0.06)
    frame.margin_top = Inches(0.04)
    frame.margin_bottom = Inches(0.04)
    for index, line in enumerate(text.split("\n")):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = line
        paragraph.alignment = align
        paragraph.font.name = "Aptos"
        paragraph.font.size = Pt(size)
        paragraph.font.bold = bold
        paragraph.font.color.rgb = color
        paragraph.space_after = Pt(7)


def _add_title(slide, title: str, subtitle: str = "") -> None:
    _add_text(slide, title, 0.55, 0.28, 12.2, 0.55, size=27, color=INK, bold=True)
    if subtitle:
        _add_text(slide, subtitle, 0.58, 0.88, 12.1, 0.42, size=12, color=MUTED)


def _add_footer(slide, index: int) -> None:
    _add_text(slide, "HotelSigns  |  Hotel booking cancellation project", 0.55, 7.12, 9.2, 0.2, size=9, color=MUTED)
    _add_text(slide, f"{index:02d}", 12.15, 7.12, 0.55, 0.2, size=9, color=MUTED, align=PP_ALIGN.RIGHT)


def _add_content_slide(presentation: Presentation, title: str, subtitle: str = ""):
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = PAPER
    _add_title(slide, title, subtitle)
    _add_footer(slide, len(presentation.slides))
    return slide


def _add_picture(slide, path: Path, x: float, y: float, w: float, h: float) -> None:
    slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _add_table(slide, data: list[list[str]], x: float, y: float, w: float, h: float, font_size: int = 11):
    rows, columns = len(data), len(data[0])
    table = slide.shapes.add_table(
        rows,
        columns,
        Inches(x),
        Inches(y),
        Inches(w),
        Inches(h),
    ).table
    for row_index, row in enumerate(data):
        for column_index, value in enumerate(row):
            cell = table.cell(row_index, column_index)
            cell.text = value
            cell.margin_left = Inches(0.04)
            cell.margin_right = Inches(0.04)
            cell.margin_top = Inches(0.025)
            cell.margin_bottom = Inches(0.025)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = TEAL if row_index == 0 else (
                WHITE if row_index % 2 else PAPER
            )
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.name = "Aptos"
                paragraph.font.size = Pt(font_size)
                paragraph.font.bold = row_index == 0
                paragraph.font.color.rgb = WHITE if row_index == 0 else INK
    return table


def _write_presentation(
    results: dict,
    raw: pd.DataFrame,
    figures: dict[str, Path],
    values: dict,
) -> None:
    deck = Presentation()
    deck.slide_width = Inches(13.333)
    deck.slide_height = Inches(7.5)
    deck.core_properties.title = "HotelSigns — Hotel Booking Cancellation Prediction"
    deck.core_properties.author = "HotelSigns project team"
    deck.core_properties.subject = "End-to-end, explainable hotel booking cancellation classification"

    cover = deck.slides.add_slide(deck.slide_layouts[6])
    cover.background.fill.solid()
    cover.background.fill.fore_color.rgb = INK
    if DARK_LOGO_PATH.exists():
        _add_picture(cover, DARK_LOGO_PATH, 0.65, 0.6, 3.2, 0.8)
    elif LOGO_PATH.exists():
        _add_picture(cover, LOGO_PATH, 0.65, 0.6, 3.2, 0.8)
    _add_text(cover, "Hotel Booking\nCancellation Prediction", 0.75, 2.0, 7.3, 1.7, size=34, color=WHITE, bold=True)
    _add_text(cover, "End-to-end machine learning, evaluation, and explainability", 0.8, 3.85, 7.4, 0.55, size=18, color=RGBColor(197, 221, 212))
    _add_text(cover, "Project team", 0.85, 5.0, 2.2, 0.3, size=14, color=RGBColor(197, 221, 212), bold=True)
    team_text = "\n".join(f"{name}  |  {student_id}" for name, student_id in TEAM)
    _add_text(cover, team_text, 0.85, 5.35, 7.8, 1.45, size=13, color=WHITE)
    _add_text(cover, "HotelSigns", 9.6, 6.7, 2.8, 0.4, size=18, color=WHITE, bold=True, align=PP_ALIGN.RIGHT)

    slide = _add_content_slide(deck, "1. Problem definition & dataset", "Supervised binary classification: predict `is_canceled` from booking-time information.")
    _add_text(
        slide,
        f"• Business problem: cancellation uncertainty affects room availability and revenue planning.\n"
        f"• Users: hotel revenue-management and operations teams.\n"
        f"• Dataset: {len(raw):,} records × {raw.shape[1]} columns; cancellation prevalence {raw['is_canceled'].mean():.1%}.\n"
        "• Source: Kaggle Hotel Booking Reservation, CC BY 4.0; Kaggle describes an updated/cleaned UCI dataset.\n"
        "• Limitation: the modified file's collection method is not documented; its contents include 2024 dates and city-coded properties.\n"
        "• Success: select by training CV F1; use held-out test metrics and calibrated-score reliability.",
        0.7, 1.55, 6.0, 4.7, size=15,
    )
    _add_picture(slide, figures["target"], 7.0, 1.55, 5.5, 3.4)
    _add_text(slide, "Class balance: cancellation is substantial, so accuracy alone is not enough.", 7.1, 5.2, 5.3, 0.8, size=14, color=TEAL, bold=True)

    slide = _add_content_slide(deck, "2. Data cleaning & quality evidence", "Documented row-level corrections; learned imputation stays inside the model pipeline.")
    _add_table(
        slide,
        [
            ["Issue", "Evidence", "Decision"],
            ["Exact duplicates", f"{results['cleaning']['exact_duplicates_removed']:,}", "No records removed"],
            ["Missing children", f"{results['cleaning']['missing_children_filled_with_zero']:,}", "Fill with 0"],
            ["Missing agent / company", f"{raw['agent'].isna().sum():,} / {raw['company'].isna().sum():,}", "Exclude as ID/high-missingness"],
            ["Negative ADR", f"{results['cleaning']['negative_adr_rows_removed']:,}", "Remove invalid price"],
            ["Zero guests", f"{results['cleaning']['zero_guest_rows_removed']:,}", "Remove invalid booking"],
            ["Rows after cleaning", f"{results['cleaning']['rows_after']:,}", "from 119,390"],
        ],
        0.7, 1.5, 7.1, 4.8, 12,
    )
    _add_text(
        slide,
        "Missing `country` values are excluded from model inputs. Remaining model-input missing values are imputed using training-fold medians or modes. ADR, lead-time, and stay-duration IQR outliers were inspected and retained as plausible long-tail observations.",
        8.15, 1.7, 4.4, 3.8, size=16,
    )

    slide = _add_content_slide(deck, "3. Univariate EDA", "Target frequency, skew, spread, and rare categories.")
    _add_picture(slide, figures["distributions"], 0.6, 1.45, 7.4, 3.5)
    _add_picture(slide, figures["deposit"], 8.0, 1.45, 4.7, 3.5)
    _add_text(
        slide,
        f"Lead-time skew: {raw['lead_time'].skew():.2f}; ADR skew: {raw['adr'].skew():.2f}; week-night skew: {raw['stays_in_week_nights'].skew():.2f}. "
        f"The refundable category has only {int(values['deposit_rates'].loc['Refundable', 'bookings']):,} records, so interpret its rate cautiously.",
        0.75, 5.15, 11.6, 0.8, size=14,
    )

    slide = _add_content_slide(deck, "4. Bivariate & multivariate EDA", "Group comparisons are descriptive; correlation and model importance do not imply causation.")
    _add_picture(slide, figures["lead"], 0.65, 1.45, 5.8, 3.65)
    _add_picture(slide, figures["hotel"], 6.7, 1.45, 5.8, 3.65)
    _add_picture(slide, figures["correlation"], 0.85, 5.05, 4.0, 1.85)
    lead = values["lead_rates"]
    hotel = values["hotel_rates"]
    deposit = values["deposit_rates"]
    _add_text(
        slide,
        f"Evidence: 0–7 day lead-time bookings cancel at {lead.loc['0-7', 'rate']:.1%}; 366+ day bookings at {lead.loc['366+', 'rate']:.1%}. "
        f"Non Refund deposits cancel at {deposit.loc['Non Refund', 'rate']:.1%}; No Deposit at {deposit.loc['No Deposit', 'rate']:.1%}.",
        5.05, 5.3, 7.3, 1.1, size=14, color=INK,
    )

    slide = _add_content_slide(deck, "5. Preprocessing & leakage controls", "Consistent pipelines keep all learned transformations within training folds.")
    _add_text(
        slide,
        "• Target: `is_canceled`; stratified 80/20 train/test split (seed 42).\n"
        "• Engineered: `total_guests` and `total_stay_nights` from component counts.\n"
        "• Numeric: median imputation + standard scaling.\n"
        "• Categorical: most-frequent imputation + one-hot encoding; rare categories grouped at 20; unseen values ignored.\n"
        "• Excluded leakage: reservation status/date. Excluded post-booking fields: assigned room, booking changes, parking spaces.\n"
        "• Excluded identifiers/high-cardinality: agent, company, country.\n"
        "• No resampling; target ratio is retained and precision/recall are reported.",
        0.75, 1.55, 7.0, 4.9, size=16,
    )
    _add_text(
        slide,
        "Training rows\n95,367\n\nTest rows\n23,842\n\nTest set is held out from model selection.",
        8.35, 1.9, 3.8, 3.2, size=19, color=TEAL, bold=True,
    )

    slide = _add_content_slide(deck, "6. Three baseline models & tuning", "Three-fold stratified CV on training data; hyperparameter search also uses training folds only.")
    table_data = [["Model", "CV F1 ± SD", "Accuracy", "Precision", "Recall", "ROC-AUC"]]
    for row in results["model_comparison"]:
        table_data.append(
            [
                row["model"],
                f"{row['cv_f1_mean']:.3f} ± {row['cv_f1_std']:.3f}",
                f"{row['cv_accuracy_mean']:.3f}" if row["cv_accuracy_mean"] is not None else "—",
                f"{row['cv_precision_mean']:.3f}" if row["cv_precision_mean"] is not None else "—",
                f"{row['cv_recall_mean']:.3f}" if row["cv_recall_mean"] is not None else "—",
                f"{row['cv_roc_auc_mean']:.3f}" if row["cv_roc_auc_mean"] is not None else "—",
            ]
        )
    _add_table(slide, table_data, 0.6, 1.55, 12.1, 3.2, 11)
    _add_picture(slide, figures["models"], 1.1, 4.85, 6.5, 1.8)
    tuned = results["model_comparison"][-1]
    baseline = results["model_comparison"][2]
    _add_text(
        slide,
        f"Selection: default Random Forest ({baseline['cv_f1_mean']:.3f} CV F1). Tuned candidate "
        f"({tuned['cv_f1_mean']:.3f}) scored lower, so it was not selected. Grid: "
        f"{results['selection']['tuned_parameters']}.",
        7.8, 5.0, 4.6, 1.3, size=13,
    )

    slide = _add_content_slide(deck, "7. Final test evaluation & error analysis", "One untouched, stratified test evaluation after validation-based selection.")
    _add_picture(slide, figures["confusion"], 0.8, 1.55, 5.6, 4.3)
    metrics = results["test_metrics"]
    _add_text(
        slide,
        f"Accuracy  {metrics['accuracy']:.1%}\nPrecision {metrics['precision']:.1%}\nRecall    {metrics['recall']:.1%}\nF1        {metrics['f1']:.3f}\nROC-AUC   {metrics['roc_auc']:.3f}\nBrier     {metrics['brier_score']:.3f}",
        6.8, 1.65, 2.8, 4.2, size=19, color=INK,
    )
    _add_picture(slide, figures["calibration"], 9.6, 1.55, 3.0, 3.1)
    _add_text(
        slide,
        f"Threshold 0.5: {metrics['false_positives']:,} false positives; {metrics['false_negatives']:,} false negatives. "
        "Missed cancellations matter to revenue planning; thresholds should be chosen with business costs and validation.",
        6.7, 5.3, 5.6, 1.1, size=13,
    )
    weakest_segment = results["error_analysis"]["by_market_segment"][0]
    _add_text(
        slide,
        f"Weakest market-segment cancellation recall: {weakest_segment['group']} "
        f"({weakest_segment['cancellation_recall']:.1%}, n={weakest_segment['bookings']:,}).",
        0.9, 6.25, 11.6, 0.45, size=11, color=MUTED,
    )

    slide = _add_content_slide(deck, "8. Explainable AI — global behavior", "Permutation importance: shuffle one field and measure the held-out F1 decrease.")
    _add_picture(slide, figures["importance"], 0.85, 1.45, 7.5, 4.8)
    top = results["global_explanation"][:4]
    global_notes = "\n".join(
        f"• {row['feature']}: ΔF1 {row['importance_mean']:.3f}"
        for row in top
    )
    _add_text(
        slide,
        f"Most influential inputs:\n\n{global_notes}\n\n"
        "These are predictive associations. Correlated fields may share or mask their importance.",
        8.4, 1.85, 4.0, 3.8, size=16,
    )

    slide = _add_content_slide(deck, "9. Explainable AI — local behavior", "One-feature-at-a-time perturbation against the training-set median or most-frequent category.")
    local = results["local_explanation"]
    score = local["predicted_cancellation_score"]
    _add_text(
        slide,
        f"Reference test booking\nCalibrated score: {score:.1%}\n\n"
        + "\n".join(
            f"• {row['feature']} = {row['observed_value']}: "
            f"{row['probability_change']:+.1%} vs baseline"
            for row in local["feature_effects"][:6]
        ),
        0.8, 1.5, 6.0, 4.8, size=16,
    )
    _add_text(
        slide,
        "Interpretation limits\n\n"
        "The score change is model sensitivity when one input is replaced. It is not a causal effect, the changes are not additive, and interactions/correlated fields can alter the result. The application shows the same explanation for a user-entered booking.",
        7.2, 1.9, 4.8, 3.5, size=17, color=TEAL,
    )

    slide = _add_content_slide(deck, "10. Streamlit application & reproducibility", "The full preprocessing and calibrated model are saved and reloaded by the app.")
    _add_text(
        slide,
        "Application\n• Dashboard and EDA views\n• Validated cancellation input form\n• Calibrated score and local explanation\n• Global permutation importance and test reliability\n• Unknown categories accepted by the fitted encoder\n\n"
        "Run locally\n1. `python -m pip install -r requirements.txt`\n2. `python -m streamlit run main.py`\n\n"
        "Rebuild\n`python -m scripts.train_model`\n`python -m scripts.build_submission`\n\n"
        "The model artifact includes preprocessing, calibration, estimator, schema, and XAI reference data.",
        0.85, 1.55, 7.0, 5.1, size=16,
    )
    if LOGO_PATH.exists():
        _add_picture(slide, LOGO_PATH, 8.55, 2.0, 4.0, 1.0)
    _add_text(slide, "Local launch instructions are included; no hosted deployment is claimed.", 8.2, 5.25, 4.2, 0.65, size=14, color=MUTED)

    slide = _add_content_slide(deck, "11. Conclusions, limitations & team")
    _add_text(
        slide,
        "Key takeaways\n"
        f"• {values['deposit_rates'].loc['Non Refund', 'rate']:.1%} cancellation rate in Non Refund deposits.\n"
        f"• Lead-time groups range from {values['lead_rates'].loc['0-7', 'rate']:.1%} (0–7 days) to {values['lead_rates'].loc['366+', 'rate']:.1%} (366+ days).\n"
        f"• Selected Random Forest test F1: {metrics['f1']:.3f}; recall: {metrics['recall']:.1%}.\n\n"
        "Limitations\n"
        "• Historical observational dataset and undocumented update/collection process.\n"
        "• False negatives remain; no action should rely on score alone.\n"
        "• No causal claims; validation and calibration can drift across time/hotels.",
        0.7, 1.4, 6.0, 5.3, size=15,
    )
    team_table = [["Team member", "Student ID"]] + [[name, student_id] for name, student_id in TEAM]
    _add_table(slide, team_table, 7.0, 1.55, 5.5, 4.6, 13)

    deck.save(PRESENTATION_PATH)


def _nb_cell(cell_type: str, text: str) -> dict:
    return {
        "cell_type": cell_type,
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "source": text.splitlines(keepends=True),
        **({"outputs": [], "execution_count": None} if cell_type == "code" else {}),
    }


def _write_notebook() -> None:
    cells = [
        _nb_cell(
            "markdown",
            "# HotelSigns — Hotel booking cancellation analysis\n\n"
            "Reproducible inspection, cleaning evidence, exploratory analysis, and saved "
            "model results. The training pipeline is implemented in `app/training.py`; "
            "this notebook reads its report rather than retraining a model.\n\n"
            "Dataset source and license: [Kaggle Hotel Booking Reservation](https://www.kaggle.com/datasets/kundanbedmutha/hotel-booking-reservation), CC BY 4.0. See `data/DATASET.md`.",
        ),
        _nb_cell(
            "code",
            "from pathlib import Path\n"
            "import json\n"
            "import matplotlib.pyplot as plt\n"
            "import pandas as pd\n"
            "from app.training import DEFAULT_DATA_PATH, clean_model_data\n"
            "raw = pd.read_csv(DEFAULT_DATA_PATH)\n"
            "cleaned, cleaning_audit = clean_model_data(raw)\n"
            "print('Raw shape:', raw.shape)\n"
            "print('Cleaned shape:', cleaned.shape)\n"
            "print('Data types:\\n', raw.dtypes)\n"
            "print('Missing values:\\n', raw.isna().sum().sort_values(ascending=False).head(10))\n"
            "print('Exact duplicates:', raw.duplicated().sum())\n"
            "print('Cleaning audit:', cleaning_audit)",
        ),
        _nb_cell(
            "markdown",
            "## Target and univariate analysis\n\n"
            "The target is moderately imbalanced. Numeric histograms and boxplots expose "
            "long tails; IQR outliers are documented and retained when plausible.",
        ),
        _nb_cell(
            "code",
            "fig, axes = plt.subplots(1, 3, figsize=(14, 4))\n"
            "for ax, column in zip(axes, ['lead_time', 'adr', 'total_stay_nights']):\n"
            "    ax.hist(cleaned[column].dropna(), bins=40, color='#1f766b')\n"
            "    ax.set_title(column.replace('_', ' ').title())\n"
            "    ax.set_ylabel('Bookings')\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
            "fig, axes = plt.subplots(1, 2, figsize=(10, 4))\n"
            "for ax, column in zip(axes, ['lead_time', 'adr']):\n"
            "    samples = [cleaned.loc[cleaned.is_canceled == label, column].dropna() for label in [0, 1]]\n"
            "    ax.boxplot(samples, showfliers=False)\n"
            "    ax.set_xticks([1, 2], ['Not canceled', 'Canceled'])\n"
            "    ax.set_title(column.replace('_', ' ').title())\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
            "raw['is_canceled'].value_counts(normalize=True).rename('share')\n"
            "raw['deposit_type'].value_counts().plot(kind='bar', title='Bookings by deposit type')\n"
            "plt.show()",
        ),
        _nb_cell(
            "markdown",
            "## Bivariate and multivariate analysis\n\n"
            "Cancellation rates are grouped by deposit type, lead-time band, and hotel "
            "type. The correlation matrix helps inspect numeric relationships; association "
            "does not imply causation.",
        ),
        _nb_cell(
            "code",
            "lead_bins = pd.cut(raw['lead_time'], [-1, 7, 30, 90, 180, 365, float('inf')], labels=['0-7','8-30','31-90','91-180','181-365','366+'])\n"
            "print(raw.groupby('deposit_type')['is_canceled'].agg(['mean','size']).sort_values('mean', ascending=False))\n"
            "print(raw.groupby(lead_bins, observed=False)['is_canceled'].agg(['mean','size']))\n"
            "print(raw.assign(hotel_type=raw['hotel'].str.split(' - ').str[0]).groupby('hotel_type')['is_canceled'].agg(['mean','size']))\n"
            "cleaned.sample(min(5000, len(cleaned)), random_state=42).plot.scatter(x='lead_time', y='adr', c='is_canceled', colormap='coolwarm', alpha=0.35)\n"
            "plt.show()\n"
            "numeric = ['is_canceled','lead_time','adr','stays_in_weekend_nights','stays_in_week_nights','adults','children','total_of_special_requests','previous_cancellations']\n"
            "cleaned[numeric].corr(numeric_only=True).round(2)",
        ),
        _nb_cell(
            "markdown",
            "## Model comparison, reliability, and XAI\n\n"
            "The JSON is generated by the reproducible training script. Baselines and tuning "
            "use training folds; the reported test metrics come from the single untouched "
            "test split. Global permutation importance and local baseline perturbations "
            "describe predictive sensitivity, not causal effects.",
        ),
        _nb_cell(
            "code",
            "report_path = Path('reports/model_evaluation.json')\n"
            "results = json.loads(report_path.read_text(encoding='utf-8'))\n"
            "pd.DataFrame(results['model_comparison'])[['model','cv_f1_mean','cv_f1_std','cv_accuracy_mean','cv_precision_mean','cv_recall_mean','cv_roc_auc_mean']]\n"
            "print('Selected:', results['selection'])\n"
            "print('Final test metrics:', results['test_metrics'])\n"
            "print('Global importance:', results['global_explanation'][:10])\n"
            "print('Local example:', results['local_explanation'])",
        ),
        _nb_cell(
            "markdown",
            "## Limitations\n\n"
            "The Kaggle page does not describe the collection method for the modified file. "
            "Booking patterns, group rates, and model explanations are observational and may "
            "not generalize. The calibrated score can still be wrong and should not be treated "
            "as certainty.",
        ),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=1), encoding="utf-8")


def _write_demo_guide() -> None:
    DEMO_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEMO_PATH.write_text(
        """# HotelSigns demo guide

## 90-second walkthrough

1. Start the local app using the commands in the root README.
2. On **Dashboard**, show booking volume, cancellation rate, and the operational charts.
3. Open **EDA Insights** and point out the cancellation patterns by booking segment.
4. Open **Cancellation Predictor**, keep the example input or edit the booking details,
   then submit to display the calibrated cancellation score.
5. Review the per-booking baseline-perturbation explanation and global permutation
   importance; explain that both show model sensitivity, not causality.
6. Open **Model Performance** or `reports/PROJECT_REPORT.md` for the evaluation,
   confusion matrix, calibration evidence, and limitations.

The saved fitted pipeline lives at `models/hotelsigns_cancellation_pipeline.joblib`.
""",
        encoding="utf-8",
    )


def main() -> None:
    results = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
    raw = pd.read_csv(DEFAULT_DATA_PATH)
    cleaned, _audit = clean_model_data(raw)
    figures = _build_figures(raw, cleaned, results)
    values = _eda_values(raw, cleaned)
    _write_report(results, raw, cleaned)
    _write_presentation(results, raw, figures, values)
    _write_notebook()
    _write_demo_guide()
    print(f"Generated report: {REPORT_PATH}")
    print(f"Generated notebook: {NOTEBOOK_PATH}")
    print(f"Generated presentation: {PRESENTATION_PATH}")
    print(f"Generated {len(figures)} evidence figures in {FIGURES}")


if __name__ == "__main__":
    main()
