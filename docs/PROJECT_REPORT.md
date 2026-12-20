# HotelSigns — Hotel Booking Cancellation Prediction

## Executive summary

HotelSigns is an end-to-end classification project for estimating whether a hotel booking
will be canceled. The selected model is a sigmoid-calibrated Random Forest pipeline
containing imputation, scaling, categorical encoding, feature engineering, and the fitted
classifier. On the untouched stratified test split it achieved accuracy **82.9%**,
precision **82.5%**, recall **68.6%**, F1 **0.749**,
ROC-AUC **0.887**, and Brier score **0.123**.

## 1. Problem definition and data understanding

- **Problem:** identify cancellation exposure early enough to support planning and follow-up.
- **Intended users:** hotel revenue-management and operations teams.
- **ML task:** supervised binary classification; target `is_canceled` (1 = canceled).
- **Measurable success:** compare three baselines using stratified 3-fold CV and F1, tune
  only on training folds, then report F1, accuracy, precision, recall, ROC-AUC, confusion
  matrix and Brier score once on a held-out test partition.
- **Dataset:** `hotel_bookings_updated_2024.csv`, **119,390 rows × 33 columns** before cleaning.
  The target cancellation rate is **37.0%**.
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

The CSV has `119,390` records and `33` columns. Exact duplicate count:
**0**. Target counts: non-canceled **75,166**,
canceled **44,224**. The target is moderately imbalanced,
so F1, recall, precision and ROC-AUC are reported alongside accuracy.

## 2. Data cleaning

| Quality check | Evidence | Action |
|---|---:|---|
| Exact duplicate rows | 0 | None removed |
| Missing `children` | 4 | Filled with zero (missing count treated as no recorded child) |
| Missing `country` | 488 (0.41%) | Excluded from model features |
| Missing `agent` | 16,340 (13.69%) | Excluded (identifier/high-cardinality) |
| Missing `company` | 112,593 (94.31%) | Excluded (94% missing) |
| Negative ADR | 1 | Removed as invalid price |
| Zero-guest bookings | 180 | Removed as invalid bookings |
| Other negative model counts | 0 | Set missing and imputed within training folds |

Cleaning retained **119,209 rows** from **119,390**. Feature-field missing values
remaining after the documented child-count treatment are handled by median (numeric) or
most-frequent (categorical) imputers fitted inside each training pipeline, never on the
test data. Outlier review used the 1.5×IQR rule:

- `lead_time`: 2,981 IQR outliers (2.50%). Kept as potentially valid long-tail bookings.
- `adr`: 3,864 IQR outliers (3.24%). Kept as potentially valid long-tail bookings.
- `stays_in_weekend_nights`: 258 IQR outliers (0.22%). Kept as potentially valid long-tail bookings.
- `stays_in_week_nights`: 3,330 IQR outliers (2.79%). Kept as potentially valid long-tail bookings.

These are long-tail booking observations; they were retained because the fields are
plausible operational values and no domain rule supports capping them. Tree models do
not require a skew correction; the numeric scaler is fitted in the training pipeline for
the logistic-regression baseline.

## 3. Exploratory data analysis

Figures are saved under `reports/figures/`; each plot is interpreted below.

### Univariate

- `target_distribution.png`: cancellation is **37.0%** of the
  source data, making a single accuracy figure insufficient.
- `numeric_distributions.png`: lead time, ADR, and stay duration have long right tails.
  Sample skewness: lead time **1.35**, ADR **10.53**,
  week-night stay duration **2.86**.
- `boxplot_spread.png` compares lead-time and ADR spread by cancellation outcome;
  fliers are hidden for readability and outlier counts are documented above.
- `deposit_type_counts.png` shows the count imbalance across an important categorical
  input; `lead_time_adr_scatter.png` samples a numerical feature relationship by target.
- Deposit-type frequencies are highly uneven: refundable bookings total only
  **162**, so their observed cancellation rate
  (**22.2%**) is less stable than the large groups.

### Bivariate and multivariate findings

1. **Deposit policy is strongly associated with cancellation:** the `Non Refund` group
   cancels at **99.4%** (n=14,587),
   versus **28.4%** for `No Deposit`
   (n=104,641). This is a descriptive association
   and may reflect how policies are assigned, not a causal effect.
2. **Longer booking lead time aligns with higher cancellation:** bookings made 0–7 days
   ahead cancel at **9.6%**, compared with
   **67.7%** for bookings 366+ days ahead (n=3,148).
   Consider lead time in risk review, while noting that the longest band is smaller.
3. **Hotel type has different observed cancellation rates:** City Hotel records cancel at
   **41.7%** (n=79,330)
   and Resort Hotel records at **27.8%**
   (n=40,060). Segment mix may explain part of
   this gap; city itself is not a causal factor.
4. **Market-segment variation and rare categories:** `Groups` cancels at
   **61.1%** (n=19,811);
   the `Undefined` category has only **2** records.
   `OneHotEncoder(min_frequency=20)` groups rare categories and ignores unseen values.
- `correlation_heatmap.png` shows Pearson correlations among numeric predictors and the
  target. Engineered `total_guests` and `total_stay_nights` are deterministic sums of
  component fields; this multicollinearity is documented. Tree-based selection is not
  coefficient-sensitive to it, and regularization is used for the linear baseline.

## 4. Data preprocessing

- **Split:** stratified 80/20 train/test split with seed 42. The held-out test set has
  **23,842** rows and is not used for model selection.
- **Inputs:** 25 fields, listed in the saved model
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
`n_estimators=80`,
`max_depth ∈ {18, None}`, and `min_samples_leaf ∈ {4, 8}`.

| Candidate | Model complexity | CV F1 mean ± SD | CV accuracy | CV precision | CV recall | CV ROC-AUC | Mean fit seconds/fold |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Linear classifier; maximum 1,000 solver iterations | 0.679 ± 0.001 | 0.802 | 0.854 | 0.563 | 0.832 | 1.90 |
| Decision Tree | Single decision tree; default depth | 0.687 ± 0.001 | 0.766 | 0.682 | 0.693 | 0.751 | 2.15 |
| Random Forest | 100 decision trees; default depth | 0.731 ± 0.002 | 0.824 | 0.844 | 0.645 | 0.880 | 3.03 |
| Random Forest (tuned) | Random Forest; tuned parameters {'classifier__max_depth': None, 'classifier__min_samples_leaf': 4, 'classifier__n_estimators': 80} | 0.725 ± 0.003 | 0.823 | 0.853 | 0.631 | 0.882 | 2.57 |

The tuned candidate was **not selected**: its training-CV F1
(0.725) was below the default Random Forest
(0.731). The final model therefore uses the default
100-tree Random Forest, wrapped in sigmoid calibration. This follows validation
evidence rather than choosing a tuned model automatically.

### Final held-out test metrics

| Accuracy | Precision | Recall | F1 | ROC-AUC | Brier |
|---:|---:|---:|---:|---:|---:|
| 0.829 | 0.825 | 0.686 | 0.749 | 0.887 | 0.123 |

Confusion matrix (rows = actual 0/1; columns = predicted 0/1):

| | Predicted not canceled | Predicted canceled |
|---|---:|---:|
| Actual not canceled | 13,715 | 1,287 |
| Actual canceled | 2,780 | 6,060 |

Error analysis at threshold 0.5 found **1,287 false positives**
and **2,780 false negatives**. The false-negative share among
actual cancellations is **31.4%**. A manager prioritizing cancellation discovery
may prefer a lower decision threshold, but changing it requires validation against
business costs and should not be inferred from this report.

Lowest cancellation recall by market segment (groups with at least 100 test bookings):

- `Complementary` market segment: cancellation recall 6.7% (n=154, false negatives=14).
- `Direct` market segment: cancellation recall 13.6% (n=2,544, false negatives=318).
- `Corporate` market segment: cancellation recall 53.0% (n=1,078, false negatives=95).

Lead-time groups with the weakest recall:

- `0-7` lead-time group: cancellation recall 18.5% (n=3,900).
- `8-30` lead-time group: cancellation recall 44.7% (n=3,751).
- `31-90` lead-time group: cancellation recall 61.6% (n=5,934).

These slices highlight where errors concentrate in this split. They are descriptive and
should be monitored for future data shifts.

The sigmoid-calibrated score has a held-out Brier score of **0.123**.
The reliability plot compares binned mean scores with observed cancellation fractions.
Calibration is imperfect and scores are not guarantees.

## 9. Explainable AI

- **Global:** permutation importance shuffles one original input at a time and measures
  the F1 decrease on a 2,000-row sample from the held-out test set:

- `deposit_type`: mean F1 decrease 0.186 when permuted.
- `market_segment`: mean F1 decrease 0.090 when permuted.
- `total_of_special_requests`: mean F1 decrease 0.076 when permuted.
- `customer_type`: mean F1 decrease 0.055 when permuted.
- `lead_time`: mean F1 decrease 0.054 when permuted.

- **Local:** a one-feature-at-a-time baseline perturbation compares an individual booking
  with the training median or most-frequent value for each field:

- `total_of_special_requests` = 2.0: score change -44.7% versus the training baseline.
- `arrival_date_day_of_month` = 28: score change +10.6% versus the training baseline.
- `adr` = 156.0: score change +7.8% versus the training baseline.
- `total_stay_nights` = 1.0: score change +6.8% versus the training baseline.
- `city` = Chandigarh: score change +5.8% versus the training baseline.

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
- PDF report: `docs/HotelSigns_Project_Report.pdf`, with the key evidence figures.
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
