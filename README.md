<p align="center">
  <img src="assets/logo.png" alt="HotelSigns logo" width="280">
</p>

<h1 align="center">HotelSigns</h1>

<p align="center">
  <strong>Hotel booking analytics, cancellation prediction, and explainable ML.</strong><br>
  Explore booking patterns, compare models, and understand the factors behind a cancellation score.
</p>

<p align="center">
  <a href="https://github.com/noursedky5555-netizen/Hotel-Signs">
    <img alt="Project" src="https://img.shields.io/badge/Project-HotelSigns-1f766b?style=for-the-badge">
  </a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/App-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/ML-scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white">
</p>

<p align="center">
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-results">Results</a> ·
  <a href="#-explore-the-project">Explore the project</a> ·
  <a href="#-project-team">Team</a>
</p>

---

## At a glance

HotelSigns is an end-to-end classification project for estimating hotel booking
cancellation risk. It combines data cleaning, exploratory analysis, model selection,
calibrated scoring, explainability, and a Streamlit application.

<table>
  <tr>
    <td align="center"><strong>119,390</strong><br>source bookings</td>
    <td align="center"><strong>3</strong><br>baseline classifiers</td>
    <td align="center"><strong>0.749</strong><br>held-out test F1</td>
    <td align="center"><strong>0.887</strong><br>held-out test ROC-AUC</td>
  </tr>
</table>

## ✨ What you can do

- **Explore** booking volumes, cancellation patterns, and EDA visualizations.
- **Compare** Logistic Regression, Decision Tree, and Random Forest baselines with
  stratified cross-validation.
- **Inspect** the tuning results, held-out test metrics, confusion matrix, calibration,
  and error slices.
- **Estimate** a cancellation score with the saved, complete preprocessing and model pipeline.
- **Explain** global feature influence and local score sensitivity in plain language.

## 📊 Results

The final model is a sigmoid-calibrated Random Forest. Model selection used 3-fold
cross-validation on training data; the test set was held out until the final evaluation.
The tuned Random Forest scored lower on validation F1 than the default baseline, so the
default model was selected.

| Evaluation | Accuracy | Precision | Recall | F1 | ROC-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Held-out test | **82.9%** | **82.5%** | **68.6%** | **0.749** | **0.887** | **0.123** |

<p align="center">
  <img src="reports/figures/model_comparison.png" alt="Cross-validation F1 comparison" width="48%">
  <img src="reports/figures/confusion_matrix.png" alt="Held-out test confusion matrix" width="42%">
</p>

<details>
  <summary><strong>See the validation comparison and error analysis</strong></summary>

  | Candidate | CV F1 (mean ± SD) | CV accuracy | CV precision | CV recall | CV ROC-AUC |
  |---|---:|---:|---:|---:|---:|
  | Logistic Regression | 0.679 ± 0.001 | 0.802 | 0.854 | 0.563 | 0.832 |
  | Decision Tree | 0.687 ± 0.001 | 0.766 | 0.682 | 0.693 | 0.751 |
  | Random Forest | **0.731 ± 0.002** | 0.824 | 0.844 | 0.645 | 0.880 |
  | Random Forest (tuned) | 0.725 ± 0.003 | 0.823 | 0.853 | 0.631 | 0.882 |

  At a 0.5 threshold, the test set had **1,287 false positives** and **2,780 false
  negatives**. The calibrated score is useful as decision support, not as a guarantee.
  Review the [full report](docs/PROJECT_REPORT.md) for subgroup errors and calibration.
</details>

## 🔎 Explore the project

### Exploratory analysis

The analysis includes target and numerical distributions, boxplots and IQR outlier
checks, categorical counts, cancellation-rate group comparisons, numerical relationships,
and a correlation heatmap.

<p align="center">
  <img src="reports/figures/lead_time_cancellation_rate.png" alt="Cancellation rate by booking lead time" width="48%">
  <img src="reports/figures/global_feature_importance.png" alt="Global permutation importance" width="48%">
</p>

### Explainable predictions

- **Global:** permutation importance shows how much test F1 changes when a feature is shuffled.
- **Local:** one-feature-at-a-time baseline perturbations show how an individual score
  changes against typical training-set values.

These are model-sensitivity explanations, **not causal effects**. Correlated features can
share or mask importance, and local changes do not add up to the final score.

### Streamlit application

The app includes Dashboard, EDA Insights, Model Performance, Cancellation Predictor,
AI Assistant, and About pages. The predictor validates numeric ranges and required
fields; unseen categories are handled by the fitted encoder.

## 🚀 Quick start

From the project root:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run main.py
```

Open the local address printed by Streamlit, usually **http://localhost:8501**.
The optional Gemini assistant needs a `.streamlit/secrets.toml` API key; the dashboard,
saved model, and explanations work without it.

## 🧪 Reproduce the deliverables

```powershell
# Train, compare, tune, calibrate, and evaluate the cancellation model
python -m scripts.train_model

# Rebuild the written report, EDA figures, notebook, demo guide, and presentation
python -m scripts.build_submission

# Run the tests and quick saved-model validation
python -m pytest -q
python -m scripts.quick_validation
```

The fitted pipeline is saved at
[`models/hotelsigns_cancellation_pipeline.joblib`](models/hotelsigns_cancellation_pipeline.joblib);
evaluation details are in [`reports/model_evaluation.json`](reports/model_evaluation.json).

## 📁 Explore the files

| Path | What's inside |
|---|---|
| [`main.py`](main.py) | Streamlit entry point |
| [`app/`](app/) | Application pages, data handling, and model pipeline |
| [`data/DATASET.md`](data/DATASET.md) | Dataset source, attribution, license, and provenance notes |
| [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md) | Full workflow, results, errors, calibration, and XAI |
| [`docs/HotelSigns_Project_Report.pdf`](docs/HotelSigns_Project_Report.pdf) | Shareable PDF report with project evidence figures |
| [`docs/DEMO.md`](docs/DEMO.md) | Short app walkthrough |
| [`notebook/HotelSigns_Analysis.ipynb`](notebook/HotelSigns_Analysis.ipynb) | Reproducible EDA notebook |
| [`presentation/HotelSigns_Project.pptx`](presentation/HotelSigns_Project.pptx) | Project presentation |
| [`reports/figures/`](reports/figures/) | EDA, evaluation, and explanation figures |
| [`scripts/train_model.py`](scripts/train_model.py) | Reproducible training command |
| [`scripts/build_submission.py`](scripts/build_submission.py) | Report and presentation builder |
| [`requirements.txt`](requirements.txt) | Runtime and submission-generation dependencies |

## 📚 Dataset

The project uses the [Hotel Booking Reservation dataset on Kaggle](https://www.kaggle.com/datasets/kundanbedmutha/hotel-booking-reservation),
listed under **CC BY 4.0**. Its Kaggle page describes it as an updated/cleaned UCI Hotel
Booking Demand dataset. The modified file's collection process is not fully documented;
see [`data/DATASET.md`](data/DATASET.md) for attribution and limitations.

## 👥 Project team

| Team member | ID |
|---|---:|
| Nour Eldin Yasser Mahmoud | 692400778 |
| Nancy hussein | 692400618 |
| Seril gamal | 692400587 |
| Omar Ahmed Seif | 692400416 |
| Mohamed Ahmed Ali | 692400656 |

---

<p align="center">
  <sub>HotelSigns · Explainable hotel-booking analytics · Streamlit + scikit-learn</sub>
</p>
