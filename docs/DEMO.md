# HotelSigns demo guide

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
