import numpy as np
import pandas as pd
import pytest

from app.training import clean_model_data, predict_and_explain


def _valid_record():
    return {
        "hotel": "City Hotel - Delhi",
        "city": "Delhi",
        "arrival_date_month": "January",
        "meal": "BB",
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "reserved_room_type": "A",
        "deposit_type": "No Deposit",
        "customer_type": "Transient",
        "lead_time": 30,
        "arrival_date_year": 2024,
        "arrival_date_week_number": 10,
        "arrival_date_day_of_month": 10,
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 2,
        "adults": 2,
        "children": 0,
        "babies": 0,
        "is_repeated_guest": 0,
        "previous_cancellations": 0,
        "previous_bookings_not_canceled": 0,
        "adr": 100.0,
        "total_of_special_requests": 1,
    }


def test_cleaning_drops_exact_duplicates_and_invalid_rows():
    record = _valid_record()
    frame = pd.DataFrame(
        [
            {**record, "is_canceled": 0, "reservation_status": "Check-Out"},
            {**record, "is_canceled": 0, "reservation_status": "Check-Out"},
            {**record, "adults": 0, "children": 0, "babies": 0, "is_canceled": 1},
            {**record, "adr": -1, "is_canceled": 1},
        ]
    )

    cleaned, audit = clean_model_data(frame)

    assert len(cleaned) == 1
    assert audit["exact_duplicates_removed"] == 1
    assert audit["zero_guest_rows_removed"] == 1
    assert audit["negative_adr_rows_removed"] == 1
    assert cleaned.loc[0, "total_guests"] == 2
    assert "reservation_status" not in cleaned.columns


def test_prediction_rejects_missing_and_invalid_booking_values():
    artifact = {
        "feature_columns": [],
        "baseline_values": {},
        "model": None,
    }
    record = _valid_record()
    record["lead_time"] = -1

    with pytest.raises(ValueError, match="must be between 0 and 3650"):
        predict_and_explain(artifact, record)

    with pytest.raises(ValueError, match="Missing required input fields"):
        predict_and_explain(artifact, {"hotel": "City Hotel - Delhi"})


def test_prediction_accepts_unknown_categories_when_schema_is_valid():
    from app.training import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES

    class ConstantModel:
        def predict_proba(self, frame):
            return np.array([[0.7, 0.3]])

    baseline = {column: 0.0 for column in NUMERIC_FEATURES}
    baseline.update({column: "Unknown" for column in CATEGORICAL_FEATURES})
    artifact = {
        "feature_columns": FEATURE_COLUMNS,
        "baseline_values": baseline,
        "model": ConstantModel(),
    }
    record = _valid_record()
    record["hotel"] = "New Hotel Category"

    result = predict_and_explain(artifact, record)

    assert result["cancellation_score"] == 0.3
    assert len(result["feature_effects"]) == 6
