import pandas as pd

from app.data import clean_data, prepare_features


def test_clean_data_handles_missing_numeric_values_and_engineers_features():
    frame = pd.DataFrame(
        {
            "is_canceled": [0, 1, 0],
            "lead_time": [10, None, 5],
            "adr": [100.0, 80.0, None],
            "adults": [1, 2, 1],
            "children": [0, 1, None],
            "babies": [0, 0, 0],
            "stays_in_weekend_nights": [1, 0, 1],
            "stays_in_week_nights": [2, 3, 2],
            "total_of_special_requests": [1, None, 0],
        }
    )

    cleaned = clean_data(frame)
    features, target = prepare_features(cleaned)

    assert cleaned.isna().sum().sum() == 0
    assert len(target) == len(features) == len(cleaned)
    assert cleaned["total_guests"].tolist() == [1, 3, 1]
    assert cleaned["total_stay_nights"].tolist() == [3, 3, 3]
    assert "is_canceled" not in features


def test_clean_data_drops_target_leakage_fields():
    frame = pd.DataFrame(
        {
            "is_canceled": [0, 1],
            "lead_time": [10, 20],
            "adr": [100.0, 80.0],
            "adults": [1, 2],
            "children": [0, 0],
            "babies": [0, 0],
            "stays_in_weekend_nights": [1, 0],
            "stays_in_week_nights": [2, 3],
            "total_of_special_requests": [1, 0],
            "reservation_status": ["Check-Out", "Canceled"],
            "reservation_status_date": ["2024-01-01", "2024-02-01"],
        }
    )

    cleaned = clean_data(frame)

    assert "reservation_status" not in cleaned
    assert "reservation_status_date" not in cleaned
