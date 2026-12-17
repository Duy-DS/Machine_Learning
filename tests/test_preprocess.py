"""Unit tests for deterministic preprocessing and anti-leakage exclusions."""

import pandas as pd

from src.data.preprocess import clean_and_engineer


def _sample_raw_df() -> pd.DataFrame:
    row = {
        "hotel": "City Hotel",
        "is_canceled": 1,
        "lead_time": 120,
        "arrival_date_year": 2016,
        "arrival_date_month": "August",
        "arrival_date_week_number": 33,
        "arrival_date_day_of_month": 15,
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 3,
        "adults": 2,
        "children": None,
        "babies": 0,
        "meal": "BB",
        "country": None,
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "is_repeated_guest": 0,
        "previous_cancellations": 1,
        "previous_bookings_not_canceled": 1,
        "reserved_room_type": "A",
        "assigned_room_type": "A",
        "booking_changes": 0,
        "deposit_type": "No Deposit",
        "agent": 240.0,
        "company": None,
        "days_in_waiting_list": 0,
        "customer_type": "Transient",
        "adr": 100.0,
        "required_car_parking_spaces": 0,
        "total_of_special_requests": 1,
        "reservation_status": "Canceled",
        "reservation_status_date": "2016-07-01",
    }
    return pd.DataFrame([row, row.copy()])


def test_clean_and_engineer_removes_duplicates_and_leakage_columns():
    raw_df = _sample_raw_df()
    clean_df, stats = clean_and_engineer(raw_df, drop_duplicates=True)

    assert stats["raw_rows"] == 2
    assert stats["duplicates_removed"] == 1
    assert stats["clean_rows"] == 1

    # Anti-leakage columns must not be present
    for leaky_col in ("reservation_status", "reservation_status_date", "assigned_room_type", "arrival_date_year", "company"):
        assert leaky_col not in clean_df.columns

    # Missing handling & engineered features
    assert clean_df["children"].iloc[0] == 0
    assert clean_df["country"].iloc[0] == "Unknown"
    assert clean_df["agent"].iloc[0] == "240"
    assert clean_df["has_company"].iloc[0] == "0"
    assert clean_df["total_stay"].iloc[0] == 4
    assert clean_df["total_guests"].iloc[0] == 2
    assert abs(clean_df["adr_per_guest"].iloc[0] - 50.0) < 1e-6
    assert abs(clean_df["cancellation_rate"].iloc[0] - 0.5) < 1e-5

