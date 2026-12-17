"""Unit tests for leakage-free RareCategoryGrouper and sklearn Pipeline."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data.preprocess import clean_and_engineer
from src.features.build_features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RareCategoryGrouper, build_preprocessor


def _make_synthetic_dataset(n: int = 40) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    rows = []
    for i in range(n):
        rows.append(
            {
                "hotel": "City Hotel" if i % 2 == 0 else "Resort Hotel",
                "is_canceled": int(i % 3 == 0),
                "lead_time": int(rng.integers(0, 300)),
                "arrival_date_year": 2016,
                "arrival_date_month": "July" if i % 2 == 0 else "August",
                "arrival_date_week_number": int(rng.integers(1, 53)),
                "arrival_date_day_of_month": int(rng.integers(1, 29)),
                "stays_in_weekend_nights": int(rng.integers(0, 3)),
                "stays_in_week_nights": int(rng.integers(1, 6)),
                "adults": 2,
                "children": 0,
                "babies": 0,
                "meal": "BB",
                "country": f"C{i % 6}",
                "market_segment": "Online TA",
                "distribution_channel": "TA/TO",
                "is_repeated_guest": 0,
                "previous_cancellations": int(i % 2),
                "previous_bookings_not_canceled": 1,
                "reserved_room_type": "A",
                "assigned_room_type": "A",
                "booking_changes": 0,
                "deposit_type": "No Deposit" if i % 4 else "Non Refund",
                "agent": f"A{i % 5}",
                "company": None,
                "days_in_waiting_list": 0,
                "customer_type": "Transient",
                "adr": float(rng.uniform(50, 200)),
                "required_car_parking_spaces": 0,
                "total_of_special_requests": int(i % 3),
                "reservation_status": "Canceled" if i % 3 == 0 else "Check-Out",
                "reservation_status_date": "2016-07-01",
            }
        )
    df, _ = clean_and_engineer(pd.DataFrame(rows), drop_duplicates=False)
    return df.drop(columns=["is_canceled"]), df["is_canceled"]


def test_rare_category_grouper_only_learns_from_fit():
    train_df = pd.DataFrame({"country": ["PRT", "PRT", "GBR", "FRA"], "agent": ["9", "9", "240", "1"]})
    test_df = pd.DataFrame({"country": ["PRT", "UNSEEN_COUNTRY"], "agent": ["9", "999"]})

    grouper = RareCategoryGrouper(top_k_map={"country": 2, "agent": 1})
    grouper.fit(train_df)
    transformed = grouper.transform(test_df)

    assert transformed["country"].tolist() == ["PRT", "Other"]
    assert transformed["agent"].tolist() == ["9", "Other"]


def test_full_pipeline_fit_and_predict():
    X, y = _make_synthetic_dataset(50)
    preproc = build_preprocessor(
        numeric_cols=NUMERIC_FEATURES,
        categorical_cols=CATEGORICAL_FEATURES,
        top_k_countries=3,
        top_k_agents=3,
    )
    pipe = Pipeline([("preprocessor", preproc), ("classifier", LogisticRegression(max_iter=500))])
    pipe.fit(X.iloc[:35], y.iloc[:35])
    probs = pipe.predict_proba(X.iloc[35:])[:, 1]

    assert probs.shape == (15,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

