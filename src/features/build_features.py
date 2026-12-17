"""Leakage-free feature transformers and ColumnTransformer builders."""

from typing import Iterable
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "lead_time",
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
    "booking_changes",
    "days_in_waiting_list",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
    "total_stay",
    "total_guests",
    "cancellation_rate",
    "adr_per_guest",
]

CATEGORICAL_FEATURES = [
    "hotel",
    "arrival_date_month",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "agent",
    "has_company",
    "customer_type",
]


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Group rare levels in high-cardinality columns using frequencies from fit() only."""

    def __init__(self, top_k_map: dict[str, int] | None = None, other_label: str = "Other"):
        self.top_k_map = top_k_map if top_k_map is not None else {"country": 15, "agent": 20}
        self.other_label = other_label

    def fit(self, X: pd.DataFrame, y: Iterable | None = None) -> "RareCategoryGrouper":
        self.keep_categories_: dict[str, set[str]] = {}
        for col, k in self.top_k_map.items():
            if col in X.columns:
                top_vals = X[col].astype(str).value_counts().nlargest(k).index.tolist()
                self.keep_categories_[col] = set(top_vals)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col, allowed in self.keep_categories_.items():
            if col in out.columns:
                series = out[col].astype(str)
                out[col] = np.where(series.isin(allowed), series, self.other_label)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features) if input_features is not None else None


def build_preprocessor_steps(
    numeric_cols: list[str] = NUMERIC_FEATURES,
    categorical_cols: list[str] = CATEGORICAL_FEATURES,
    top_k_countries: int = 15,
    top_k_agents: int = 20,
    scale_numeric: bool = True,
) -> list[tuple[str, TransformerMixin]]:
    """Return ordered preprocessing steps safe against train/test leakage."""
    numeric_steps: list[tuple[str, TransformerMixin]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    col_transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return [
        (
            "rare_grouper",
            RareCategoryGrouper(
                top_k_map={"country": top_k_countries, "agent": top_k_agents}
            ),
        ),
        ("col_transform", col_transformer),
    ]


def build_preprocessor(
    numeric_cols: list[str] = NUMERIC_FEATURES,
    categorical_cols: list[str] = CATEGORICAL_FEATURES,
    top_k_countries: int = 15,
    top_k_agents: int = 20,
    scale_numeric: bool = True,
) -> Pipeline:
    """Create a complete preprocessing Pipeline safe against train/test leakage."""
    return Pipeline(
        steps=build_preprocessor_steps(
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            top_k_countries=top_k_countries,
            top_k_agents=top_k_agents,
            scale_numeric=scale_numeric,
        )
    )

