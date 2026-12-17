"""Deterministic data cleaning and leakage-free feature engineering."""

from typing import Any
import numpy as np
import pandas as pd

DEFAULT_DROP_COLS = (
    "reservation_status",
    "reservation_status_date",
    "assigned_room_type",
    "arrival_date_year",
)


def _format_id_col(series: pd.Series) -> pd.Series:
    """Convert numeric agent/company IDs to clean string tokens, filling NaN as 'Unknown'."""
    def _to_token(val: Any) -> str:
        if pd.isna(val):
            return "Unknown"
        if isinstance(val, (int, np.integer)):
            return str(int(val))
        if isinstance(val, (float, np.floating)):
            return str(int(val)) if float(val).is_integer() else str(val)
        text = str(val).strip()
        if text.endswith(".0") and text[:-2].isdigit():
            return text[:-2]
        return text or "Unknown"

    return series.map(_to_token)


def clean_and_engineer(
    df: pd.DataFrame,
    drop_duplicates: bool = True,
    drop_cols: tuple[str, ...] | list[str] = DEFAULT_DROP_COLS,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean missing/duplicate rows, engineer row-level features, and drop leaky columns.

    Only row-level deterministic transformations are performed here. Any statistic-dependent
    transforms (rare-category grouping, imputation, scaling, encoding) are deferred to the
    scikit-learn Pipeline so they fit strictly on the training split.
    """
    cleaned = df.copy()
    raw_rows = len(cleaned)

    cleaned["children"] = pd.to_numeric(cleaned["children"], errors="coerce").fillna(0).astype(int)
    cleaned["country"] = cleaned["country"].fillna("Unknown").astype(str)
    cleaned["agent"] = _format_id_col(cleaned["agent"])
    cleaned["company"] = _format_id_col(cleaned["company"])

    duplicates_removed = 0
    if drop_duplicates:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        duplicates_removed = before - len(cleaned)

    # Row-level engineered features (zero cross-row leakage)
    cleaned["total_stay"] = (
        cleaned["stays_in_weekend_nights"] + cleaned["stays_in_week_nights"]
    )
    cleaned["total_guests"] = cleaned["adults"] + cleaned["children"] + cleaned["babies"]
    cleaned["cancellation_rate"] = cleaned["previous_cancellations"] / (
        cleaned["previous_cancellations"]
        + cleaned["previous_bookings_not_canceled"]
        + 1e-6
    )
    cleaned["adr_per_guest"] = cleaned["adr"] / cleaned["total_guests"].clip(lower=1)
    cleaned["has_company"] = (cleaned["company"] != "Unknown").astype(int).astype(str)

    # Drop strict anti-leakage columns and raw company ID (>94% missing, captured via has_company)
    cols_to_drop = [c for c in list(drop_cols) + ["company"] if c in cleaned.columns]
    cleaned = cleaned.drop(columns=cols_to_drop)

    stats = {
        "raw_rows": raw_rows,
        "duplicates_removed": duplicates_removed,
        "clean_rows": len(cleaned),
        "n_columns": cleaned.shape[1],
    }
    return cleaned, stats

