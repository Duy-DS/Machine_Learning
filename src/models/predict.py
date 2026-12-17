"""Inference helper for single-booking and batch predictions."""

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
try:
    import lightgbm  # noqa: F401  # Import before joblib/sklearn on Windows
except ImportError:  # pragma: no cover
    pass

import joblib
import pandas as pd

from src.config import resolve_path
from src.data.preprocess import clean_and_engineer


def load_model_bundle(
    model_path: str | Path = "models/best_model.joblib",
    metadata_path: str | Path = "models/model_metadata.json",
) -> tuple[Any, dict[str, Any]]:
    """Load trained sklearn Pipeline and its saved metadata."""
    model_file = resolve_path(model_path)
    meta_file = resolve_path(metadata_path)
    if not model_file.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {model_file}. Run `python -m src.models.train --phase 2` first."
        )
    model = joblib.load(model_file)
    # Single-threaded inference avoids Windows OpenMP collisions in ASGI worker threads.
    if hasattr(model, "named_steps") and "classifier" in model.named_steps:
        clf = model.named_steps["classifier"]
        if hasattr(clf, "set_params") and "n_jobs" in clf.get_params():
            clf.set_params(n_jobs=1)
    metadata: dict[str, Any] = {}
    if meta_file.exists():
        with meta_file.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
    return model, metadata


def _risk_tier(prob: float) -> str:
    if prob >= 0.70:
        return "High"
    if prob >= 0.40:
        return "Medium"
    return "Low"


def predict_bookings(
    records: list[dict[str, Any]] | pd.DataFrame,
    model: Any | None = None,
    metadata: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Predict cancellation probability and decision using the saved Pipeline and threshold."""
    if model is None or metadata is None:
        model, metadata = load_model_bundle()

    raw_df = pd.DataFrame(records) if not isinstance(records, pd.DataFrame) else records.copy()
    if "company" not in raw_df.columns:
        raw_df["company"] = "Unknown"

    clean_df, _ = clean_and_engineer(raw_df, drop_duplicates=False)
    if "is_canceled" in clean_df.columns:
        clean_df = clean_df.drop(columns=["is_canceled"])

    threshold = float(metadata.get("optimal_threshold", 0.50))
    probs = model.predict_proba(clean_df)[:, 1]

    outputs: list[dict[str, Any]] = []
    for prob in probs:
        p = float(prob)
        outputs.append(
            {
                "cancellation_probability": round(p, 4),
                "will_cancel": bool(p >= threshold),
                "decision_threshold": threshold,
                "risk_tier": _risk_tier(p),
            }
        )
    return outputs

