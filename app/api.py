"""FastAPI inference service for hotel booking cancellation prediction."""

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.predict import load_model_bundle, predict_bookings

_STATE: dict[str, Any] = {"model": None, "metadata": {}}


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load model artifact once on startup if present."""
    try:
        model, metadata = load_model_bundle()
        _STATE["model"] = model
        _STATE["metadata"] = metadata
    except FileNotFoundError:
        _STATE["model"] = None
        _STATE["metadata"] = {}
    yield


app = FastAPI(
    title="Hotel Booking Cancellation Prediction API",
    version="1.0.0",
    description="Predicts the probability that a hotel booking will be canceled.",
    lifespan=lifespan,
)


class BookingRequest(BaseModel):
    """Pre-booking attributes available at reservation time."""

    hotel: str = Field(default="City Hotel", examples=["City Hotel", "Resort Hotel"])
    lead_time: int = Field(default=60, ge=0)
    arrival_date_month: str = Field(default="August")
    arrival_date_week_number: int = Field(default=33, ge=1, le=53)
    arrival_date_day_of_month: int = Field(default=15, ge=1, le=31)
    stays_in_weekend_nights: int = Field(default=1, ge=0)
    stays_in_week_nights: int = Field(default=3, ge=0)
    adults: int = Field(default=2, ge=0)
    children: int = Field(default=0, ge=0)
    babies: int = Field(default=0, ge=0)
    meal: str = Field(default="BB")
    country: str = Field(default="PRT")
    market_segment: str = Field(default="Online TA")
    distribution_channel: str = Field(default="TA/TO")
    is_repeated_guest: int = Field(default=0, ge=0, le=1)
    previous_cancellations: int = Field(default=0, ge=0)
    previous_bookings_not_canceled: int = Field(default=0, ge=0)
    reserved_room_type: str = Field(default="A")
    booking_changes: int = Field(default=0, ge=0)
    deposit_type: str = Field(default="No Deposit")
    agent: str = Field(default="9")
    company: str = Field(default="Unknown")
    days_in_waiting_list: int = Field(default=0, ge=0)
    customer_type: str = Field(default="Transient")
    adr: float = Field(default=110.0, ge=0.0)
    required_car_parking_spaces: int = Field(default=0, ge=0)
    total_of_special_requests: int = Field(default=0, ge=0)


class PredictionResponse(BaseModel):
    """Model prediction output."""

    cancellation_probability: float
    will_cancel: bool
    decision_threshold: float
    risk_tier: str
    model_name: str


def _ensure_loaded() -> tuple[Any, dict[str, Any]]:
    if _STATE["model"] is None:
        try:
            model, metadata = load_model_bundle()
            _STATE["model"] = model
            _STATE["metadata"] = metadata
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _STATE["model"], _STATE["metadata"]


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness and model-readiness check."""
    return {
        "status": "ok",
        "model_loaded": _STATE["model"] is not None,
        "best_model": _STATE["metadata"].get("best_model"),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(booking: BookingRequest) -> PredictionResponse:
    """Score a single hotel booking for cancellation risk."""
    model, metadata = _ensure_loaded()
    result = predict_bookings([booking.model_dump()], model=model, metadata=metadata)[0]
    return PredictionResponse(
        **result,
        model_name=str(metadata.get("best_model", "unknown")),
    )

