"""API contract tests for FastAPI inference service."""

from fastapi.testclient import TestClient

from app.api import app


def test_health_endpoint():
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"


def test_predict_endpoint_when_model_present():
    with TestClient(app) as client:
        health = client.get("/health").json()
        if not health["model_loaded"]:
            return
        payload = {
            "hotel": "City Hotel",
            "lead_time": 150,
            "arrival_date_month": "August",
            "arrival_date_week_number": 33,
            "arrival_date_day_of_month": 15,
            "stays_in_weekend_nights": 1,
            "stays_in_week_nights": 3,
            "adults": 2,
            "children": 0,
            "babies": 0,
            "meal": "BB",
            "country": "PRT",
            "market_segment": "Online TA",
            "distribution_channel": "TA/TO",
            "is_repeated_guest": 0,
            "previous_cancellations": 1,
            "previous_bookings_not_canceled": 0,
            "reserved_room_type": "A",
            "booking_changes": 0,
            "deposit_type": "No Deposit",
            "agent": "9",
            "days_in_waiting_list": 0,
            "customer_type": "Transient",
            "adr": 125.0,
            "required_car_parking_spaces": 0,
            "total_of_special_requests": 0,
        }
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert 0.0 <= data["cancellation_probability"] <= 1.0
        assert isinstance(data["will_cancel"], bool)
        assert data["risk_tier"] in {"Low", "Medium", "High"}

