"""Interactive Streamlit dashboard for hotel booking cancellation risk scoring."""

import streamlit as st

from src.models.predict import load_model_bundle, predict_bookings

st.set_page_config(page_title="Hotel Cancellation Predictor", page_icon="🏨", layout="wide")
st.title("Hotel Booking Cancellation Risk Predictor")
st.caption("Leakage-free ML pipeline trained on Hotel Booking Demand (87,396 deduplicated bookings).")


@st.cache_resource
def _get_bundle():
    return load_model_bundle()


try:
    model, metadata = _get_bundle()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

st.sidebar.header("Model Info")
st.sidebar.write(f"**Best Model:** {metadata.get('best_model', 'N/A')}")
st.sidebar.write(f"**Decision Threshold:** {metadata.get('optimal_threshold', 0.50)}")
tuned = metadata.get("test_metrics_tuned_threshold", {})
if tuned:
    st.sidebar.metric("Test ROC-AUC", f"{tuned.get('roc_auc', 0):.4f}")
    st.sidebar.metric("Test F1 (Canceled=1)", f"{tuned.get('f1_canceled', 0):.4f}")

with st.form("booking_form"):
    col1, col2, col3 = st.columns(3)
    with col1:
        hotel = st.selectbox("Hotel Type", ["City Hotel", "Resort Hotel"])
        lead_time = st.number_input("Lead Time (days)", min_value=0, max_value=750, value=90)
        arrival_date_month = st.selectbox(
            "Arrival Month",
            [
                "January", "February", "March", "April", "May", "June",
                "July", "August", "September", "October", "November", "December",
            ],
            index=7,
        )
        arrival_date_week_number = st.slider("Arrival Week Number", 1, 53, 33)
        arrival_date_day_of_month = st.slider("Arrival Day of Month", 1, 31, 15)
        stays_in_weekend_nights = st.number_input("Weekend Nights", 0, 20, 1)
        stays_in_week_nights = st.number_input("Week Nights", 0, 50, 3)

    with col2:
        adults = st.number_input("Adults", 0, 10, 2)
        children = st.number_input("Children", 0, 10, 0)
        babies = st.number_input("Babies", 0, 5, 0)
        adr = st.number_input("Average Daily Rate (ADR)", min_value=0.0, max_value=1000.0, value=120.0)
        deposit_type = st.selectbox("Deposit Type", ["No Deposit", "Non Refund", "Refundable"])
        market_segment = st.selectbox(
            "Market Segment",
            ["Online TA", "Offline TA/TO", "Direct", "Groups", "Corporate", "Complementary", "Aviation"],
        )
        distribution_channel = st.selectbox("Distribution Channel", ["TA/TO", "Direct", "Corporate", "GDS"])

    with col3:
        country = st.text_input("Country ISO Code", value="PRT")
        agent = st.text_input("Travel Agent ID (or 'Unknown')", value="9")
        meal = st.selectbox("Meal Plan", ["BB", "HB", "FB", "SC", "Undefined"])
        reserved_room_type = st.selectbox("Reserved Room Type", ["A", "B", "C", "D", "E", "F", "G", "H"])
        customer_type = st.selectbox("Customer Type", ["Transient", "Transient-Party", "Contract", "Group"])
        is_repeated_guest = st.selectbox("Repeated Guest?", [0, 1])
        previous_cancellations = st.number_input("Previous Cancellations", 0, 30, 0)
        previous_bookings_not_canceled = st.number_input("Previous Completed Bookings", 0, 75, 0)
        booking_changes = st.number_input("Booking Changes", 0, 25, 0)
        days_in_waiting_list = st.number_input("Days in Waiting List", 0, 400, 0)
        required_car_parking_spaces = st.number_input("Parking Spaces Requested", 0, 8, 0)
        total_of_special_requests = st.number_input("Special Requests", 0, 5, 0)

    submitted = st.form_submit_button("Predict Cancellation Risk", type="primary")

if submitted:
    record = {
        "hotel": hotel,
        "lead_time": int(lead_time),
        "arrival_date_month": arrival_date_month,
        "arrival_date_week_number": int(arrival_date_week_number),
        "arrival_date_day_of_month": int(arrival_date_day_of_month),
        "stays_in_weekend_nights": int(stays_in_weekend_nights),
        "stays_in_week_nights": int(stays_in_week_nights),
        "adults": int(adults),
        "children": int(children),
        "babies": int(babies),
        "meal": meal,
        "country": country.strip() or "Unknown",
        "market_segment": market_segment,
        "distribution_channel": distribution_channel,
        "is_repeated_guest": int(is_repeated_guest),
        "previous_cancellations": int(previous_cancellations),
        "previous_bookings_not_canceled": int(previous_bookings_not_canceled),
        "reserved_room_type": reserved_room_type,
        "booking_changes": int(booking_changes),
        "deposit_type": deposit_type,
        "agent": agent.strip() or "Unknown",
        "company": "Unknown",
        "days_in_waiting_list": int(days_in_waiting_list),
        "customer_type": customer_type,
        "adr": float(adr),
        "required_car_parking_spaces": int(required_car_parking_spaces),
        "total_of_special_requests": int(total_of_special_requests),
    }
    res = predict_bookings([record], model=model, metadata=metadata)[0]
    prob = res["cancellation_probability"]
    st.subheader("Prediction Result")
    c1, c2, c3 = st.columns(3)
    c1.metric("Cancellation Probability", f"{prob * 100:.2f}%")
    c2.metric("Predicted Decision", "Likely to Cancel" if res["will_cancel"] else "Likely to Check-In")
    c3.metric("Risk Tier", res["risk_tier"])

    if res["risk_tier"] == "High":
        st.warning("Recommended Action: Require partial deposit / send early confirmation reminder / factor into overbooking buffer.")
    elif res["risk_tier"] == "Medium":
        st.info("Recommended Action: Send automated 7-day pre-arrival check-in reminder.")
    else:
        st.success("Recommended Action: Standard booking confirmation flow.")

