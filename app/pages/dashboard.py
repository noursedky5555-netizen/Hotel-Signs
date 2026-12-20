"""Dashboard page."""

import streamlit as st

from app.charts_matplotlib import booking_map, cancellation_by_city, cluster_view, lead_time_distribution
from app.models import cluster_data


def render(data):
    st.title("The booking picture, before arrival day.")
    st.markdown("A compact operating view for spotting cancellation exposure and the booking patterns behind it.")

    with st.container(border=True):
        st.subheader("Saved cancellation model")
        st.write(
            "The validated, calibrated prediction form and its local explanation are on "
            "the **Cancellation Predictor** page."
        )

    cancel_rate = data["is_canceled"].mean() * 100
    avg_rate = data["adr"].mean()
    avg_lead = data["lead_time"].mean()
    request_rate = (data["total_of_special_requests"] > 0).mean() * 100

    metric_cols = st.columns(4)
    metric_cols[0].metric("Bookings", f"{len(data):,}")
    metric_cols[1].metric("Cancellation rate", f"{cancel_rate:.1f}%")
    metric_cols[2].metric("Average daily rate", f"${avg_rate:,.0f}")
    metric_cols[3].metric("Bookings with requests", f"{request_rate:.1f}%")
    st.caption(f"Dataset reference: Hotel Booking Reservation  ·  {avg_lead:.0f} day average lead time")

    st.subheader("Operational signals")
    signal_columns = st.columns(3)
    segment_alerts = []
    for column, label in [("market_segment", "Market segment"), ("deposit_type", "Deposit type"), ("customer_type", "Customer type")]:
        if column not in data:
            continue
        grouped = data.groupby(column).agg(cancellation_rate=("is_canceled", "mean"), bookings=("is_canceled", "size"))
        grouped = grouped[grouped["bookings"] >= 25].sort_values("cancellation_rate", ascending=False)
        if len(grouped):
            name = str(grouped.index[0])
            row = grouped.iloc[0]
            segment_alerts.append((label, name, float(row.cancellation_rate), int(row.bookings)))
    for index, (label, name, rate, bookings) in enumerate(segment_alerts[:3]):
        with signal_columns[index]:
            signal_columns[index].metric(f"Highest {label.lower()} risk", f"{rate:.1%}", f"{name} · {bookings:,} bookings")

    with st.expander("Cancellation intervention simulator"):
        st.caption("Estimate the booking volume and room-rate revenue preserved if an intervention reduces cancellation risk.")
        reduction = st.slider("Relative cancellation reduction", 0, 50, 10, step=5, format="%d%%")
        canceled_bookings = int(data["is_canceled"].sum())
        avoided = round(canceled_bookings * reduction / 100)
        revenue_per_booking = float((data["adr"] * data["total_stay_nights"]).mean())
        protected_revenue = avoided * revenue_per_booking
        simulation_cols = st.columns(3)
        simulation_cols[0].metric("Current cancellations", f"{canceled_bookings:,}")
        simulation_cols[1].metric("Estimated cancellations avoided", f"{avoided:,}", f"{reduction}% relative reduction")
        simulation_cols[2].metric("Protected room-rate revenue", f"${protected_revenue:,.0f}", "Simple scenario estimate")
        st.caption("This is a planning estimate, not a causal forecast. Actual results depend on the intervention and booking mix.")

    left, right = st.columns([1, 1.2], gap="large")
    with left:
        st.subheader("Where exposure concentrates")
        st.pyplot(cancellation_by_city(data), width="stretch")
    with right:
        st.subheader("Lead time changes the shape")
        st.pyplot(lead_time_distribution(data), width="stretch")

    st.subheader("Booking texture")
    st.pyplot(booking_map(data), width="stretch")

    st.info("Open **Model Performance** for the saved model's cross-validation, test, calibration, error-analysis, and XAI results.")

    st.subheader("Behavior groups")
    cluster_count = st.slider("Number of groups", min_value=2, max_value=6, value=4, label_visibility="collapsed")
    clustered, inertia = cluster_data(data, cluster_count)
    st.pyplot(cluster_view(clustered), width="stretch")
    st.caption(f"K-means inertia: {inertia:,.0f}. Groups are descriptive patterns, not customer labels.")
    st.download_button("Download cleaned data", data.to_csv(index=False), file_name="hotel_bookings_cleaned.csv", mime="text/csv")
