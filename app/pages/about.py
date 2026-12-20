"""About page and project credits."""

import streamlit as st


TEAM = [
    ("Nour Eldin Yasser Mahmoud", "692400778"),
    ("Nancy hussein", "692400618"),
    ("Seril gamal", "692400587"),
    ("Omar Ahmed Seif", "692400416"),
    ("Mohamed Ahmed Ali", "692400656"),
]


def render() -> None:
    st.title("About HotelSigns")
    st.markdown("### Explainable hotel-booking analytics")
    st.write(
        "HotelSigns helps hotel revenue and operations teams explore booking patterns, "
        "understand cancellation exposure, and review a calibrated cancellation estimate "
        "for a new booking. Predictions are decision support, not guarantees or causal claims."
    )

    left, right = st.columns([1.2, 0.8], gap="large")
    with left:
        st.subheader("Project objectives")
        st.markdown(
            """
            - Describe booking demand and cancellation behavior with evidence-based EDA.
            - Compare classification baselines with cross-validation and tune on training data.
            - Explain global feature influence and individual scores with model-agnostic
              permutation and baseline-perturbation methods.
            - Provide a usable Streamlit interface with input validation and a saved pipeline.
            """
        )
        st.subheader("How it works")
        st.write(
            "The workflow documents source-data quality, removes exact duplicates and "
            "invalid records, engineers guest and stay totals, and fits imputation, scaling, "
            "encoding, calibration, and the final classifier using training data only. "
            "Reservation outcome fields and post-booking identifiers are excluded from model inputs."
        )
    with right:
        st.subheader("Dataset")
        st.markdown(
            """
            **Source:** [Hotel Booking Reservation on Kaggle](https://www.kaggle.com/datasets/kundanbedmutha/hotel-booking-reservation)<br>
            **License:** Attribution 4.0 International (CC BY 4.0)<br>
            **Task:** Binary classification of `is_canceled`<br>
            **Application:** Streamlit dashboard and cancellation predictor
            """
        )

    st.subheader("Team")
    columns = st.columns(2)
    for index, (name, student_id) in enumerate(TEAM):
        columns[index % 2].container(border=True).markdown(
            f"**{name}**  \nStudent ID: `{student_id}`"
        )
