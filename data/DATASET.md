# Hotel booking dataset provenance

- **Dataset:** Hotel Booking Reservation
- **Source page:** https://www.kaggle.com/datasets/kundanbedmutha/hotel-booking-reservation
- **Uploader:** Kundan Sagar Bedmutha
- **Version:** 1
- **License listed on the Kaggle dataset page:** Creative Commons Attribution 4.0
  International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
- **Local file:** `hotel_bookings_updated_2024.csv`
- **Observed file shape:** 119,390 records and 33 columns before cleaning.
- **Task target:** `is_canceled`

The Kaggle page describes its upload as an updated and cleaned version of the UCI Hotel
Booking Demand dataset. The page lists 119,390 instances and 33 attributes. The local
CSV contains 2024 arrival dates and city-coded hotel names; its modification and
collection process are not fully documented by the Kaggle page or the file itself.
HotelSigns therefore attributes this local copy to the Kaggle upload and does not claim
to independently verify its original collection method or any specific representativeness.

The source contains booking outcomes, booking timing, guest counts, stay length, price,
deposit, market, customer, and other booking attributes. It includes missing values and
one invalid negative ADR record. Cleaning counts and decisions are generated in
`reports/model_evaluation.json` and explained in `docs/PROJECT_REPORT.md`.

The license requires attribution and does not imply that the dataset is free of
limitations. The data are observational, so cancellation-rate differences and model
explanations should not be read as causal effects.
