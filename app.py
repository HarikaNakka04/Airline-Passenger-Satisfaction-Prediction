import streamlit as st
import pandas as pd
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "airline_satisfaction_model.pkl"
)

if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

model = joblib.load(MODEL_PATH)
# # Load saved model
# model = joblib.load("models/airline_satisfaction_model.pkl")

st.set_page_config(
    page_title="Airline Passenger Satisfaction",
    page_icon="✈️",
    layout="wide"
)

st.title("✈️ Airline Passenger Satisfaction Prediction")

st.write(
    "Enter passenger and flight details to predict "
    "customer satisfaction."
)

st.subheader("Passenger Information")

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.number_input("Age", 7, 100, 30)
    customer_type = st.selectbox(
        "Customer Type",
        ["First-time", "Returning"]
    )

with col2:
    travel_type = st.selectbox(
        "Type of Travel",
        ["Business", "Personal"]
    )
    travel_class = st.selectbox(
        "Class",
        ["Business", "Economy", "Eco"]
    )
    flight_distance = st.number_input(
        "Flight Distance", 31, 5000, 1000
    )

with col3:
    departure_delay = st.number_input(
        "Departure Delay", 0, 2000, 0
    )
    arrival_delay = st.number_input(
        "Arrival Delay", 0.0, 2000.0, 0.0
    )

st.subheader("Passenger Service Ratings")

rating_columns = [
    "Departure and Arrival Time Convenience",
    "Ease of Online Booking",
    "Check-in Service",
    "Online Boarding",
    "Gate Location",
    "On-board Service",
    "Seat Comfort",
    "Leg Room Service",
    "Cleanliness",
    "Food and Drink",
    "In-flight Service",
    "In-flight Wifi Service",
    "In-flight Entertainment",
    "Baggage Handling"
]

ratings = {}

rating_col1, rating_col2 = st.columns(2)

for i, feature in enumerate(rating_columns):
    with rating_col1 if i % 2 == 0 else rating_col2:
        ratings[feature] = st.slider(
            feature, 0, 5, 3
        )

if st.button("Predict Satisfaction", type="primary"):

    total_service_rating = sum(ratings.values())

    average_service_rating = total_service_rating / 14

    total_flight_delay = departure_delay + arrival_delay

    input_data = pd.DataFrame([{
        "Gender": gender,
        "Age": age,
        "Customer Type": customer_type,
        "Type of Travel": travel_type,
        "Class": travel_class,
        "Flight Distance": flight_distance,
        "Departure Delay": departure_delay,
        "Arrival Delay": arrival_delay,
        **ratings,
        "Total Service Rating": total_service_rating,
        "Average Service Rating": average_service_rating,
        "Total Flight Delay": total_flight_delay
    }])

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == "Satisfied":
        st.success("Passenger is predicted to be Satisfied 😊")
    else:
        st.warning(
            "Passenger is predicted to be Neutral or Dissatisfied"
        )

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_data)[0]

        probability_df = pd.DataFrame({
            "Satisfaction Category": model.classes_,
            "Probability": probabilities
        })

        st.write("Prediction Probabilities")
        st.dataframe(probability_df, use_container_width=True)
