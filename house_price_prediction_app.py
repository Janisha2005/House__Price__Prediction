import streamlit as st
import pandas as pd
import pickle
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'model.pkl'
SCALER_PATH = BASE_DIR / 'scaler.pkl'

@st.cache_resource
def load_artifacts():
    missing = [p.name for p in (MODEL_PATH, SCALER_PATH) if not p.is_file()]
    if missing:
        st.error('Missing trained artifact(s): ' + ', '.join(missing) + '. Run the final cells in house_price_prediction.ipynb first.')
        st.stop()
    try:
        with MODEL_PATH.open('rb') as f:
            loaded_model = pickle.load(f)
        with SCALER_PATH.open('rb') as f:
            loaded_scaler = pickle.load(f)
        return loaded_model, loaded_scaler
    except Exception as exc:
        st.error(f'Could not load trained artifacts ({type(exc).__name__}). Check the training environment.')
        st.stop()

model, scaler = load_artifacts()

st.title("🏠 House Price Predictor")

st.markdown("Enter the details below to predict the price of a house.")

income = st.number_input("Avg. Area Income ($)", min_value=0.0, value=80000.0, step=100.0, key="income")
house_age = st.number_input("Avg. Area House Age (years)", min_value=0.0, value=4.0, step=1.0, key="house_age")
rooms = st.number_input("Avg. Area Number of Rooms", min_value=0.0, value=6.0, step=1.0, key="rooms")
bedrooms = st.number_input("Avg. Area Number of Bedrooms", min_value=0.0, step=1.0, value=3.0, key="bedrooms")
population = st.number_input("Area Population", min_value=0.0, value=12000.0, step=100.0, key="population")

if st.button("Predict Price", key="predict_btn"):
    input_data = pd.DataFrame([{
        'Avg. Area Income': income,
        'Avg. Area House Age': house_age,
        'Avg. Area Number of Rooms': rooms,
        'Avg. Area Number of Bedrooms': bedrooms,
        'Area Population': population
    }])

    try:
        input_scaled = scaler.transform(input_data)
        prediction = float(model.predict(input_scaled)[0])
    except Exception as exc:
        st.error(f'Prediction failed ({type(exc).__name__}). Verify feature names and order against the training notebook.')
        st.stop()
    if not np.isfinite(prediction):
        st.error('The model returned a non-finite estimate. Check the model and input values.')
        st.stop()
    st.success(f"🏷️ Predicted Price: **${prediction:,.2f}**")
