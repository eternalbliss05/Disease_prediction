# ============================================================
# STREAMLIT WEB APPLICATION
# ============================================================

import streamlit as st
import pickle
import numpy as np

# ============================================================
# LOAD MODEL
# ============================================================

model = pickle.load(
    open("models/disease_prediction_model.pkl", "rb")
)

scaler = pickle.load(
    open("models/scaler.pkl", "rb")
)

# ============================================================
# PAGE TITLE
# ============================================================

st.title("Disease Prediction System")

st.write("Enter Patient Details")

# ============================================================
# INPUT FIELDS
# ============================================================

preg = st.number_input("Pregnancies")

glucose = st.number_input("Glucose")

bp = st.number_input("Blood Pressure")

skin = st.number_input("Skin Thickness")

insulin = st.number_input("Insulin")

bmi = st.number_input("BMI")

dpf = st.number_input("Diabetes Pedigree Function")

age = st.number_input("Age")

# ============================================================
# PREDICTION BUTTON
# ============================================================

if st.button("Predict"):

    input_data = np.array([
        [
            preg,
            glucose,
            bp,
            skin,
            insulin,
            bmi,
            dpf,
            age
        ]
    ])

    input_data = scaler.transform(input_data)

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("Disease Detected")
    else:
        st.success("No Disease Detected")
        