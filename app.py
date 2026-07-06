import streamlit as st
import pandas as pd
import joblib

# Load Model and Scaler
model = joblib.load("model/diabetes_model.pkl")
scaler = joblib.load("model/scaler.pkl")

st.title("🩺 Clinical Disease Diagnostics")

st.write("Enter patient details below:")

# User Inputs

pregnancies = st.number_input("Pregnancies", min_value=0, value=1)

glucose = st.number_input("Glucose", min_value=0, value=120)

blood_pressure = st.number_input("Blood Pressure", min_value=0, value=70)

skin_thickness = st.number_input("Skin Thickness", min_value=0, value=20)

insulin = st.number_input("Insulin", min_value=0, value=80)

bmi = st.number_input("BMI", min_value=0.0, value=25.0)

dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, value=0.5)

age = st.number_input("Age", min_value=1, value=30)

if st.button("Predict"):

    input_data = pd.DataFrame([{
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age
    }])

    # Scale Input
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.error("🔴 Diabetes Detected")
    else:
        st.success("🟢 No Diabetes Detected")