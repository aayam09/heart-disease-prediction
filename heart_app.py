import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model
import pandas as pd

# Load the model and scaler
@st.cache_resource
def load_resources():
    model = load_model('optimized_sequential_heart_model.h5')
    scaler = joblib.load('heart_scaler.pkl')
    return model, scaler

model, scaler = load_resources()

# App title and description
st.title("10-Year Coronary Heart Disease Risk Predictor")
st.write("Enter patient details to predict the risk of coronary heart disease (CHD) over 10 years. Based on the Framingham Heart Study dataset.")

# Input fields (grouped for better UI)
st.header("Patient Information")

col1, col2, col3 = st.columns(3)

with col1:
    male = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
    age = st.number_input("Age", min_value=20, max_value=100, value=50)
    education = st.selectbox("Education Level", [1.0, 2.0, 3.0, 4.0])
    currentSmoker = st.selectbox("Current Smoker", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")

with col2:
    cigsPerDay = st.number_input("Cigarettes per Day", min_value=0.0, max_value=100.0, value=0.0)
    BPMeds = st.selectbox("On Blood Pressure Meds", [0.0, 1.0], format_func=lambda x: "No" if x == 0 else "Yes")
    prevalentStroke = st.selectbox("Prevalent Stroke", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    prevalentHyp = st.selectbox("Prevalent Hypertension", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")

with col3:
    diabetes = st.selectbox("Diabetes", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    totChol = st.number_input("Total Cholesterol (mg/dL)", min_value=100.0, max_value=400.0, value=200.0)
    sysBP = st.number_input("Systolic BP (mmHg)", min_value=80.0, max_value=200.0, value=120.0)
    diaBP = st.number_input("Diastolic BP (mmHg)", min_value=50.0, max_value=120.0, value=80.0)

col4, col5 = st.columns(2)

with col4:
    BMI = st.number_input("BMI", min_value=15.0, max_value=50.0, value=25.0)
    heartRate = st.number_input("Heart Rate (bpm)", min_value=40.0, max_value=120.0, value=75.0)

with col5:
    glucose = st.number_input("Glucose (mg/dL)", min_value=50.0, max_value=200.0, value=80.0)

# Derive BMI_category
if BMI <= 18.5:
    BMI_category = 0
elif BMI <= 25:
    BMI_category = 1
elif BMI <= 30:
    BMI_category = 2
else:
    BMI_category = 3

# Prepare input data
input_data = np.array([[male, age, education, currentSmoker, cigsPerDay, BPMeds, prevalentStroke, prevalentHyp,
                        diabetes, totChol, sysBP, diaBP, BMI, heartRate, glucose, BMI_category]])

# Scale the input
input_scaled = scaler.transform(input_data)

# Predict button
if st.button("Predict Risk"):
    with st.spinner("Predicting..."):
        prediction_proba = model.predict(input_scaled)[0][0]
        risk_percentage = prediction_proba * 100
        binary_risk = "High Risk" if prediction_proba > 0.5 else "Low Risk"
        
        st.success(f"Predicted 10-Year CHD Risk: {binary_risk} ({risk_percentage:.2f}% probability)")
        
        # Fixed progress bar (convert to float and clip)
        st.progress(min(1.0, max(0.0, float(prediction_proba))))