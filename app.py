import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and data
model = joblib.load('Medical_Cost_predictor.joblib')
df = pd.read_csv('cleaned_health_data.csv')

# App title
st.title("Medical Insurance Cost Predictor")

# Show an image (update for newer Streamlit)
st.image("pic.jpeg", width="stretch")  # use width instead of use_column_width

# Inputs
age = st.number_input(
    "**Age**", 
    min_value=int(df['age'].min()), 
    max_value=int(df['age'].max()), 
    value=int(df['age'].min())
)

gender = st.selectbox(
    "**Gender**", 
    options=df['sex'].unique()
)

bmi = st.number_input(
    "**BMI**", 
    min_value=float(df['bmi'].min()), 
    max_value=float(df['bmi'].max()), 
    value=float(df['bmi'].min())
)

children = st.selectbox(
    "**Children**", 
    options=sorted(df['children'].unique())
)

smoker = st.selectbox(
    "**Smoker**", 
    options=df['smoker'].unique()
)

region = st.selectbox(
    "**Region**", 
    options=df['region'].unique()
)

# Prediction
if st.button("Predict Insurance Cost"):
    data = pd.DataFrame({
        'age': [age],
        'sex': [gender],
        'bmi': [bmi],
        'children': [children],
        'smoker': [smoker],
        'region': [region]
    })

    prediction = model.predict(data)
    st.success(f"🌈 Estimated Insurance Cost: $ {prediction[0]:.2f}")
