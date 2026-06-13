import streamlit as st
import joblib
import numpy as np

model = joblib.load("models/model.pkl")

st.title("Customer Churn Prediction System")

st.write("Enter customer details:")

features = []

for i in range(19):
    value = st.number_input(f"Feature {i+1}", value=0.0)
    features.append(value)

if st.button("Predict"):
    prediction = model.predict(np.array(features).reshape(1, -1))

    if prediction[0] == 1:
        st.error("Customer will CHURN")
    else:
        st.success("Customer will NOT churn")