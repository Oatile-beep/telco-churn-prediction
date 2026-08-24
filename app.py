import streamlit as st
import pandas as pd
import numpy as np
import joblib
from xgboost import XGBClassifier

st.set_page_config(page_title="Customer Churn Predictor", layout="centered")

st.title("🚪 Telco Customer Churn Risk Predictor")
st.markdown("Input customer account parameters below to compute real-time churn probability.")

# Load saved artifacts safely
@st.cache_resource
def load_artifacts():
    # Load native XGBoost model
    model = XGBClassifier()
    model.load_model('xgb_churn_model.json')
    
    # Load preprocessor
    preprocessor = joblib.load('preprocessor.pkl')
    return model, preprocessor

model, preprocessor = load_artifacts()

# User Input Form
st.sidebar.header("Customer Profile Settings")

gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
senior_citizen = st.sidebar.selectbox("Senior Citizen", [0, 1])
partner = st.sidebar.selectbox("Partner", ["Yes", "No"])
dependents = st.sidebar.selectbox("Dependents", ["Yes", "No"])
tenure = st.sidebar.slider("Tenure (Months)", 1, 72, 12)

phone_service = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
multiple_lines = st.sidebar.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
internet_service = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
online_security = st.sidebar.selectbox("Online Security", ["Yes", "No", "No internet service"])
online_backup = st.sidebar.selectbox("Online Backup", ["Yes", "No", "No internet service"])
device_protection = st.sidebar.selectbox("Device Protection", ["Yes", "No", "No internet service"])
tech_support = st.sidebar.selectbox("Tech Support", ["Yes", "No", "No internet service"])
streaming_tv = st.sidebar.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
streaming_movies = st.sidebar.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
paperless_billing = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
payment_method = st.sidebar.selectbox(
    "Payment Method", 
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
)
monthly_charges = st.sidebar.number_input("Monthly Charges ($)", value=65.0, step=1.0)
total_charges = st.sidebar.number_input("Total Charges ($)", value=float(tenure * monthly_charges), step=10.0)

# Construct Input DataFrame
input_dict = {
    'gender': gender,
    'SeniorCitizen': senior_citizen,
    'Partner': partner,
    'Dependents': dependents,
    'tenure': tenure,
    'PhoneService': phone_service,
    'MultipleLines': multiple_lines,
    'InternetService': internet_service,
    'OnlineSecurity': online_security,
    'OnlineBackup': online_backup,
    'DeviceProtection': device_protection,
    'TechSupport': tech_support,
    'StreamingTV': streaming_tv,
    'StreamingMovies': streaming_movies,
    'Contract': contract,
    'PaperlessBilling': paperless_billing,
    'PaymentMethod': payment_method,
    'MonthlyCharges': monthly_charges,
    'TotalCharges': total_charges
}

input_df = pd.DataFrame([input_dict])

# Inference Execution
if st.button("Predict Churn Risk"):
    # Preprocess input features
    processed_input = preprocessor.transform(input_df)
    
    # Generate probability
    churn_prob = model.predict_proba(processed_input)[0][1]
    
    st.subheader("Prediction Result")
    
    # Display Risk Level Metric
    st.metric(label="Churn Probability", value=f"{churn_prob * 100:.1f}%")
    
    if churn_prob >= 0.5:
        st.error("⚠️ **High Risk of Churn:** Customer exhibits key retention risk factors. Consider offering a long-term contract discount.")
    else:
        st.success("✅ **Low Risk of Churn:** Customer profile indicates high retention stability.")
