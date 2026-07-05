import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- PAGE CONFIG ---
st.set_page_config(page_title="Credit Scoring App", layout="wide")
st.title("🏦 Credit Scoring Prediction App")
st.write("Enter your financial details below to predict your creditworthiness.")

# --- LOAD SAVED MODEL ---
@st.cache_resource
def load_model():
    model = joblib.load('credit_model.pkl')
    scaler = joblib.load('scaler.pkl')
    features = joblib.load('feature_columns.pkl')
    return model, scaler, features

model, scaler, feature_columns = load_model()

# --- USER INPUT FORM ---
with st.form("user_form"):
    st.subheader("📋 Personal & Financial Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.number_input("Age (years)", min_value=18, max_value=100, value=30)
        income = st.number_input("Total Annual Income ($)", min_value=0, value=50000, step=1000)
        children = st.number_input("Number of Children", min_value=0, max_value=10, value=0)
        family_members = st.number_input("Total Family Members", min_value=1, max_value=20, value=2)
    
    with col2:
        own_car = st.selectbox("Do you own a car?", ["No", "Yes"])
        own_realty = st.selectbox("Do you own a house/flat?", ["No", "Yes"])
        income_type = st.selectbox("Income Type", ["Working", "Commercial associate", "Pensioner", "Student", "State servant", "Businessman"])
        education = st.selectbox("Education Level", ["Secondary / secondary special", "Higher education", "Incomplete higher", "Primary / secondary", "Academic degree"])
        family_status = st.selectbox("Family Status", ["Married", "Single / not married", "Civil marriage", "Divorced", "Widow"])
        housing = st.selectbox("Housing Type", ["House / apartment", "With parents", "Municipal apartment", "Rented apartment", "Office apartment", "Co-op apartment"])
        occupation = st.selectbox("Occupation Type", ["Laborers", "Core staff", "Sales staff", "Private service staff", "Managers", "Drivers", "High skill tech staff", "Accountants", "Medicine staff", "Security staff", "Cleaning staff", "Cooking staff", "Waiters/barmen staff", "Low-skill Laborers", "Realty agents", "Secretaries", "IT staff", "HR staff"])
    
    submitted = st.form_submit_button("🔍 Predict Credit Score")

# --- PREDICTION ---
if submitted:
    # Create a dictionary with all inputs
    input_data = {
        'CODE_GENDER': ['F' if gender == "Female" else 'M'],
        'AGE': [age],
        'INCOME_PER_MONTH': [income / 12],
        'CHILDREN_TOTAL': [children + family_members],
        'FLAG_OWN_CAR': ['Y' if own_car == "Yes" else 'N'],
        'FLAG_OWN_REALTY': ['Y' if own_realty == "Yes" else 'N'],
        'NAME_INCOME_TYPE': [income_type],
        'NAME_EDUCATION_TYPE': [education],
        'NAME_FAMILY_STATUS': [family_status],
        'NAME_HOUSING_TYPE': [housing],
        'OCCUPATION_TYPE': [occupation]
    }
    
    # Convert to DataFrame
    input_df = pd.DataFrame(input_data)
    
    # --- PREPROCESS (match training data) ---
    categorical_cols = ['CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 
                        'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS', 
                        'NAME_HOUSING_TYPE', 'OCCUPATION_TYPE']
    
    # One-hot encode
    input_encoded = pd.get_dummies(input_df, columns=categorical_cols, drop_first=True)
    
    # Add missing columns (if any) and reorder to match training
    for col in feature_columns:
        if col not in input_encoded.columns:
            input_encoded[col] = 0
    input_encoded = input_encoded[feature_columns]
    
    # Scale
    input_scaled = scaler.transform(input_encoded)
    
    # --- PREDICT ---
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]  # probability of being GOOD
    
    # --- DISPLAY RESULT ---
    st.divider()
    st.subheader("📊 Prediction Result")
    
    col_result1, col_result2 = st.columns(2)
    
    with col_result1:
        if prediction == 1:
            st.success("✅ **Credit Status: GOOD**")
            st.write("You are likely to repay your loan on time.")
        else:
            st.error("❌ **Credit Status: BAD**")
            st.write("You may have difficulty repaying your loan.")
    
    with col_result2:
        st.metric("Confidence Score", f"{probability:.2%}")
        st.write("(Probability that you are a GOOD borrower)")