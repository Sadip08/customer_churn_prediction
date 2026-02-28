import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load saved model and preprocessor

@st.cache_resource
def load_assets():
    preprocessor = joblib.load("./models/preprocessor.joblib")
    model = joblib.load("./models/xgboost_churn_v1.joblib")
    return preprocessor, model


preprocessor, model = load_assets()

# App Title and Desciption

st.title("Telco Customer Churn Predictor")
st.markdown("""
Predict the probability a customer will churn and get retention suggestions.
Built with XGBoost (ROC-AUC ~0.85) on the classic Telco dataset.
"""
)

st.sidebar.header("About")
st.sidebar.markdown("""
- **Model**: XGBoost  
- **Key drivers**: Contract type, tenure, tech support, monthly charges  
- **GitHub**: []  
- **Made for**: Portfolio Building
""")

# Input Form - key features

st.header("Enter Customer Details")

col1, col2 = st.columns(2)

with col1:
    tenure = st.number_input("Tenure (months)", min_value = 0, max_value = 72, value = 12, step =1 )
    monthly_charges = st.number_input("Monthly charges ($)", min_value = 10.0, max_value = 150.0, value = 70.0, step = 5.0 )
    gender = st.selectbox("Gender", options= ["Male", "Female"])
    contract = st.selectbox("Contract type", options = ["Month-to-month", "One year", "Two year"])
    payment_method = st.selectbox("Payment method", options = ["Electronic check", "Mailed Check", "Bank Transfer (automatic)", "Credit Card (automatic)"])

with col2:
    senior_citizen = st.selectbox("Senior Citizen ?", options = ["No", "Yes"])
    partner = st.selectbox("Has Partner ?", options = ["No", "Yes"])
    dependents = st.selectbox("Has Dependents ?", options = ["No", "Yes"])
    tech_support = st.selectbox("Has Tech Support ?", options = ["No", "Yes", "No internet service"])
    online_security = st.selectbox("Has Online Security ?", options = ["No", "Yes", "No internet service"])

# Create input Dataframe 

input_df = pd.DataFrame([{
    "tenure": tenure,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": tenure * monthly_charges,
    "gender" : gender,
    "SeniorCitizen" : 0 if senior_citizen == "No" else 1,
    "Partner" : partner,
    "Dependents" : dependents,
    "PhoneService": 'Yes',  # default: Yes for simplicity
    "MultipleLines": 'No',  # default: No
    "InternetService": 'Fiber optic' if tech_support != "No internet service" else 'No',  # infer from tech support
    "OnlineSecurity" : online_security,
    "OnlineBackup" : "No" if online_security == "No" else "Yes",  # infer from online security
    "DeviceProtection" : "No" if online_security == "No" else "Yes",  # infer from online security
    "TechSupport" : tech_support,
    "StreamingTV" : "No",
    "StreamingMovies" : "No",
    "Contract" : contract,
    "PaperlessBilling" : "No",
    "PaymentMethod" : payment_method
}])

# Predict Button

if st.button("Predict Churn Probability", type="primary"):
    input_transformed = preprocessor.transform(input_df)

    prob = model.predict_proba(input_transformed)[0][1]
    risk_level = "High" if prob > 0.5 else "Low" if prob < 0.2 else "Medium"
    
    st.subheader("Prediction Result")
    st.metric(label = "Churn Probability", value=f"{prob:.1%}", delta = None)

    if risk_level == "High":
        st.error(f"{risk_level} Risk - Customer is likely to churn soon.")
        st.markdown("Recommended Actions : Offer Discounts/ Free tech support trail")
    
    elif risk_level == "Medium":
        st.warning(f"{risk_level} Risk - Monitor closely")
        st.markdown("Recommended Actions : Send satisfaction survey or loyalty offer.")

    else:
        st.success(f"{risk_level} Risk - Customer is likely to stay.")
        st.markdown("Recommended Actions : Keep up the good work!")

    