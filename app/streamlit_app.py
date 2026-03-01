import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load model and assets
@st.cache_resource
def pipe_and_threshold():
    try:
        full_pipe = joblib.load("./models/full_pipeline.joblib")
        threshold = joblib.load("./models/best_threshold.joblib")
        return full_pipe, float(threshold)
    except FileNotFoundError as e:
        st.error(f"Model files not found: {e}")
        st.stop()

full_pipe, best_threshold = pipe_and_threshold()

# Page config and layout

st.set_page_config(
    page_title="Telco Churn Predictor",
    page_icon="📉",
    layout="wide"
)

# App Title and Desciption

st.title("Telco Customer Churn Predictor")
st.markdown("""
End-to-end ML project • XGBoost • ROC-AUC ~0.84 (5-fold CV)
"""
)

with st.sidebar:
    st.header("Project Info")
    st.markdown("""
    - **Model**: XGBoost (trained on Telco Customer Churn dataset)
    - **Cross-validation**: 5-fold stratified → ROC-AUC 0.8392 +- 0.0107
    - **Decision threshold**: {:.3f} (optimized via F1-score)
    - **GitHub**: [https://github.com/Sadip08/customer_churn_prediction.git]
    """.format(best_threshold))

    st.markdown("---")
    st.info("This is a demo – real-world usage would include more features & monitoring.")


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

if st.button("Calculate Churn Risk", type="primary", use_container_width=True):
    with st.spinner("Making prediction..."):
        # Full pipeline handles preprocessing + prediction
        prob = full_pipe.predict_proba(input_df)[0][1]
        risk_category = "High" if prob >= best_threshold else "Medium" if prob >= 0.20 else "Low"
        
        # Visual result
        st.subheader("Prediction Result")
        
        col_res1, col_res2 = st.columns([2, 3])
        
        with col_res1:
            st.metric(
                label="Churn Probability",
                value=f"{prob:.1%}",
                delta=None,
                delta_color="inverse"
            )
        
        with col_res2:
            if risk_category == "High":
                st.error(f"**HIGH RISK** (≥ {best_threshold:.0%} threshold)")
                st.markdown("**Likely to churn soon**")
            elif risk_category == "Medium":
                st.warning(f"**MEDIUM RISK**")
                st.markdown("**At-risk – monitor closely**")
            else:
                st.success(f"**LOW RISK**")
                st.markdown("**Appears stable**")
        
        # Business recommendation
        st.markdown("#### Recommended Action")
        if prob >= best_threshold:
            st.markdown("""
            - Offer **discount / loyalty credit**
            - Provide **free Tech Support** or **Online Security** trial
            - Suggest upgrading to **One/Two-year contract**
            """)
        elif prob >= 0.20:
            st.markdown("Send satisfaction survey or small upsell offer")
        else:
            st.markdown("No immediate action needed – continue standard engagement")    