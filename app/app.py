import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from src.predict import predict_single
from src.utils import setup_logging

setup_logging(log_filename="app.log")

# ── Page configuration ──────────────────────────────────────
st.set_page_config(
    page_title="Loan Eligibility Predictor",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 Loan Eligibility Prediction")
st.markdown("Fill in the applicant details below to check loan eligibility.")

# ── Input Form ───────────────────────────────────────────────
with st.form("loan_form"):
    st.subheader("Personal Information")
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])

    with col2:
        self_employed = st.selectbox("Self Employed", ["No", "Yes"])
        property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
        credit_history = st.selectbox("Credit History", ["Good (1.0)", "Bad (0.0)"])
        loan_term = st.selectbox("Loan Amount Term (months)",
                                  ["360.0", "180.0", "240.0", "120.0", "60.0", "300.0", "480.0"])

    st.subheader("Financial Information")
    col3, col4, col5 = st.columns(3)
    with col3:
        applicant_income = st.number_input("Applicant Income ($)", min_value=0, value=5000)
    with col4:
        coapplicant_income = st.number_input("Coapplicant Income ($)", min_value=0, value=0)
    with col5:
        loan_amount = st.number_input("Loan Amount ($1,000s)", min_value=1, value=120)

    st.subheader("Model Selection")
    model_choice = st.selectbox("Choose Model",
                                 ["random_forest", "logistic_regression", "decision_tree"])

    submitted = st.form_submit_button("🔍 Check Eligibility")

# ── Prediction ───────────────────────────────────────────────
if submitted:
    # Validate inputs
    if applicant_income <= 0:
        st.error("Applicant income must be greater than 0.")
    else:
        credit_val = "1.0" if "Good" in credit_history else "0.0"

        input_data = {
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_term,
            "Credit_History": credit_val,
            "Property_Area": property_area
        }

        try:
            result = predict_single(input_data, model_name=model_choice)

            st.divider()
            if result["prediction"] == "Approved":
                st.success(f"✅ **LOAN APPROVED**")
            else:
                st.error(f"❌ **LOAN DENIED**")

            st.metric(label="Model Confidence", value=f"{result['probability']*100:.1f}%")
            st.caption(f"Model used: `{model_choice}`")

        except FileNotFoundError as e:
            st.error(f"Models not found. Please run main.py first.\n\n{e}")

        except ValueError as e:
            st.warning(f"Invalid input: {e}")

        except Exception as e:
            st.error(f"Unexpected error: {e}")
            
        