import logging
import os
import joblib
import pandas as pd
import numpy as np
from src.preprocessing import convert_column_types

logger = logging.getLogger(__name__)

MODELS_DIR = "models"

EXPECTED_COLUMNS = [
    'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount',
    'Loan_Amount_Term', 'Credit_History',
    'Gender_Female', 'Gender_Male',
    'Married_No', 'Married_Yes',
    'Dependents_0', 'Dependents_1', 'Dependents_2', 'Dependents_3+',
    'Education_Graduate', 'Education_Not Graduate',
    'Self_Employed_No', 'Self_Employed_Yes',
    'Property_Area_Rural', 'Property_Area_Semiurban', 'Property_Area_Urban',
]


def load_model(model_name: str):
    
    path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
    if not os.path.exists(path):
        logger.error(f"Model file not found: {path}")
        raise FileNotFoundError(
            f"Model '{model_name}' not found. Please run main.py first."
        )
    try:
        model = joblib.load(path)
        logger.info(f"Model loaded: {model_name}")
        return model
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise


def load_scaler():
    path = os.path.join(MODELS_DIR, "scaler.pkl")
    if not os.path.exists(path):
        logger.error("Scaler not found.")
        raise FileNotFoundError(
            "Scaler not found. Please run main.py first."
        )
    try:
        scaler = joblib.load(path)
        logger.info("Scaler loaded.")
        return scaler
    except Exception as e:
        logger.error(f"Failed to load scaler: {e}")
        raise


def validate_input(input_dict: dict):

    if input_dict.get("ApplicantIncome", 0) <= 0:
        raise ValueError("Applicant income must be greater than 0.")

    if input_dict.get("LoanAmount", 0) <= 0:
        raise ValueError("Loan amount must be greater than 0.")

    if input_dict.get("CoapplicantIncome", 0) < 0:
        raise ValueError("Coapplicant income cannot be negative.")

    valid_genders = ["Male", "Female"]
    if input_dict.get("Gender") not in valid_genders:
        raise ValueError(f"Gender must be one of {valid_genders}")

    logger.info("Input validation passed.")


def predict_single(input_dict: dict, model_name: str = "random_forest") -> dict:
  
    validate_input(input_dict)
    
    model = load_model(model_name)
    scaler = load_scaler()

    # Convert to DataFrame
    df = pd.DataFrame([input_dict])

    cat_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']
    df = pd.get_dummies(df, columns=cat_cols, dtype=int)

    for col in EXPECTED_COLUMNS:
      if col not in df.columns:
        df[col] = 0
    df = df[EXPECTED_COLUMNS]

    # Scale
    df_scaled = scaler.transform(df)

    # Predict
    prediction = model.predict(df_scaled)[0]
    probability = model.predict_proba(df_scaled)[0][1]

    result = {
        "prediction": "Approved" if prediction == 1 else "Denied",
        "probability": round(float(probability), 4)
    }
    logger.info(f"Prediction: {result}")
    return result