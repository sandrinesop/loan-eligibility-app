import logging
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

logger = logging.getLogger(__name__)

def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
  
    df = df.copy()

    # Categorical columns → mode
    cat_cols = ['Gender', 'Married', 'Dependents', 'Self_Employed',
                'Loan_Amount_Term', 'Credit_History']
    for col in cat_cols:
        if col in df.columns:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            logger.info(f"Imputed '{col}' with mode: {mode_val}")

    # Numerical column → median
    if 'LoanAmount' in df.columns:
        median_val = df['LoanAmount'].median()
        df['LoanAmount'] = df['LoanAmount'].fillna(median_val)
        logger.info(f"Imputed 'LoanAmount' with median: {median_val}")
    assert df.isnull().sum().sum() == 0, f"NaNs remain after imputation:\n{df.isnull().sum()}"
    return df


def convert_column_types(df: pd.DataFrame) -> pd.DataFrame:
   
    df = df.copy()
    for col in ['Credit_History', 'Loan_Amount_Term']:
        if col in df.columns:
            df[col] = df[col].astype('object')
    logger.info("Converted Credit_History and Loan_Amount_Term to object type.")
    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    
    df = df.copy()

    # Drop ID column if present
    if 'Loan_ID' in df.columns:
        df.drop('Loan_ID', axis=1, inplace=True)
        logger.info("Dropped 'Loan_ID' column.")

    # One-hot encode categorical features
    cat_cols = ['Gender', 'Married', 'Dependents', 'Education',
                'Self_Employed', 'Property_Area']
    df = pd.get_dummies(df, columns=cat_cols, dtype=int)

    # Encode target variable
    if 'Loan_Approved' in df.columns:
        df['Loan_Approved'] = df['Loan_Approved'].replace({'Y': 1, 'N': 0}).astype(int)
    logger.info(f"Encoding complete. Shape after encoding: {df.shape}")
    return df


def scale_features(xtrain, xtest, scaler_path: str = "models/scaler.pkl"):
  
    scaler = MinMaxScaler()
    xtrain_scaled = scaler.fit_transform(xtrain)
    xtest_scaled = scaler.transform(xtest)

    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    joblib.dump(scaler, scaler_path)
    logger.info(f"Scaler saved to {scaler_path}")

    return xtrain_scaled, xtest_scaled


def preprocess_pipeline(filepath: str):
    
    from sklearn.model_selection import train_test_split
    from src.data_loader import load_data

    df = load_data(filepath)
    df = convert_column_types(df)
    df = impute_missing_values(df)
    df = encode_features(df)

    x = df.drop('Loan_Approved', axis=1)
    y = df['Loan_Approved'].astype(int)
    feature_columns = x.columns.tolist()

    xtrain, xtest, ytrain, ytest = train_test_split(
    x, y, test_size=0.2, stratify=y, random_state=42)
    
    logger.info(f"ytrain dtype: {ytrain.dtype}, unique values: {ytrain.unique()}")

    xtrain_scaled, xtest_scaled = scale_features(xtrain, xtest)

    logger.info("Preprocessing pipeline complete.")
    print("TRAINING COLUMNS:", x.columns.tolist())
    return xtrain_scaled, xtest_scaled, ytrain, ytest, feature_columns