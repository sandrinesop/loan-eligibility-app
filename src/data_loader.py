import os
import logging
import pandas as pd


logger = logging.getLogger(__name__)

def load_data(filepath: str) -> pd.DataFrame:
   
    if not os.path.exists(filepath):
        logger.error(f"Data file not found: {filepath}")
        raise FileNotFoundError(f"Data file not found at: {filepath}")

    try:
        df = pd.read_csv(filepath)
        if df.empty:
            raise ValueError("The loaded dataset is empty.")
        logger.info(f"Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise