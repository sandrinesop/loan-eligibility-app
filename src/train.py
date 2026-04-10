import logging
import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

logger = logging.getLogger(__name__)

MODELS_DIR = "models"


def train_logistic_regression(xtrain, ytrain):
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(xtrain, ytrain)
    logger.info("Logistic Regression trained.")
    return model


def train_decision_tree(xtrain, ytrain):
    model = DecisionTreeClassifier(random_state=42)
    model.fit(xtrain, ytrain)
    logger.info("Decision Tree trained.")
    return model


def train_random_forest(xtrain, ytrain, n_estimators=100, max_depth=None):
   
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42
    )
    model.fit(xtrain, ytrain)
    logger.info("Random Forest trained.")
    return model


def save_model(model, filename: str):
    
    try:
        os.makedirs(MODELS_DIR, exist_ok=True)
        filepath = os.path.join(MODELS_DIR, filename)
        joblib.dump(model, filepath)
        logger.info(f"Model saved to {filepath}")
    except Exception as e:
        logger.error(f"Failed to save model {filename}: {e}")
        raise
    


def train_all_models(xtrain, ytrain):
    
    try:
        models = {
            "logistic_regression": train_logistic_regression(xtrain, ytrain),
            "decision_tree": train_decision_tree(xtrain, ytrain),
            "random_forest": train_random_forest(xtrain, ytrain),
        }
        for name, model in models.items():
            save_model(model, f"{name}.pkl")
        logger.info("All models trained and saved.")
        return models
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise
    