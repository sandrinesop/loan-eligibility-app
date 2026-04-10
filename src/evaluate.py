import logging
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import cross_val_score, KFold

logger = logging.getLogger(__name__)


def evaluate_model(model, xtest, ytest, model_name: str = "Model"):
    
    ypred = model.predict(xtest)
    acc = accuracy_score(ytest, ypred)
    cm = confusion_matrix(ytest, ypred)
    report = classification_report(ytest, ypred, output_dict=True)

    logger.info(f"{model_name} Accuracy: {acc:.4f}")
    print(f"\n{'='*40}")
    print(f"  {model_name} Evaluation")
    print(f"{'='*40}")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Confusion Matrix:\n{cm}")

    return {"accuracy": acc, "confusion_matrix": cm, "report": report}


def cross_validate_model(model, xtrain, ytrain, n_splits: int = 5, model_name: str = "Model"):
   
    kfold = KFold(n_splits=n_splits)
    scores = cross_val_score(model, xtrain, ytrain, cv=kfold)

    logger.info(f"{model_name} CV Mean Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
    print(f"\n{model_name} Cross-Validation ({n_splits}-fold):")
    print(f"  Scores: {scores}")
    print(f"  Mean:   {scores.mean():.4f}")
    print(f"  Std:    {scores.std():.4f}")

    return {"mean": scores.mean(), "std": scores.std(), "scores": scores}


def compare_models(results: dict):
   
    print("\n" + "="*40)
    print("  Model Comparison")
    print("="*40)
    for name, metrics in results.items():
        print(f"  {name:<30} Accuracy: {metrics['accuracy']:.4f}")