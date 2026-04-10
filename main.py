from src.utils import setup_logging, ensure_directories
from src.preprocessing import preprocess_pipeline
from src.train import train_all_models
from src.evaluate import evaluate_model, cross_validate_model, compare_models

from src.utils import setup_logging, ensure_directories

def main():
    # ✅ ALWAYS call these two lines first
    setup_logging(log_filename="training.log")
    ensure_directories()

def main():
    setup_logging()
    ensure_directories()

    # Step 1: Preprocess
    xtrain, xtest, ytrain, ytest, cols = preprocess_pipeline("data/credit.csv")

    # Step 2: Train
    models = train_all_models(xtrain, ytrain)

    # Step 3: Evaluate
    results = {}
    for name, model in models.items():
        results[name] = evaluate_model(model, xtest, ytest, model_name=name)
        cross_validate_model(model, xtrain, ytrain, model_name=name)

    # Step 4: Compare
    compare_models(results)

if __name__ == "__main__":
    main()