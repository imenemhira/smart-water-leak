
import logging
from pathlib import Path

import pandas as pd
import yaml
import mlflow
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold
)


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
PARAMS_PATH = PROJECT_ROOT / "params.yaml"


# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# Load training data
logger.info("Loading training data")

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()

logger.info("Training data loaded successfully")


# Load hyperparameters
with open(PARAMS_PATH, "r") as f:

    params = yaml.safe_load(f)["random_forest"]


# Create pipeline
pipeline = Pipeline(
    steps=[
        (
            "model",
            RandomForestClassifier(
                random_state=42,
                n_jobs=1
            )
        )
    ]
)


# Cross-validation configuration
cv = StratifiedKFold(
    n_splits=params["cv"],
    shuffle=True,
    random_state=42
)


# Randomized Search
search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=params["param_distributions"],
    n_iter=params["n_iter"],
    scoring=params["scoring"],
    cv=cv,
    n_jobs=-1,
    random_state=42,
    verbose=1,
    refit=True
)


# MLflow configuration
mlflow.set_tracking_uri(
    f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
)

mlflow.set_experiment("smart water leak detection")


# Train and tune model
logger.info("Starting Random Forest hyperparameter tuning")

with mlflow.start_run(run_name="Random Forest Tuning"):

    search.fit(X_train, y_train)

    # Best model and parameters
    best_model = search.best_estimator_

    best_params = search.best_params_
    best_score = search.best_score_

    # Log parameters
    mlflow.log_params(best_params)

    mlflow.log_param(
        "model_name",
        "Random Forest"
    )

    mlflow.log_param(
        "n_iter",
        params["n_iter"]
    )

    mlflow.log_param(
        "cv_folds",
        params["cv"]
    )

    # Log best score
    mlflow.log_metric(
        "best_pr_auc",
        best_score
    )

    # Save best model
    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = MODELS_DIR / "random_forest_tuned.joblib"

    joblib.dump(
        best_model,
        model_path
    )

    # Log model artifact
    mlflow.log_artifact(
        str(model_path),
        artifact_path="models"
    )

    logger.info("Random Forest tuning completed")


# Display results
print("\nRandom Forest Tuning Results")

print("\nBest parameters:")
print(best_params)

print(f"\nBest PR-AUC: {best_score:.4f}")

print(f"\nModel saved at: {model_path}")
