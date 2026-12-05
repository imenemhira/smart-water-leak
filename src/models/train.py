
import logging
from pathlib import Path

import pandas as pd
import mlflow

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import RandomForestClassifier

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import (
    cross_validate,
    StratifiedKFold
)


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "splits"
REPORTS_DIR = PROJECT_ROOT / "reports"


# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# MLflow configuration
mlflow.set_tracking_uri(
    f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
)

mlflow.set_experiment("smart water leak detection")


# Load training data
logger.info("Loading training data")

x_train = pd.read_csv(DATA_DIR / "X_train.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()

logger.info("Training data loaded successfully")


# Define models requiring feature scaling
scaled_models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "KNN": KNeighborsClassifier()
}


# Define tree-based models
tree_models = {
    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        random_state=42,
        n_jobs=1
    )
}


# Create model pipelines
pipelines = {}

logger.info("Creating model pipelines")

for name, model in scaled_models.items():

    pipelines[name] = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", model)
        ]
    )


for name, model in tree_models.items():

    pipelines[name] = Pipeline(
        steps=[
            ("model", model)
        ]
    )


# Cross-validation configuration
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# Evaluation metrics
scoring = {
    "precision": "precision",
    "f1": "f1",
    "recall": "recall",
    "pr_auc": "average_precision"
}


# Run experiments
results = []

logger.info("Starting MLflow experiments")

for name, pipeline in pipelines.items():

    logger.info(f"Training {name}")

    with mlflow.start_run(run_name=name):

        scores = cross_validate(
            pipeline,
            x_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        metrics = {
            "precision": scores["test_precision"].mean(),
            "recall": scores["test_recall"].mean(),
            "f1": scores["test_f1"].mean(),
            "pr_auc": scores["test_pr_auc"].mean()
        }

        # Log parameters
        mlflow.log_param("model_name", name)
        mlflow.log_param("cv_folds", 5)

        # Log metrics
        mlflow.log_metrics(metrics)

        # Save results
        results.append({
            "model": name,
            **metrics
        })

        logger.info(
            f"{name} completed | "
            f"PR-AUC: {metrics['pr_auc']:.4f}"
        )


# Create model comparison report
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="pr_auc",
    ascending=False
)


# Save report
REPORTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

results_path = REPORTS_DIR / "model_comparison.csv"

results_df.to_csv(
    results_path,
    index=False
)


logger.info("Cross-validation completed")
logger.info(f"Model comparison saved to {results_path}")
logger.info("All MLflow experiments completed")


print("\nModel Comparison:")
print(results_df.to_string(index=False))
