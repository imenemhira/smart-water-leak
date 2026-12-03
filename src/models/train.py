
import logging
from pathlib import Path

import pandas as pd
import mlflow

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import (
    cross_validate,
    StratifiedKFold
)


# Logging configuration
logger = logging.getLogger(__name__)


# MLflow configuration
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("smart water leak detection")


# Load training data
logger.info("Loading training data")

x_train_path = Path("data/splits/X_train.csv")
y_train_path = Path("data/splits/y_train.csv")

x_train = pd.read_csv(x_train_path)
y_train = pd.read_csv(y_train_path).squeeze()

logger.info("Training data loaded successfully")


scaled_models = {
    "Logistic Regression": LogisticRegression(),
    "KNN": KNeighborsClassifier(),
}


tree_models = {
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),

}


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


scoring = {
    "precision": "precision",
    "f1": "f1",
    "recall": "recall",
    "pr_auc": "average_precision"
}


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

        mlflow.log_param("model_name", name)

        mlflow.log_metrics(metrics)

        # Save results
        results.append({
            "model": name,
            **metrics
        })

        logger.info(f"{name} evaluation completed")


results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="pr_auc",
    ascending=False
)

results_path = Path("reports/model_comparison.csv")
results_path.parent.mkdir(parents=True, exist_ok=True)

results_df.to_csv(results_path, index=False)


logger.info("Cross-validation completed")
logger.info("Model comparison saved successfully")
logger.info("All MLflow experiments completed")

print("\nModel Comparison:")
print(results_df.to_string(index=False))
