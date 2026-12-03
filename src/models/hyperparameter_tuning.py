
import pandas as pd
import yaml
import mlflow
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

X_train = pd.read_csv("data/splits/X_train.csv")
y_train = pd.read_csv("data/splits/y_train.csv").squeeze()

with open("params.yaml") as f:
    params = yaml.safe_load(f)["random_forest"]

pipeline = Pipeline([
    ("model", RandomForestClassifier())
])

search = RandomizedSearchCV(
    pipeline,
    params["param_distributions"],
    n_iter=params["n_iter"],
    scoring=params["scoring"],
    cv=StratifiedKFold(n_splits=params["cv"], shuffle=True, random_state=42),
    n_jobs=-1,
    random_state=42
)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("smart water leak detection")

with mlflow.start_run(run_name="Random Forest Tuning"):
    search.fit(X_train, y_train)

    mlflow.log_params(search.best_params_)
    mlflow.log_metric("best_pr_auc", search.best_score_)

    joblib.dump(search.best_estimator_, "src/data/models/random_forest_tuned.joblib")

print("Best parameters:", search.best_params_)
print("Best PR-AUC:", search.best_score_)
