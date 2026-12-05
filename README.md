# 💧 Smart Water Leak Detection

An end-to-end Machine Learning and MLOps project designed to detect potential water leaks using sensor data.

The project covers the complete ML lifecycle, from data versioning and model training to experiment tracking, API development, web deployment, and containerization.

## 🚀 Project Overview

Water leaks can lead to significant water waste and infrastructure damage. This project uses Machine Learning to identify potential leaks based on changes in water demand, pressure, and network link measurements.

A Random Forest model is trained to classify whether a water leak is occurring.

## 📊 Model Performance

**Best Model:** Tuned Random Forest

**Best PR-AUC:** 0.9899 (98.99%)

PR-AUC was used as an important evaluation metric because the dataset is highly imbalanced, with approximately 2.23% positive leak samples.

## 🛠️ Technologies & Tools

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas & NumPy | Data processing |
| Scikit-learn | Machine Learning |
| DVC | Data versioning |
| MLflow | Experiment tracking |
| FastAPI | REST API development |
| Streamlit | Interactive web interface |
| Docker | Containerization |
| Git & GitHub | Version control |

## 🏗️ Project Architecture

```text
Raw Dataset
     |
     v
DVC (Data Versioning)
     |
     v
Data Preprocessing
     |
     v
Model Training
     |
     v
Hyperparameter Tuning
     |
     v
MLflow (Experiment Tracking)
     |
     v
Trained Random Forest Pipeline
     |
     v
FastAPI (Prediction API)
     |
     v
Streamlit (Web Dashboard)
     |
     v
Docker (Containerization)
```

## 📁 Project Structure

```text
smart-water-leak/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── water_leak_pipeline.joblib
│
├── src/
│   └── app/
│       ├── api.py
│       └── streamlit_app.py
│
├── notebooks/
├── params.yaml
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── README.md
└── .gitignore
```

## 🤖 Machine Learning

The project explores multiple classification algorithms, including:

- Logistic Regression
- K-Nearest Neighbors
- Decision Tree
- Random Forest
- Extra Trees
- Gradient Boosting

Random Forest achieved the best PR-AUC after hyperparameter tuning.

## 📈 Experiment Tracking with MLflow

MLflow is used to:

- Track model experiments.
- Log hyperparameters.
- Record evaluation metrics.
- Compare different models.
- Track model performance.

Launch the MLflow UI:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open: http://127.0.0.1:5000

## 📦 Data Versioning with DVC

DVC is used to version the dataset and support reproducible data management.

Useful commands:

```bash
dvc init
dvc add data/raw/dataset.csv
dvc status
dvc repro
```

## ⚡ FastAPI

The trained model is served through a REST API.

Run the API locally:

```bash
python -m uvicorn src.app.api:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

## 🖥️ Streamlit Dashboard

An interactive dashboard allows users to enter sensor measurements and receive leak predictions.

Run the dashboard:

```bash
streamlit run src/app/streamlit_app.py
```

## 🐳 Docker

Build the Docker image:

```bash
docker build -t water-leak-api .
```

Run the container:

```bash
docker run -d -p 8000:8000 --name water-api water-leak-api
```

Check running containers:

```bash
docker ps
```

## 📸 Application Screenshots

Add screenshots of your Streamlit dashboard and prediction results here.

```markdown
![Dashboard](screenshots/dashboard.png)

![Prediction](screenshots/prediction.png)

![FastAPI Documentation](screenshots/api_docs.png)
```

## 🎯 Project Objectives

- Build a reliable water leak classification model.
- Handle an imbalanced dataset.
- Track datasets and experiments.
- Develop a reusable prediction API.
- Create an interactive user interface.
- Containerize the application with Docker.
- Apply practical MLOps principles.

## 👩‍💻 Author
imen mhira 
Developed as a Machine Learning and MLOps project.

---

**Built with Python, Machine Learning, and MLOps. 💧**
