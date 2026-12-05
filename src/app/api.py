from fastapi import FastAPI,HTTPException
from pathlib import Path
import pandas as pd
import joblib
from pydantic import BaseModel
app= FastAPI(
    title='Smart water leak detection API ',
    description='Machine learning API for detecting water leaks',
    version ='1.0.0'
)

@app.get('/')
def home ():
    return {' this api is working '}

MODEL_PATH=Path('models/water_leak_pipeline.joblib')
model=joblib.load(MODEL_PATH)

class SensorData(BaseModel):
    AvgDemand_PercentDiff: float
    AvgPressure_PercentDiff: float
    Link1_PercentDiff: float
    Link2_PercentDiff: float
    Link3_PercentDiff: float
    Link4_PercentDiff: float

@app.post('/predict')
def predict(data:SensorData):
    input_data=pd.DataFrame([data.model_dump()])
    prediction=model.predict(input_data)[0]
    if prediction==1 :
        result='water leak detected'
    else :
        result='no water leak'
    return {
        'prediction':int(prediction),
        'result':result
    }