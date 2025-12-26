from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np


class PatientData(BaseModel):
    pregnancies: int
    glucose: float
    blood_pressure: float
    skin_thickness: float
    insulin: float
    bmi: float
    pedigree: float
    age: int
    


app = FastAPI(title="Diabetes prediction API", description="Bayesian Inference Service")

try:
    model = joblib.load("./models/diabetes_bayes_model.joblib")
    transformer = joblib.load("./transformers/diabetes_transformer.joblib")
except Exception as e:
    print(f"Error loading model artifacts: {e}")


@app.get("/")
def home():
    return {"message": "Diabetes Prediction API is running!"}

@app.post("/predict")
def predict_diabetes(data: PatientData):
    try:
        input_features = np.array([[
            data.pregnancies, data.glucose, data.blood_pressure, 
            data.skin_thickness, data.insulin, data.bmi, 
            data.pedigree, data.age
        ]])
        transformed_data = transformer.transform(input_features)
        prob = model.predict_proba(transformed_data)[0]
        prediction = int(model.predict(transformed_data)[0])
        return {
            "prediction": "Diabetic" if prediction == 1 else "Healthy",
            "confidence": round(float(prob[prediction]) * 100, 2),
            "probabilities": {
                "healthy": round(float(prob[0]), 4),
                "diabetic": round(float(prob[1]), 4)
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))