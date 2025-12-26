
# Diabetes Classification using Naive Bayes

A machine learning application that predicts diabetes risk using Gaussian Naive Bayes classifier with a FastAPI backend.

## Features

- **Naive Bayes Classification**: Implements Gaussian Naive Bayes for diabetes prediction
- **Data Preprocessing**: Handles missing values, outlier capping, and power transformation
- **FastAPI Service**: REST API for real-time predictions
- **Model Persistence**: Serialized model and transformer artifacts

## Project Structure

```
├── naive-bayes-diabetes-classification.ipynb  # Model training & analysis
├── main.py                                      # FastAPI application
├── models/
│   └── diabetes_bayes_model.joblib             # Trained model
├── transformers/
│   └── diabetes_transformer.joblib             # Power transformer
└── dataset/
    └── diabetes.csv                             # Input dataset
```

## Installation

```bash
pip install numpy pandas scikit-learn seaborn matplotlib fastapi uvicorn joblib
```

## Usage

### Training the Model

Run the Jupyter notebook:
```bash
jupyter notebook naive-bayes-diabetes-classification.ipynb
```

### Starting the API

```bash
uvicorn main:app --reload
```

Visit `http://localhost:8000/docs` for interactive API documentation.

## API Endpoints

**POST** `/predict` - Get diabetes prediction

Request body:
```json
{
  "pregnancies": 1,
  "glucose": 85,
  "blood_pressure": 66,
  "skin_thickness": 29,
  "insulin": 0,
  "bmi": 26.6,
  "pedigree": 0.35,
  "age": 31
}
```

Response:
```json
{
  "prediction": "Healthy",
  "confidence": 78.45,
  "probabilities": {
    "healthy": 0.7845,
    "diabetic": 0.2155
  }
}
```

## Model Performance

The model is evaluated using accuracy, confusion matrix, and ROC-AUC metrics on the test set.
