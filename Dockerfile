FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .

COPY ./models/diabetes_bayes_model.joblib ./models/
COPY ./transformers/diabetes_transformer.joblib ./transformers/

# Expose the port FastAPI runs on
EXPOSE 8000

# Command to run the API using uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]