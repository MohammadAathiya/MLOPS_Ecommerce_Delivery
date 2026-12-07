
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI(title="E-commerce Delivery Status Prediction API")

# Load the trained model
model = joblib.load("models/best_model.pkl")


# Input data format
class DeliveryInput(BaseModel):
    delivery_distance_km: float
    items_in_order: int
    warehouse_region: str
    weather_condition: str
    shipping_priority: str
    dispatch_hour: int


@app.get("/")
def home():
    return {"message": "Delivery Prediction API is running"}


@app.post("/predict")
def predict_delivery(data: DeliveryInput):

    input_data = pd.DataFrame([data.model_dump()])

    prediction = model.predict(input_data)[0]

    status = "delayed" if prediction == 1 else "on_time"

    return {
        "predicted_delivery_status": status
    }
