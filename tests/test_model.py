
import joblib
import pandas as pd
from pathlib import Path

MODEL_PATH = Path("models/best_model.pkl")


def test_model_file_exists():
    assert MODEL_PATH.exists()


def test_model_prediction():
    model = joblib.load(MODEL_PATH)

    sample = pd.DataFrame([{
        "delivery_distance_km": 12.5,
        "items_in_order": 3,
        "warehouse_region": "North",
        "weather_condition": "Clear",
        "shipping_priority": "Standard",
        "dispatch_hour": 14
    }])

    prediction = model.predict(sample)

    assert len(prediction) == 1
    assert prediction[0] in [0, 1]


def test_model_prediction_count():
    model = joblib.load(MODEL_PATH)

    samples = pd.DataFrame([
        {
            "delivery_distance_km": 10.0,
            "items_in_order": 2,
            "warehouse_region": "North",
            "weather_condition": "Clear",
            "shipping_priority": "Standard",
            "dispatch_hour": 12
        },
        {
            "delivery_distance_km": 25.0,
            "items_in_order": 5,
            "warehouse_region": "South",
            "weather_condition": "Rainy",
            "shipping_priority": "Express",
            "dispatch_hour": 18
        }
    ])

    predictions = model.predict(samples)

    assert len(predictions) == 2
