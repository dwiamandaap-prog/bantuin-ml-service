"""Wrapper pemuatan model prediksi harga."""
import joblib
import pandas as pd
from pathlib import Path
from functools import lru_cache

MODEL_DIR = Path(__file__).resolve().parent / "artifacts"


@lru_cache(maxsize=1)
def _load_model():
    path = MODEL_DIR / "price_model.pkl"
    return joblib.load(path) if path.exists() else None


def predict_price(category: str | None, distance_km: float, urgency: str, hour_of_day: int) -> float | None:
    model = _load_model()
    if model is None:
        return None

    input_df = pd.DataFrame([{
        "category": category or "tugas_lain",
        "distance_km": distance_km,
        "urgency": urgency,
        "hour_of_day": hour_of_day,
    }])

    prediction = model.predict(input_df)[0]
    return round(float(prediction), -2)
