"""Wrapper pemuatan model prediksi trust score."""
import joblib
import pandas as pd
from pathlib import Path
from functools import lru_cache

MODEL_DIR = Path(__file__).resolve().parent / "artifacts"


@lru_cache(maxsize=1)
def _load_model():
    path = MODEL_DIR / "trust_score_model.pkl"
    return joblib.load(path) if path.exists() else None


def predict_trust_score(features: dict) -> float | None:
    model = _load_model()
    if model is None:
        return None

    input_df = pd.DataFrame([{
        "completion_rate": features["completion_rate"],
        "campus_verified": int(features["campus_verified"]),
        "account_age_days": features["account_age_days"],
        "completed_tasks_count": features["completed_tasks_count"],
        "cancelled_tasks_count": features["cancelled_tasks_count"],
        "average_rating": features["average_rating"],
    }])

    prediction = model.predict(input_df)[0]
    return round(float(min(max(prediction, 0), 100)), 2)
