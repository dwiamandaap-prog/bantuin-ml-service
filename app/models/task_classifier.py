"""
Wrapper pemuatan model klasifikasi tugas. Mengembalikan None jika model
belum dilatih -- router akan merespons 503, memicu fallback rule-based
di sisi Laravel (MLClientService menangkap exception dan lanjut tanpa henti).
"""
import joblib
from pathlib import Path
from functools import lru_cache

MODEL_DIR = Path(__file__).resolve().parent / "artifacts"


@lru_cache(maxsize=1)
def _load_category_model():
    path = MODEL_DIR / "task_category_model.pkl"
    return joblib.load(path) if path.exists() else None


@lru_cache(maxsize=1)
def _load_urgency_model():
    path = MODEL_DIR / "task_urgency_model.pkl"
    return joblib.load(path) if path.exists() else None

def get_valid_categories() -> dict | None:
    category_model = _load_category_model()
    urgency_model = _load_urgency_model()
    if category_model is None or urgency_model is None:
        return None
    return {
        "categories": sorted(category_model.named_steps["clf"].classes_.tolist()),
        "urgencies": sorted(urgency_model.named_steps["clf"].classes_.tolist()),
    }

def classify(description: str) -> dict | None:
    category_model = _load_category_model()
    urgency_model = _load_urgency_model()

    if category_model is None or urgency_model is None:
        return None

    category = category_model.predict([description])[0]
    category_proba = category_model.predict_proba([description]).max()

    urgency = urgency_model.predict([description])[0]

    return {
        "category": category,
        "urgency": urgency,
        "confidence": round(float(category_proba), 3),
    }
