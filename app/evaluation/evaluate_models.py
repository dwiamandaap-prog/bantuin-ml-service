"""
FR 5.8 (Model Evaluation): menjalankan evaluasi formal seluruh model dan
menyimpan hasilnya sebagai laporan JSON + timestamp -- menggantikan evaluasi
ad hoc yang sebelumnya hanya tampil sekali di terminal saat training.

Dengan laporan tersimpan begini, progres akurasi model bisa dibandingkan
dari waktu ke waktu (misalnya sebelum vs sesudah model dilatih ulang dengan
data asli lewat retrain_from_real_data.py).

Jalankan setelah training:
    python -m app.evaluation.evaluate_models
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models" / "artifacts"
REPORT_DIR = Path(__file__).resolve().parent / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_task_classifier() -> dict:
    df = pd.read_csv(DATA_DIR / "seed_task_descriptions.csv")
    _, X_test, _, y_cat_test, _, y_urg_test = train_test_split(
        df["description"], df["category"], df["urgency"],
        test_size=0.2, random_state=42, stratify=df["category"],
    )

    category_model = joblib.load(MODEL_DIR / "task_category_model.pkl")
    urgency_model = joblib.load(MODEL_DIR / "task_urgency_model.pkl")

    return {
        "category": classification_report(y_cat_test, category_model.predict(X_test), zero_division=0, output_dict=True),
        "urgency": classification_report(y_urg_test, urgency_model.predict(X_test), zero_division=0, output_dict=True),
        "test_size": len(X_test),
        "dataset_size": len(df),
        "dataset_type": "seed_manual",
    }


def evaluate_price_model() -> dict:
    df = pd.read_csv(DATA_DIR / "synthetic_pricing_data.csv")
    X = df[["category", "distance_km", "urgency", "hour_of_day"]]
    y = df["price"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = joblib.load(MODEL_DIR / "price_model.pkl")
    predictions = model.predict(X_test)

    return {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
        "test_size": len(X_test),
        "dataset_size": len(df),
        "dataset_type": "synthetic_bootstrap",
    }


def evaluate_trust_score_model() -> dict:
    df = pd.read_csv(DATA_DIR / "synthetic_trust_score_data.csv")
    df["campus_verified"] = df["campus_verified"].astype(int)
    features = [
        "completion_rate", "campus_verified", "account_age_days",
        "completed_tasks_count", "cancelled_tasks_count", "average_rating",
    ]
    X = df[features]
    y = df["trust_score"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = joblib.load(MODEL_DIR / "trust_score_model.pkl")
    predictions = model.predict(X_test)

    return {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
        "test_size": len(X_test),
        "dataset_size": len(df),
        "dataset_type": "synthetic_bootstrap",
    }


def run_full_evaluation() -> dict:
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "task_classifier": evaluate_task_classifier(),
        "price_model": evaluate_price_model(),
        "trust_score_model": evaluate_trust_score_model(),
    }

    timestamped_path = REPORT_DIR / f"evaluation_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
    timestamped_path.write_text(json.dumps(report, indent=2))

    # "latest.json" selalu menunjuk ke evaluasi paling baru -- memudahkan
    # cek cepat tanpa harus tahu nama file timestamp-nya.
    (REPORT_DIR / "latest.json").write_text(json.dumps(report, indent=2))

    print(f"Laporan evaluasi tersimpan di: {timestamped_path}")
    print(f"  - Task classifier (kategori): akurasi {report['task_classifier']['category']['accuracy']:.2%}")
    print(f"  - Task classifier (urgensi):  akurasi {report['task_classifier']['urgency']['accuracy']:.2%}")
    print(f"  - Price model:  MAE Rp{report['price_model']['mae']:,.0f}, R\u00b2 {report['price_model']['r2']:.3f}")
    print(f"  - Trust score:  MAE {report['trust_score_model']['mae']:.2f} poin, R\u00b2 {report['trust_score_model']['r2']:.3f}")

    return report


if __name__ == "__main__":
    run_full_evaluation()
