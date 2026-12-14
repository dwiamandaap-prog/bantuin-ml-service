"""
FR-25/26: melatih model prediksi trust score dari dataset sintetis.
Jalankan generate_synthetic_data.py terlebih dahulu.

    python -m app.training.generate_synthetic_data
    python -m app.training.train_trust_score_model
"""
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "synthetic_trust_score_data.csv"
MODEL_DIR = BASE_DIR / "models" / "artifacts"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "completion_rate", "campus_verified", "account_age_days",
    "completed_tasks_count", "cancelled_tasks_count", "average_rating",
]


def train():
    df = pd.read_csv(DATA_PATH)
    df["campus_verified"] = df["campus_verified"].astype(int)

    X = df[FEATURES]
    y = df["trust_score"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", GradientBoostingRegressor(random_state=42)),
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(f"MAE: {mae:.2f} poin")
    print(f"R^2: {r2:.3f}")

    joblib.dump(pipeline, MODEL_DIR / "trust_score_model.pkl")
    print(f"Model tersimpan di {MODEL_DIR / 'trust_score_model.pkl'}")


if __name__ == "__main__":
    train()
