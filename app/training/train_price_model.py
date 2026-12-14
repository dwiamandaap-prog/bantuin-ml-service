"""
FR-09: melatih model regresi harga dari dataset sintetis (lihat
generate_synthetic_data.py). Jalankan generate_synthetic_data.py dulu
sebelum script ini.

    python -m app.training.generate_synthetic_data
    python -m app.training.train_price_model
"""
import pandas as pd
import joblib
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "synthetic_pricing_data.csv"
MODEL_DIR = BASE_DIR / "models" / "artifacts"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def train():
    df = pd.read_csv(DATA_PATH)

    X = df[["category", "distance_km", "urgency", "hour_of_day"]]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["category", "urgency"]),
    ], remainder="passthrough")

    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=100, random_state=42)),
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(f"MAE: Rp {mae:,.0f}")
    print(f"R^2: {r2:.3f}")

    joblib.dump(pipeline, MODEL_DIR / "price_model.pkl")
    print(f"Model tersimpan di {MODEL_DIR / 'price_model.pkl'}")


if __name__ == "__main__":
    train()
