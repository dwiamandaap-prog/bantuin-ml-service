"""
FR-07: melatih model klasifikasi kategori & urgensi tugas dari deskripsi
teks bebas. Menggunakan TF-IDF + Logistic Regression -- cukup untuk dataset
kecil (skala seed dataset) dan jauh lebih ringan dibanding fine-tune
transformer untuk kebutuhan skripsi/portofolio.

Cara pakai:
    python -m app.training.train_task_classifier

Catatan: seed dataset di app/data/seed_task_descriptions.csv sengaja dibuat
manual (bukan hasil transaksi nyata) sebagai titik awal (cold-start).
Begitu aplikasi berjalan dan deskripsi tugas asli terkumpul, gabungkan data
asli ke file ini (atau buat pipeline retraining terpisah) lalu latih ulang.
"""
import pandas as pd
import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "seed_task_descriptions.csv"
MODEL_DIR = BASE_DIR / "models" / "artifacts"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def train():
    df = pd.read_csv(DATA_PATH)

    X = df["description"]
    y_category = df["category"]
    y_urgency = df["urgency"]

    X_train, X_test, y_cat_train, y_cat_test, y_urg_train, y_urg_test = train_test_split(
        X, y_category, y_urgency, test_size=0.2, random_state=42, stratify=y_category
    )

    category_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    category_pipeline.fit(X_train, y_cat_train)

    urgency_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    urgency_pipeline.fit(X_train, y_urg_train)

    print("=== Evaluasi Model Kategori ===")
    print(classification_report(y_cat_test, category_pipeline.predict(X_test), zero_division=0))

    print("=== Evaluasi Model Urgensi ===")
    print(classification_report(y_urg_test, urgency_pipeline.predict(X_test), zero_division=0))

    joblib.dump(category_pipeline, MODEL_DIR / "task_category_model.pkl")
    joblib.dump(urgency_pipeline, MODEL_DIR / "task_urgency_model.pkl")
    print(f"Model tersimpan di {MODEL_DIR}")


if __name__ == "__main__":
    train()
