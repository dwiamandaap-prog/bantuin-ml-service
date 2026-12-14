"""
Fixture bersama seluruh test. ensure_models_trained (session-scoped, autouse)
memastikan model SELALU dilatih ulang dari dataset yang ada sebelum test
jalan -- supaya test deterministik dan tidak bergantung pada apakah orang
yang menjalankan `pytest` sudah pernah training manual sebelumnya atau belum.
"""
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))


@pytest.fixture(scope="session", autouse=True)
def ensure_models_trained():
    from app.training.generate_synthetic_data import (
        generate_pricing_data,
        generate_trust_score_data,
        OUT_DIR,
    )
    from app.training.train_task_classifier import train as train_task_classifier
    from app.training.train_price_model import train as train_price_model
    from app.training.train_trust_score_model import train as train_trust_score_model

    generate_pricing_data().to_csv(OUT_DIR / "synthetic_pricing_data.csv", index=False)
    generate_trust_score_data().to_csv(OUT_DIR / "synthetic_trust_score_data.csv", index=False)

    train_task_classifier()
    train_price_model()
    train_trust_score_model()

    yield


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from main import app

    return TestClient(app)
