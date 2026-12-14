#!/bin/bash
set -e

# Kalau model belum pernah dilatih (volume baru/container pertama kali jalan),
# latih dulu dari data seed + sintetis sebelum server dinyalakan -- supaya
# endpoint tidak langsung 503 begitu container start.
if [ ! -f "app/models/artifacts/price_model.pkl" ]; then
    echo "Model belum ditemukan, menjalankan training awal (data seed + sintetis)..."
    python -m app.training.generate_synthetic_data
    python -m app.training.train_task_classifier
    python -m app.training.train_price_model
    python -m app.training.train_trust_score_model
fi

exec uvicorn main:app --host 0.0.0.0 --port 8001
