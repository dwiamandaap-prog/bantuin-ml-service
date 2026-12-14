"""
ML Service -- pasangan dari MLClientService.php di backend Laravel.
Jalankan dengan:

    uvicorn main:app --reload --port 8001

Port 8001 harus sama dengan ML_SERVICE_URL di .env Laravel.
"""
from fastapi import FastAPI
from app.routers import classify, pricing, trust_score, sentiment, categories

app = FastAPI(
    title="Campus Task Platform - ML Service",
    description="Melayani kategorisasi tugas, estimasi harga, trust score, dan cek sentimen review.",
    version="1.0.0",
)

app.include_router(classify.router, tags=["classification"])
app.include_router(pricing.router, tags=["pricing"])
app.include_router(trust_score.router, tags=["trust-score"])
app.include_router(sentiment.router, tags=["sentiment"])
app.include_router(categories.router, tags=["categories"])


@app.get("/health")
def health_check():
    """Endpoint sederhana untuk cek service hidup -- berguna untuk monitoring/NFR-16."""
    return {"status": "ok"}
