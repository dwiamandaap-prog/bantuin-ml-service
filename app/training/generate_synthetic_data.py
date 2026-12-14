"""
FR-09 & FR-25 (cold-start): membangkitkan dataset sintetis untuk melatih
model harga & trust score pada tahap awal, SEBELUM ada data transaksi asli.

Formula dasar di sini SENGAJA dibuat identik dengan fallback rule-based di
sisi Laravel (PricingService.php & TrustScoreService.php) + noise acak, agar
model ML belajar pola yang masuk akal secara bisnis, bukan pola acak.

PENTING untuk laporan/sidang: jelaskan secara eksplisit bahwa dataset ini
sintetis/bootstrap, bukan data pengguna asli. Begitu ada data transaksi
nyata (walau dari testing beberapa minggu), gunakan app/training/retrain_*
(lihat README) untuk menggantikan/menggabungkan dataset ini dengan data asli.
"""
import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CATEGORIES = ["print", "titip_beli", "antar_barang", "tugas_lain"]
URGENCY_MULTIPLIER = {"low": 1.0, "normal": 1.1, "high": 1.3}

BASE_FARE = 3000
PER_KM_RATE = 2000


def generate_pricing_data(n=400) -> pd.DataFrame:
    rows = []
    for _ in range(n):
        category = RNG.choice(CATEGORIES)
        distance_km = round(float(RNG.uniform(0.2, 5.0)), 2)
        urgency = RNG.choice(list(URGENCY_MULTIPLIER.keys()), p=[0.3, 0.5, 0.2])
        hour_of_day = int(RNG.integers(6, 23))

        base_price = (BASE_FARE + distance_km * PER_KM_RATE) * URGENCY_MULTIPLIER[urgency]

        # jam sibuk (11-13 & 17-19) sedikit menaikkan harga wajar, mensimulasikan
        # pola permintaan tinggi -- supaya model punya sesuatu yang "nyata" untuk dipelajari
        if hour_of_day in (11, 12, 13, 17, 18, 19):
            base_price *= 1.08

        noise = RNG.normal(loc=0, scale=base_price * 0.07)
        final_price = max(base_price + noise, BASE_FARE)

        rows.append({
            "category": category,
            "distance_km": distance_km,
            "urgency": urgency,
            "hour_of_day": hour_of_day,
            "price": round(final_price, -2),
        })

    return pd.DataFrame(rows)


def generate_trust_score_data(n=500) -> pd.DataFrame:
    rows = []
    for _ in range(n):
        completed = int(RNG.integers(0, 60))
        cancelled = int(RNG.integers(0, 15))
        total = completed + cancelled
        completion_rate = completed / total if total > 0 else 1.0

        campus_verified = bool(RNG.choice([True, False], p=[0.85, 0.15]))
        account_age_days = float(RNG.uniform(1, 400))
        average_rating = float(np.clip(RNG.normal(loc=4.2, scale=0.6), 1, 5))

        # Formula identik dengan bobot rule-based di TrustScoreService.php,
        # ditambah noise agar model belajar toleransi/variasi wajar.
        score = (
            completion_rate * 40
            + (1 if campus_verified else 0) * 20
            + min(account_age_days / 90, 1) * 15
            + (average_rating / 5) * 25
        )
        score += RNG.normal(loc=0, scale=3)
        score = float(np.clip(score, 0, 100))

        rows.append({
            "completion_rate": round(completion_rate, 3),
            "campus_verified": campus_verified,
            "account_age_days": round(account_age_days, 1),
            "completed_tasks_count": completed,
            "cancelled_tasks_count": cancelled,
            "average_rating": round(average_rating, 2),
            "trust_score": round(score, 2),
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    pricing_df = generate_pricing_data()
    pricing_df.to_csv(OUT_DIR / "synthetic_pricing_data.csv", index=False)
    print(f"Pricing dataset: {len(pricing_df)} baris -> {OUT_DIR / 'synthetic_pricing_data.csv'}")

    trust_df = generate_trust_score_data()
    trust_df.to_csv(OUT_DIR / "synthetic_trust_score_data.csv", index=False)
    print(f"Trust score dataset: {len(trust_df)} baris -> {OUT_DIR / 'synthetic_trust_score_data.csv'}")
