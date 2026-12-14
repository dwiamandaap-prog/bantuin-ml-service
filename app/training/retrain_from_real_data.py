"""
Melatih ulang model HARGA dan TRUST SCORE memakai data transaksi ASLI yang
diexport dari database Laravel -- menggantikan/melengkapi dataset sintetis
begitu aplikasi sudah berjalan dan punya histori transaksi nyata.

=== CARA EXPORT DATA DARI LARAVEL ===

1) Data harga (dari tabel `tasks`, hanya yang statusnya sudah 'confirmed'
   supaya harga final sudah pasti disepakati kedua pihak), kolom HARUS
   persis: category, distance_km, urgency, hour_of_day, price

   DB::table('tasks')->where('status', 'confirmed')->get()->map(function ($t) {
       return [
           'category' => $t->category,
           'distance_km' => ..., // hitung pakai GeoService::distanceInKm()
           'urgency' => $t->urgency,
           'hour_of_day' => Carbon::parse($t->created_at)->hour,  // use Carbon namespace di atas file
           'price' => $t->final_price,
       ];
   });
   // lalu simpan sebagai CSV ke app/data/real_pricing_data.csv

2) Data trust score (dari tabel `trust_score_logs`), kolom HARUS persis:
   completion_rate, campus_verified, account_age_days, completed_tasks_count,
   cancelled_tasks_count, average_rating, trust_score

   Kolom `features_snapshot` di trust_score_logs sudah JSON dengan struktur
   fitur yang sama -- tinggal flatten jadi CSV, gabung dengan kolom `score`.
   Simpan sebagai app/data/real_trust_score_data.csv

=== CARA PAKAI ===

    python -m app.training.retrain_from_real_data --source price
    python -m app.training.retrain_from_real_data --source trust_score
    python -m app.training.retrain_from_real_data --source both   (default)

Kalau data asli masih SEDIKIT (< MIN_REAL_ROWS_STANDALONE baris), script ini
otomatis MENGGABUNGKAN data asli dengan data sintetis (bukan menggantikan
total) supaya model tidak overfit ke sampel kecil. Begitu data asli sudah
cukup banyak, data sintetis otomatis tidak dipakai lagi.
"""
import argparse
from pathlib import Path

import pandas as pd

from app.training.generate_synthetic_data import generate_pricing_data, generate_trust_score_data
from app.training.train_price_model import train as train_price_model
from app.training.train_trust_score_model import train as train_trust_score_model

MIN_REAL_ROWS_STANDALONE = 50

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


def _prepare_dataset(real_path: Path, required_cols: set, synthetic_generator, synthetic_n: int) -> pd.DataFrame:
    real_df = pd.read_csv(real_path)

    missing = required_cols - set(real_df.columns)
    if missing:
        raise ValueError(
            f"Kolom berikut hilang dari {real_path.name}: {missing}. "
            f"Cek kembali format export sesuai docstring file ini."
        )

    if len(real_df) >= MIN_REAL_ROWS_STANDALONE:
        print(f"[{real_path.name}] Data asli cukup banyak ({len(real_df)} baris) -- "
              f"dipakai BERDIRI SENDIRI tanpa data sintetis lagi.")
        return real_df

    print(f"[{real_path.name}] Data asli masih sedikit ({len(real_df)} baris, "
          f"ambang: {MIN_REAL_ROWS_STANDALONE}) -- digabung dengan data sintetis "
          f"agar model tidak overfit ke sampel kecil.")
    synthetic_df = synthetic_generator(synthetic_n)
    return pd.concat([synthetic_df, real_df], ignore_index=True)


def retrain_price():
    real_path = DATA_DIR / "real_pricing_data.csv"
    if not real_path.exists():
        print(f"[price] File {real_path} tidak ditemukan -- lewati. Lihat docstring untuk cara export.")
        return

    combined = _prepare_dataset(
        real_path,
        required_cols={"category", "distance_km", "urgency", "hour_of_day", "price"},
        synthetic_generator=generate_pricing_data,
        synthetic_n=400,
    )
    combined.to_csv(DATA_DIR / "synthetic_pricing_data.csv", index=False)
    train_price_model()


def retrain_trust_score():
    real_path = DATA_DIR / "real_trust_score_data.csv"
    if not real_path.exists():
        print(f"[trust_score] File {real_path} tidak ditemukan -- lewati. Lihat docstring untuk cara export.")
        return

    combined = _prepare_dataset(
        real_path,
        required_cols={
            "completion_rate", "campus_verified", "account_age_days",
            "completed_tasks_count", "cancelled_tasks_count", "average_rating", "trust_score",
        },
        synthetic_generator=generate_trust_score_data,
        synthetic_n=500,
    )
    combined.to_csv(DATA_DIR / "synthetic_trust_score_data.csv", index=False)
    train_trust_score_model()


def main():
    parser = argparse.ArgumentParser(description="Retrain model ML dengan data transaksi asli dari Laravel.")
    parser.add_argument("--source", choices=["price", "trust_score", "both"], default="both")
    args = parser.parse_args()

    if args.source in ("price", "both"):
        retrain_price()

    if args.source in ("trust_score", "both"):
        retrain_trust_score()

    print("\nSelesai. Jalankan `python -m app.evaluation.evaluate_models` untuk "
          "membandingkan metrik sebelum/sesudah retraining ini.")


if __name__ == "__main__":
    main()
