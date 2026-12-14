# ML Service -- Platform Jasa Pekerjaan Ringan Kampus

Service Python (FastAPI) yang menjadi pasangan dari `MLClientService.php`
di backend Laravel (NFR-14: ML Service berjalan terpisah dari proses
backend monolitik).

## Endpoint

| Endpoint | Dipanggil dari (Laravel) | Fungsi |
|---|---|---|
| `POST /classify` | `MLClientService::classifyTask()` | Kategorisasi & deteksi urgensi dari deskripsi tugas (FR-07) |
| `POST /predict-price` | `MLClientService::suggestPrice()` | Estimasi harga wajar (FR-09) |
| `POST /predict-trust-score` | `MLClientService::predictTrustScore()` | Prediksi trust score (FR-25/26) |
| `POST /sentiment-check` | `MLClientService::checkSentimentMismatch()` | Deteksi mismatch rating vs sentimen (FR-27) |
| `GET /health` | monitoring | Cek service hidup |

**Semua endpoint selain `/health` akan merespons HTTP 503 jika model belum
dilatih/belum ada file `.pkl`.** Ini disengaja: `MLClientService.php` di
Laravel menangkap kegagalan ini dan otomatis fallback ke logic rule-based,
jadi backend tetap bisa dijalankan dan didemokan walau ML Service belum
selesai dilatih.

## Cara Menjalankan

```bash
pip install -r requirements.txt

# 1. Bangkitkan dataset sintetis untuk harga & trust score (cold-start bootstrap)
python -m app.training.generate_synthetic_data

# 2. Latih seluruh model
python -m app.training.train_task_classifier
python -m app.training.train_price_model
python -m app.training.train_trust_score_model

# 3. Jalankan server (port HARUS sama dengan ML_SERVICE_URL di .env Laravel)
uvicorn main:app --reload --port 8001
```

Dokumentasi interaktif otomatis tersedia di `http://localhost:8001/docs`
(Swagger UI bawaan FastAPI) -- berguna untuk demo ke dosen tanpa perlu
Postman.

## Soal Sumber Data (Penting Untuk Laporan/Sidang)

Tiga model di sini punya sumber data yang BERBEDA, sesuai diskusi
penanganan cold-start sebelumnya:

1. **Klasifikasi tugas** (`train_task_classifier.py`) -- dilatih dari
   `app/data/seed_task_descriptions.csv`, dataset kecil yang dibuat manual
   (40 contoh deskripsi tugas kampus). Ini **bukan data sintetis acak**,
   tapi juga **bukan data pengguna asli** -- ini "seed data" hasil kurasi
   manual untuk memberi model titik awal yang masuk akal.

2. **Harga & trust score** (`train_price_model.py`,
   `train_trust_score_model.py`) -- dilatih dari dataset **sintetis**
   (`generate_synthetic_data.py`) yang dibangkitkan dari formula yang sama
   dengan fallback rule-based di Laravel, ditambah noise. Ini mendemonstrasikan
   pipeline ML bekerja end-to-end, dengan transparansi penuh bahwa datanya
   simulasi, bukan transaksi nyata.

3. **Sentiment check** -- tidak memakai model terlatih sama sekali,
   melainkan pendekatan lexicon-based sederhana (lihat
   `app/models/sentiment_checker.py`). Cukup untuk skeleton; bisa diganti
   model klasifikasi sentimen terlatih nanti.

## Catatan Evaluasi Model (Keterbatasan Jujur)

Saat ini sudah dijalankan & diuji:
- Model kategori tugas: akurasi ~88% pada test set 8 sampel (dataset masih
  sangat kecil -- **40 baris total**, jadi evaluasi ini indikatif, bukan
  final). Model urgensi performanya masih lemah (~38%) karena sinyal
  urgensi dari teks jauh lebih sedikit/samar dibanding kategori.
- Model harga & trust score (sintetis): R² di atas 0.9 -- wajar karena
  data memang dibangkitkan dari formula yang hampir linear, bukan bukti
  model "pintar", melainkan bukti pipeline bekerja dengan benar.

**Rekomendasi untuk laporan skripsi:** jelaskan keterbatasan dataset kecil
ini secara eksplisit sebagai bagian dari evaluasi, dan sebutkan rencana
pengumpulan data nyata (misalnya dari periode testing aplikasi) sebagai
langkah lanjutan -- ini justru menunjukkan pemahaman metodologi ML yang
baik, bukan kelemahan.

## Retraining dengan Data Asli (Langkah Lanjutan)

Begitu ada data transaksi asli (dari testing/pemakaian nyata):
1. Export data tugas, trust score log, dan review dari database Laravel
   (lihat tabel `tasks`, `trust_score_logs`, `reviews`).
2. Gabungkan/ganti isi `app/data/*.csv` dengan data asli tersebut.
3. Jalankan ulang script training yang relevan.
4. Model baru otomatis terpakai saat service di-restart (model dimuat
   sekali lewat `lru_cache` saat pertama kali endpoint dipanggil).

## Testing (Formal, Bukan Ad Hoc)

Sebelumnya endpoint hanya diuji manual sekali lewat `TestClient` di terminal.
Sekarang ada test suite pytest yang bisa dijalankan kapan saja:

```bash
pytest tests/ -v
```

`tests/conftest.py` otomatis melatih ulang semua model dari data seed +
sintetis sebelum test jalan (`ensure_models_trained`, session-scoped,
`autouse=True`) -- jadi test selalu deterministik, tidak bergantung apakah
kamu sudah training manual sebelumnya.

Selain test validasi skema (reject input di luar rentang), ada **sanity
check arah hubungan** yang penting untuk laporan:
`test_good_track_record_scores_higher_than_bad` di `tests/test_trust_score.py`
memverifikasi model benar-benar menilai user dengan rekam jejak bagus lebih
tinggi daripada yang buruk -- bukan cuma "modelnya jalan tanpa error", tapi
"modelnya belajar pola yang masuk akal secara bisnis".

## Evaluasi Model Formal

```bash
python -m app.evaluation.evaluate_models
```

Menyimpan laporan metrik (akurasi, MAE, R\u00b2) sebagai JSON dengan timestamp
di `app/evaluation/reports/`, plus `latest.json` yang selalu menunjuk ke
hasil terbaru. Ini mengubah evaluasi dari "muncul sekali di terminal lalu
hilang" menjadi riwayat yang bisa dibandingkan dari waktu ke waktu --
terutama berguna untuk membandingkan metrik SEBELUM vs SESUDAH retraining
dengan data asli (lihat bagian berikut).

## Retraining dengan Data Transaksi Asli

```bash
python -m app.training.retrain_from_real_data --source both
```

Baca docstring lengkap di `app/training/retrain_from_real_data.py` untuk
format kolom CSV yang harus diexport dari Laravel (tabel `tasks` untuk
harga, `trust_score_logs` untuk trust score). Script ini **otomatis
menggabungkan data asli dengan data sintetis** kalau data asli masih sedikit
(< 50 baris) supaya model tidak overfit ke sampel kecil -- begitu data asli
sudah cukup banyak, data sintetis otomatis tidak dipakai lagi. Sudah diuji
dengan data dummy dan berhasil menggabung serta melatih ulang dengan benar.

## Deployment (Docker)

```bash
docker build -t campus-task-ml-service .
docker run -p 8001:8001 -v ml-model-artifacts:/app/app/models/artifacts campus-task-ml-service
```

`entrypoint.sh` otomatis menjalankan training kalau folder `artifacts`
kosong (container pertama kali jalan), supaya endpoint tidak langsung
mengembalikan 503. Lihat `docker-compose.example.yml` untuk potongan konfigurasi
yang bisa digabung ke docker-compose utama bersama Laravel + MySQL + Reverb
saat masuk ke Fase 11 (Deployment).

## Struktur Folder

```
ml-service/
├── main.py                        # entry point FastAPI
├── requirements.txt
├── Dockerfile
├── entrypoint.sh                  # auto-training saat container pertama kali jalan
├── docker-compose.example.yml
├── app/
│   ├── schemas.py                 # kontrak request/response (selaras MLClientService.php)
│   ├── routers/                   # endpoint per fungsi
│   ├── models/                    # wrapper load model + inference
│   │   └── artifacts/             # file .pkl hasil training (di-gitignore)
│   ├── training/                  # script training, generate dataset, retrain dari data asli
│   ├── evaluation/                # evaluasi model formal + riwayat laporan JSON
│   │   └── reports/
│   └── data/                      # dataset seed & sintetis
└── tests/                         # test suite pytest (15 test, semua lulus)
```
