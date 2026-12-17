# House Price Prediction — End-to-End MLOps Pipeline

Sistem **House Price Prediction** end-to-end berbasis **MLOps** yang mencakup pipeline pelatihan modular, pelacakan eksperimen dengan **MLflow**, layanan inferensi **FastAPI** dengan validasi **Pydantic v2** ketat, structured JSON logging, pemantauan metrik & data drift dengan **Prometheus** + **Grafana**, serta orkestrasi multi-container menggunakan **Docker Compose**.

---

## Video Demo

Tonton demonstrasi end-to-end proyek melalui tautan berikut:

- **[Tonton Video Demo di Google Drive](https://drive.google.com/file/d/1zr_ITAOdpheT7mOGAG1GVgUoePseN0ql/view?usp=sharing)**

---

## Ringkasan Proyek & Arsitektur MLOps

Proyek ini memprediksi harga jual rumah (`SalePrice` dalam USD) berdasarkan **10 fitur utama** dari dataset *Ames Housing* (`house-prices-advanced-regression-techniques`):
- **7 Fitur Numerik:** `OverallQual`, `GrLivArea`, `GarageCars`, `TotalBsmtSF`, `FullBath`, `YearBuilt`, `LotArea`
- **3 Fitur Kategorikal:** `Neighborhood`, `KitchenQual`, `ExterQual`

### Performa Model Terlatih
Pipeline pelatihan membandingkan 3 model regresi (`ridge`, `random_forest`, dan `gradient_boosting`) dengan transformasi target `log1p/expm1` dan secara otomatis menyimpan model terbaik berdasarkan **RMSE terendah**:

| Atribut | Nilai |
| --- | --- |
| **Model Terbaik** | `gradient_boosting` (`TransformedTargetRegressor`) |
| **RMSE** | `$25,362.06` |
| **MAE** | `$16,536.51` |
| **R²** | `0.9161` |
| **RMSLE** | `0.1493` |
| **Artefak Tersedia** | `models/model.joblib`, `models/model_meta.json`, `models/reference_stats.json` |

### Arsitektur Sistem

```mermaid
flowchart LR
    A[Kaggle / data/train.csv] --> B[src/data/data_loader.py & data_preprocessor.py]
    B --> C[src/models/trainer.py]
    C -->|Track params, metrics, artifacts| D[MLflow UI :5000]
    C -->|Save best model & reference stats| E[models/model.joblib & reference_stats.json]
    E --> F[FastAPI Service :8000]
    G[Client / simulate.py] -->|POST /predict| F
    F -->|Structured JSON logs| H[stdout & logs/app.log]
    F -->|Expose /metrics| I[Prometheus :9090]
    I -->|Datasource| J[Grafana :3000<br/>House Price Prediction API Monitoring]
```

**Komponen Utama:**
1. **Modular Training Pipeline (`src/data/`, `src/models/`, `src/utils/`)**: Semua konfigurasi fitur, hyperparameter, dan path dikelola secara dinamis melalui `config/config.yaml` tanpa hardcoded path lokal.
2. **MLflow Experiment Tracking**: Mencatat hyperparameter, tag, metrik (`rmse`, `mae`, `r2`, `rmsle`, durasi training), model signature, dan artefak model `sklearn`.
3. **FastAPI Inference Layer (`src/api/`)**: Validasi skema ketat (`extra="forbid"`, `StrictInt`, `StrictStr`, range check, finite float check), korelasi `X-Request-ID`, serta structured JSON exception handling (`422`, `500`, `503`).
4. **Structured Logging & Monitoring**: Mencatat 4 kategori event JSON (`preprocessing`, `model_training`, `prediction_request`, `system_performance`), deteksi data drift berbasis z-score (`drift_z_score_threshold: 3.0`) dan kategori unseen, serta metrik Prometheus custom (`house_price_prediction_dollars`, `house_price_prediction_errors_total`, `house_price_prediction_latency_ms`, `house_price_feature_value`, `house_price_feature_drift_total`, `house_price_api_memory_rss_mb`, `house_price_api_cpu_percent`).
5. **Containerized Stack (`Dockerfile` & `docker-compose.yml`)**: Menjalankan 4 service terintegrasi (`fastapi`, `prometheus`, `grafana`, `mlflow`) dengan auto-provisioning datasource & dashboard Grafana.

---

## Struktur Folder Proyek

```text
house_price_prediction/
├── config/
│   └── config.yaml                      # Konfigurasi fitur, model, MLflow, logging, & threshold drift
├── data/
│   └── .gitkeep                         # Lokasi fallback dataset lokal (train.csv di-ignore Git)
├── models/
│   ├── model.joblib                     # Pipeline scikit-learn terlatih siap serving
│   ├── model_meta.json                  # Metadata model terbaik & metrik evaluasi
│   └── reference_stats.json             # Statistik fitur data latih untuk deteksi data drift
├── monitoring/
│   ├── prometheus.yml                   # Konfigurasi target scrape Prometheus (fastapi:8000/metrics)
│   └── grafana/
│       ├── dashboards/
│       │   └── house_price_dashboard.json   # Dashboard Grafana pre-provisioned
│       └── provisioning/
│           ├── dashboards/              # Auto-provisioning dashboard Grafana
│           └── datasources/             # Auto-provisioning datasource Prometheus
├── notebooks/
│   └── eda.ipynb                        # Exploratory Data Analysis (EDA) dataset Ames Housing
├── src/
│   ├── api/
│   │   ├── main.py                      # FastAPI app, /health, /predict, /metrics, drift & error handlers
│   │   └── schemas.py                   # Skema request/response ketat menggunakan Pydantic v2
│   ├── data/
│   │   ├── data_loader.py               # Loader dataset via kagglehub dengan fallback data/train.csv
│   │   └── data_preprocessor.py         # ColumnTransformer & kalkulasi reference stats
│   ├── models/
│   │   ├── model.py                     # Factory model, metrik evaluasi, save/load joblib
│   │   └── trainer.py                   # Orkestrator training & MLflow logging
│   └── utils/
│       ├── config.py                    # Loader YAML dinamis berbasis relative path & env override
│       └── logger.py                    # Structured JSON logger (stdout & logs/app.log)
├── tests/
│   ├── conftest.py                      # Fixture pytest
│   ├── test_api.py                      # Pengujian endpoint /health, /predict, /metrics, 422, 500
│   ├── test_model.py                    # Pengujian pipeline regresi, evaluasi, & serialisasi
│   └── test_preprocessing.py            # Pengujian ColumnTransformer & reference stats
├── Dockerfile                           # Image produksi FastAPI (python:3.11-slim)
├── docker-compose.yml                   # Orkestrasi FastAPI, Prometheus, Grafana, & MLflow
├── requirements.txt                     # Dependensi Python ter-pin
├── simulate.py                          # Generator trafik otomatis (normal, drift, invalid 422)
├── .dockerignore                        # Filter build context Docker
├── .gitignore                           # Filter file lokal/sementara Git
└── README.md                            # Dokumentasi proyek
```

---

## Quick Start (Docker Compose)

Artefak model terlatih di folder `models/` sudah disertakan di dalam repository sehingga seluruh stack dapat langsung dijalankan setelah `git clone`:

```bash
git clone <URL_REPOSITORY_ANDA>
cd house_price_prediction
docker compose up --build -d
```

Verifikasi seluruh container berjalan sehat (`healthy` / `running`):

```bash
docker compose ps
```

### Contoh Pengujian Endpoint

**1. Health Check (`GET /health`)**
```bash
curl http://localhost:8000/health
```

**2. Prediksi Harga Rumah (`POST /predict`)**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "OverallQual": 7,
    "GrLivArea": 1710.0,
    "GarageCars": 2,
    "TotalBsmtSF": 856.0,
    "FullBath": 2,
    "YearBuilt": 2003,
    "LotArea": 8450.0,
    "Neighborhood": "CollgCr",
    "KitchenQual": "Gd",
    "ExterQual": "Gd"
  }'
```

Untuk menghentikan seluruh layanan:

```bash
docker compose down
```

---

## Menjalankan Training Ulang, Unit Test, & Simulator Trafik

### Persiapan Environment Lokal (Opsional)

```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

### 1. Training Ulang Model & MLflow Tracking

Jalankan modul trainer dari root proyek (mengunduh otomatis via `kagglehub` jika kredensial Kaggle tersedia, atau otomatis memakai fallback `data/train.csv`):

```bash
python -m src.models.trainer
```

> **Catatan:** Jika ingin memakai file lokal `data/train.csv` secara langsung tanpa memanggil Kaggle API, atur environment variable `PREFER_LOCAL_DATA=true`. Artefak terbaru akan disimpan ke `models/` dan eksperimen tercatat di `mlruns/` (tampil di MLflow UI `http://localhost:5000`).

### 2. Menjalankan Unit Test (`pytest`)

```bash
pytest -q
```

### 3. Menjalankan Generator Trafik (`simulate.py`)

Script `simulate.py` mengirim 3 pola trafik bergantian ke `http://localhost:8000/predict`:
- **Normal (`60%`)**: Payload valid sesuai distribusi data latih (`HTTP 200`).
- **Data Drift (`20%`)**: Nilai fitur ekstrem dan/atau kategori unseen yang tetap lolos validasi skema (`HTTP 200` + memicu `house_price_feature_drift_total` dan log `drift_detected: true`).
- **Invalid (`20%`)**: Payload melanggar skema Pydantic (`HTTP 422` + memicu `house_price_prediction_errors_total` dan structured error log).

**Mode terbatas (rekomendasi untuk verifikasi cepat):**
```bash
python simulate.py --count 25 --delay 0.2
```

**Mode default (`--count 30 --delay 0.3`):**
```bash
python simulate.py
```

**Mode kontinu (cocok untuk demo video real-time di Grafana, hentikan dengan `Ctrl+C`):**
```bash
python simulate.py --continuous --delay 0.5
```

---

## Daftar URL Service Lokal

| Service | URL | Kredensial / Catatan |
| --- | --- | --- |
| **FastAPI Swagger UI** | [http://localhost:8000/docs](http://localhost:8000/docs) | Dokumentasi interaktif API (`/health`, `/predict`, `/metrics`) |
| **Prometheus** | [http://localhost:9090](http://localhost:9090) | Scrape target `fastapi:8000/metrics` tiap 10 detik |
| **Grafana** | [http://localhost:3000](http://localhost:3000) | Login: `admin` / `admin` · Dashboard: **`House Price Prediction API Monitoring`** |
| **MLflow Tracking UI** | [http://localhost:5000](http://localhost:5000) | Eksperimen **`house-price-prediction`** (model comparison, params, metrics, artifacts) |

### Panel pada Dashboard Grafana (`House Price Prediction API Monitoring`)
Dashboard otomatis termuat sebagai default home dashboard dengan 10 panel:
1. **Total Requests** & **Total Predictions**
2. **Error Rate (5m)** & **Avg Predicted Price (USD)**
3. **Total Requests Rate (by Endpoint & Status)**
4. **Request Latency (p50 / p95 / p99)**
5. **Error Rate & Errors by Type (5m Increase)**
6. **Distribusi Prediksi Harga Rumah (USD Heatmap)**
7. **Distribusi Prediksi Harga Rumah (Quantiles & Mean)**
8. **System Resources & Feature Drift**
