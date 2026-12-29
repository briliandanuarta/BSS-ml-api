# Hierarchical ML Forecasting & Inventory Optimization API (RS Siloam)

Modul **Backend AI / Machine Learning & Inventory Engine** untuk Sistem Manajemen Persediaan Toner Multi-Platform (Studi Kasus: PT Deparo Bagas Tripta – RS Siloam).

Folder `algoritma baru/` ini sudah **mandiri (*self-contained*)** dan siap di-deploy ke **Hugging Face Spaces (Docker), Render, Railway, atau VPS**, serta terintegrasi langsung dengan website Next.js + Supabase teman Anda melalui endpoint `POST /api/v1/sync-predict`.

---

## 1. Struktur Folder (`algoritma baru/`)
```text
algoritma baru/
├── app/
│   ├── __init__.py
│   ├── schemas.py           # Kontrak validasi data input/output JSON (Pydantic + Supabase Bridge)
│   ├── data_processor.py    # Pembacaan Excel/JSON, pembersihan data, filter SKU, & ekstraksi Lead Time
│   ├── model.py             # Top-Down Hybrid ML (Ridge + XGBoost), Audit Overfitting, & Disagregasi Cabang
│   ├── inventory.py         # Klasifikasi Pareto (ABC 80/15/5), Safety Stock (SS), & Reorder Point (ROP)
│   └── main.py              # REST API Endpoints (FastAPI), CORS Middleware, & X-API-Key Auth
├── dataset/
│   └── DEPARO_MASTER_DATA.xlsx  # Dataset mandiri (4.327 PO, Feb 2024 - Agu 2026)
├── Dockerfile               # Siap deploy ke Hugging Face Spaces / Render / Railway / VPS
├── .dockerignore
├── .env.example             # Template konfigurasi ML_API_KEY & PORT
├── run_evaluation.py        # Script pengujian langsung di terminal
├── visualize_model.py       # Script evaluasi diagnostik + 6-panel Matplotlib (Colab-style)
└── requirements.txt         # Daftar pustaka Python
```

---

## 2. Menjalankan Secara Lokal

1. **Instalasi Library Python:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Menjalankan Server FastAPI (Uvicorn):**
   ```bash
   python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```
   * **Swagger UI (Dokumentasi Interaktif API):** Buka `http://localhost:8000/docs`
3. **Menjalankan Visualisasi & Audit Overfitting (Colab-style):**
   ```bash
   python visualize_model.py
   ```

---

## 3. Keamanan API (`X-API-Key`) Saat Hosting
* Saat dijalankan di komputer lokal (`.env` tanpa `ML_API_KEY`), semua endpoint dapat diuji bebas.
* Saat sudah **online / hosting**, set environment variable:
  ```env
  ML_API_KEY=ganti-dengan-token-rahasia-panjang
  ```
* Setiap request ke endpoint selain `/api/v1/health` wajib menyertakan header:
  ```http
  X-API-Key: ganti-dengan-token-rahasia-panjang
  ```

---

## 4. Daftar Endpoint REST API

### A. `POST /api/v1/sync-predict` *(Bridge Utama untuk Next.js + Supabase)*
Endpoint satu pintu untuk aplikasi Next.js. Body hanya memuat opsi model; Railway membaca data langsung dari Supabase. Sumber demand adalah `USAGE` bila riwayatnya sudah minimal 18 bulan; bila belum, riwayat PO dari dataset master yang terakhir diimpor. Railway menghitung semua produk secara global sebelum hasil dibatasi per pengguna saat ditampilkan.
* `supabase_forecasts`: Prediksi mingguan reconciled (`PRODUCT` & `PRODUCT_BRANCH`) siap upsert ke tabel `forecasts`.
* `supabase_forecast_accuracy`: Skor evaluasi 4 model ML (`WAPE`, `RMSE`, `MAE`, `R²`, `MASE`, `Overfit Ratio`) siap simpan ke `forecast_accuracy`.
* `supabase_reorder_points`: Hasil `safety_stock`, `reorder_point`, `recommended_order_quantity`, dan `status` (`STOCKOUT RISK`, `SEGERA ORDER`, `PERLU DIPANTAU`, `AMAN`, `OVERSTOCK`) siap simpan ke `reorder_points`.
* `pareto_abc`: Kelas nasional cabang berdasarkan volume demand kumulatif 80/15/5 (`A`, `B`, `C`), yang menentukan service level 95/90/85%. Wilayah hanya untuk pengelompokan.

Hasil disimpan atomik melalui RPC `persist_ml_sync_run`; endpoint hanya mengembalikan sukses setelah transaksi penyimpanan selesai. Jika perhitungan atau penyimpanan gagal, snapshot sukses terakhir tidak berubah. Bulan yang sedang berjalan tidak masuk training secara default.

Railway harus memiliki variabel `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, dan `ML_API_KEY`. `GET /api/v1/results` hanya mengembalikan snapshot sukses terakhir dan tidak menghitung ulang. Endpoint sinkronisasi tidak menggunakan dataset Excel lokal sebagai fallback produksi. Lead time dihitung dari rata-rata selisih tanggal PO dan tanggal kirim/terima setiap cabang; bila belum ada riwayat, dari produk, lalu nilai bawaan cabang. SS dan ROP dihitung oleh `inventory.py`, sama dengan `/api/v1/predict`.

Terapkan `supabase/migrations/020_ml_sync_runs.sql` dan `021_operational_receipt_timestamps.sql` dari proyek web sebelum menjalankan sinkronisasi.

### B2. `GET /api/v1/results`
Mengembalikan snapshot hitung terakhir yang sudah tersimpan, termasuk `run_id`, status, model, sumber demand, waktu selesai, jumlah hasil, forecast, accuracy, ROP, dan Pareto.

### B. `GET /api/v1/dashboard`
Mengembalikan ringkasan KPI, histori nasional, komparasi 4 model ML, dan tabel 22 cabang Pareto ABC + SS + ROP.

### C. `POST /api/v1/train` & `POST /api/v1/predict`
Endpoint modular untuk melatih ulang model (`POST /api/v1/train`) atau memprediksi *N* bulan ke depan dengan kustomisasi batas Pareto (`POST /api/v1/predict`).

### D. `POST /api/v1/po` & `POST /api/v1/upload`
Menambah 1 transaksi PO baru atau mengunggah file Excel `.xlsx` baru ke dataset lokal.

---

## 5. Cara Deploy ke Railway (Direkomendasikan)

Folder `algoritma baru/` sudah dilengkapi [Dockerfile](./Dockerfile), [railway.toml](./railway.toml), dan [.gitignore](./.gitignore) sehingga siap di-deploy ke Railway:

### Langkah 1: Push Folder `algoritma baru/` ke GitHub
1. Buat repository baru di GitHub (misalnya `deparo-ml-api`).
2. Buka PowerShell di dalam folder `algoritma baru/` lalu jalankan:
   ```powershell
   git init
   git add .
   git commit -m "Initial ML API for Railway"
   git branch -M main
   git remote add origin https://github.com/USERNAME_ANDA/deparo-ml-api.git
   git push -u origin main
   ```

### Langkah 2: Deploy di Railway
1. Login ke [railway.app](https://railway.app) $\rightarrow$ klik **New Project** $\rightarrow$ **Deploy from GitHub repo** $\rightarrow$ pilih repository `deparo-ml-api`.
2. Railway akan otomatis mendeteksi `railway.toml` dan `Dockerfile`, lalu melakukan build serta healthcheck ke `/api/v1/health`.
3. Masuk ke tab **Variables** di service Railway Anda, lalu tambahkan:
   * `ML_API_KEY` = `buat-token-rahasia-panjang-anda` *(contoh: `deparo-siloam-ml-2026-secret`)*
   *(Catatan: `PORT` tidak perlu diisi manual karena Railway mengaturnya otomatis).*
4. Masuk ke tab **Settings** $\rightarrow$ bagian **Networking / Public Networking** $\rightarrow$ klik **Generate Domain**.
5. Anda akan mendapatkan URL publik `https://xxxx.up.railway.app`.

### Langkah 3: Verifikasi Online
* Cek kesehatan server di browser: `https://xxxx.up.railway.app/api/v1/health` (harus muncul `"status": "ok"` dan `"auth_required": true`).
* Cek dokumentasi Swagger UI: `https://xxxx.up.railway.app/docs`.
* Berikan URL `https://xxxx.up.railway.app` dan `ML_API_KEY` tersebut kepada teman Anda untuk dipasang di `.env` Next.js (`ML_API_BASE_URL` dan `ML_API_KEY`).
