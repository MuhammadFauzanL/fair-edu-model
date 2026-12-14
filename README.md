---
title: FairEdu Auditor
emoji: 🎓
colorFrom: green
colorTo: emerald
sdk: docker
app_port: 7860
pinned: false
---

# FairEdu Auditor — Sistem Deteksi Dini & Audit Bias Layanan Akademik

**FairEdu Auditor** adalah sistem pendukung keputusan berbasis machine learning untuk deteksi dini risiko putus studi (*dropout*) mahasiswa pada akhir Semester 1 sekaligus mengaudit keadilan algoritmik antar subkelompok (*Gender*, *Usia*, dan *Status Perantau*) menggunakan kerangka **Gerbang Etika Berbasis Maqashid Syariah** (*Tugas Besar ICT dan Islam — Topik B*).

> **Catatan Metodologis:** Seluruh ambang batas numerik pada Gerbang Etika (`MAX_EO_TPR_DIFF = 0.08`, `MIN_RECALL = 0.70`, `MIN_PRECISION = 0.50`, `MAX_CASELOAD_PCT = 0.65`, `MAX_TPR_DROP = 0.05`) merupakan **operasionalisasi rekayasa tim** atas prinsip Maqashid Syariah dan etika Islam (*Al-'Adl*, *Al-Musawah*, *Hifz al-Mal*, dan *La Dharar wa la Dhirar*), bukan ketetapan fatwa ataupun nash syar'i.

---

## 1. Ringkasan Arsitektur Pipeline ML & Fairness

1. **Akuisisi Dataset Resmi (UCI ID 697):** Mengunduh dataset *Predict Students' Dropout and Academic Success* (CC BY 4.0) via `ucimlrepo`, memverifikasi pemetaan `Gender` (`0 = Perempuan`, `1 = Laki-laki`) dan `Displaced` (`0 = Tidak Merantau`, `1 = Merantau`) langsung dari metadata UCI, serta membuang `794` baris `Enrolled` (*right-censored*) menjadi `3.630` baris biner (`Dropout = 1`: `1.421`; `Graduate = 0`: `2.209`).
2. **Anti-Leakage & Split Beku 70/15/15:** Membuang fitur makroekonomi (`Unemployment rate`, `Inflation rate`, `GDP`) dan seluruh fitur Semester 2, mengisolasi atribut sensitif `Gender` dari matriks fitur `X`, lalu melakukan *stratified split* berdasarkan `(Target, Gender)` dengan `RANDOM_SEED = 42` (`2.541` Train / `544` Validation / `545` Test).
3. **Pelatihan 28 Kandidat Deterministik & 5-Fold CV (`LGBMClassifier`):**
   - `baseline`: `LGBMClassifier(random_state=42, deterministic=True)` tanpa pembobotan.
   - `reweighing`: Pembobotan Kamiran & Calders mandiri di `ml/reweighing.py` dengan validasi sel kosong `(Gender, Target)` (varian standar dan 6 varian `LGBMClassifier` teregularisasi dengan `alpha` `0.5`–`3.0` + 5-Fold Stratified CV di Train Set).
   - `gridsearch`: `fairlearn.reductions.GridSearch` dengan `TruePositiveRateParity()` (`grid_size=20`, estimator dasar teregularisasi).
4. **Seleksi Anti-Test Leakage & Gerbang Etika:** Seluruh `28` kandidat disaring dan diperingkat murni di Validation Set (dilengkapi cabang penyelamat apabila `0` kandidat lolos), kemudian peringkat #1 diuji **tepat satu kali** di Test Set menggunakan estimasi titik + pelaporan Bootstrap 95% CI (`n_bootstrap=1000`) dan `equalized_odds_difference` (`eo_diff`).
5. **Explainability & Artefak Handoff:** Menghasilkan 5 berkas artefak di `artifacts/` serta data seed di `data/historical_students_seed.csv` yang kompatibel langsung dengan `shap.TreeExplainer`.

---

## 2. Struktur Direktori

```text
IslamicRepo/
├── ml/
│   ├── __init__.py
│   ├── config.py            # Konstanta terkunci, 10 fitur Semester 1, ambang Maqashid, disclaimer
│   ├── explore_uci.py       # Eksplorasi UCI 697 & spike teknis Tahap 1
│   ├── preprocessing.py       # Verifikasi metadata UCI, anti-leakage, stratified split 70/15/15
│   ├── reweighing.py        # Implementasi mandiri Kamiran & Calders (alpha) + validasi sel kosong
│   ├── metrics.py           # Metrik performa, Fairlearn fairness (eo_diff), Bootstrap 95% CI, multi-dimensi
│   ├── ethics_gate.py       # Seleksi Validation (termasuk cabang penyelamat) & 4 Hard Gate
│   ├── inference.py         # Wrapper inferensi tervalidasi (payload JSON, TreeSHAP, error 422)
│   └── train.py             # Orkestrasi pelatihan end-to-end & generator 5 berkas handoff
├── data/
│   └── historical_students_seed.csv
├── artifacts/
│   ├── active_model.joblib
│   ├── baseline_model.joblib
│   ├── audit_metrics.json
│   ├── comparison_samples.json
│   └── feature_schema.json
├── backend/
│   ├── __init__.py
│   ├── database.py          # Koneksi SQLite (FAIREDU_DB_URL / fairedu.db) & sesi SQLModel
│   ├── models.py            # Tabel SQLModel: historical_students, assessments, audit_logs
│   ├── seed_db.py           # Seeding idempoten 3.630 baris historical_students_seed.csv
│   ├── schemas.py           # Skema Pydantic v2 request/response API
│   ├── service.py           # Runtime wrapper thread-safe (FairEduPredictor + TreeSHAP)
│   └── main.py              # Aplikasi FastAPI + 10 endpoint REST & Swagger /docs
├── frontend/
│   ├── __init__.py
│   ├── assets/
│   │   ├── logo.svg         # Logo vektor hijau FairEdu Auditor
│   │   └── logo.png         # Logo 512x512 untuk favicon tab & dokumentasi
│   ├── utils.py             # Klien HTTP API, tema bersih Poppins, konversi waktu WIB, TreeSHAP chart
│   ├── app.py               # Entrypoint Portal 1: Beranda Dosen Wali (port 8501 / rute '/')
│   ├── audit_app.py         # Entrypoint Portal 2: Evaluasi & Audit Model (port 8502 / rute '/evaluasi/')
│   └── pages/
│       ├── 1_Penilaian_Kasus.py        # Form 10 fitur Semester 1 (penomoran otomatis), faktor risiko & keputusan
│       ├── 2_Dasbor_Audit_Etika.py     # Ringkasan model aktif, perbandingan 3 metode, & audit multi-dimensi
│       └── 3_Simulasi_Komparasi.py     # Dampak mitigasi, populasi historis 3.630, & riwayat evaluasi (WIB)
├── deploy/
│   ├── nginx.conf           # Reverse proxy port 7860 (/, /evaluasi/, /api/, /health, /docs)
│   └── entrypoint.sh        # Startup container non-root: seed SQLite -> uvicorn -> 2 Streamlit -> nginx
├── tests/
│   ├── __init__.py
│   ├── test_ml.py           # 10 unit test ML (reweighing, schema, determinisme, TreeSHAP, gate)
│   ├── test_inference.py    # 41 tes QC: payload JSON, concurrency, overflow, SHAP additivity, replay Test Set
│   ├── test_api.py          # 10 tes endpoint FastAPI, SQLModel, seeding, & idempotensi audit
│   └── test_frontend_utils.py # 6 tes utilitas UI, konversi WIB, logo, anti-jargon, & py_compile
├── .streamlit/config.toml   # Tema clean (putih/abu/aksen hijau #15803D) & font Poppins
├── Dockerfile               # Image produksi Hugging Face Spaces (python:3.13.2-slim + Nginx, port 7860)
├── .dockerignore            # Pengecualian cache, .venv, & file lokal dari build container
├── start.bat                # Launcher lokal Windows (seed + FastAPI + Portal 8501 + Portal Evaluasi 8502)
├── .python-version          # Pin Python 3.13.2
├── requirements.txt         # Pin pustaka (produksi FastAPI, opsional audit, training/dev, web UI)
├── AI_AGENT_WEBSITE_GUIDE.md
├── HANDOFF_WEBSITE.md
└── README.md
```

---

## 3. Prasyarat & Instalasi Lingkungan Lokal

- **Versi Python Wajib:** `3.13.x` (terverifikasi pada `3.13.2`, lihat `.python-version`).
- **Penyiapan Virtual Environment (`.venv`) di Windows PowerShell:**

```powershell
python -m uv venv .venv
python -m uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

*(Atau menggunakan `python -m venv .venv` dan `.venv\Scripts\python.exe -m pip install -r requirements.txt`.)*

---

## 4. Cara Menjalankan Pipeline ML & Pengujian

1. **Eksplorasi UCI 697 & Spike Teknis:**
   ```powershell
   .venv\Scripts\python.exe -m ml.explore_uci
   ```
2. **Pelatihan End-to-End & Pembuatan Artefak Handoff:**
   ```powershell
   .venv\Scripts\python.exe -m ml.train
   ```
3. **Pengujian Otomatis (`pytest` — 67 tes):**
   ```powershell
   .venv\Scripts\python.exe -m pytest tests/ -v
   ```

---

## 5. Ringkasan Hasil Audit Model Terbaru (Test Set)

- **Kandidat Peringkat #1 Validation Set (`28` kandidat, ditambah 5-Fold CV):** `reweighing_reg_a2.0` (`LGBMClassifier` teregularisasi + Reweighing `alpha = 2.0`, `val eo_tpr_diff = 0.0677`, `val recall = 0.7371`, `val precision = 0.9075`). Pada evaluasi tunggal Test Set (`n = 545`), kandidat ini memangkas `eo_tpr_diff` menjadi `0.0230` (`acc = 0.8936`, `prec = 0.9016`, `rec = 0.8169`), tetapi memicu Hard Gate 3 (*Anti-Leveling Down*: penurunan TPR Laki-laki `0.0571 > 0.05`).
- **Model Aktif (`active_model.joblib`):** `baseline` *(Mode Fallback aktif: `is_fallback_mode = true`, `gate_status = "TIDAK_LOLOS_GERBANG"` demi disiplin anti-test leakage dan perlindungan anti-leveling down).*
- **Performa Model Aktif (Test Set, `n = 545`):** `Accuracy = 0.8789`, `Precision = 0.8621`, `Recall = 0.8216` (95% CI `[0.7711, 0.8744]`), `F1 = 0.8413`, `ROC-AUC = 0.9283`, `EO TPR Diff = 0.1265` (95% CI `[0.0246, 0.2323]`), `EO Diff = 0.1265`, `DP Diff = 0.2921`.
- **Audit Multi-Dimensi (Test Set, `multi_dimensional_audit`):** `Gender` (`eo_tpr_diff = 0.1265`), `Kelompok Usia <23 vs >=23` (`eo_tpr_diff = 0.1399`), dan `Status Perantau / Displaced` (`eo_tpr_diff = 0.2102`).
- **`artifact_hash` SHA-256:** `d1ffa5599a584c819a773b1ac840d7e648ee356e6910e9f017fc78129dce876e`.

---

## 6. Aplikasi Web Lokal (FastAPI + SQLModel + 2 Portal Streamlit Standalone)

### Backend FastAPI & Swagger `/docs`
- **Lokasi modul:** `backend/` (`database.py`, `models.py`, `seed_db.py`, `schemas.py`, `service.py`, `main.py`).
- **Database & Seeding Historis:** SQLite (`FAIREDU_DB_URL` atau `fairedu.db`) dengan 3 tabel (`historical_students`, `assessments`, `audit_logs`). Saat `uvicorn` dijalankan atau melalui CLI di bawah, `seed_db.py` mengisi tepat `3.630` baris dari `data/historical_students_seed.csv` secara idempoten.
  ```powershell
  .venv\Scripts\python.exe -m backend.seed_db
  ```
- **Kontrak 10 Endpoint REST API:**

| Metode | Endpoint | Fungsi |
|---|---|---|
| `GET` | `/health` | Status layanan, model aktif, validitas `artifact_hash`, & jumlah data seed |
| `GET` | `/api/v1/schema` | Skema dinamis 10 fitur Semester 1 (`feature_schema.json`) & disclaimer |
| `POST` | `/api/v1/assess` | Validasi payload + prediksi risiko + Top-4 TreeSHAP + simpan `assessments` |
| `GET` | `/api/v1/assessments` | Daftar riwayat asesmen anonim (mendukung filter `decision`) |
| `GET` | `/api/v1/assessments/{case_code}` | Detail lengkap 1 asesmen termasuk TreeSHAP & keputusan manusia |
| `PATCH` | `/api/v1/assessments/{case_code}/decision` | Simpan verifikasi manual dosen wali (`HITL`) + catat `audit_logs` |
| `GET` | `/api/v1/audit/summary` | Ringkasan audit Test Set, Bootstrap 95% CI, 4 Hard Gate, & statistik DB |
| `GET` | `/api/v1/audit/compare` | Komparasi 3 model, 28 kandidat Validation, sampel flip (`[]`), & Empty State |
| `POST` | `/api/v1/audit/evaluate` | Mencatat peninjauan evaluasi ke `audit_logs` secara idempoten via `artifact_hash` |
| `GET` | `/api/v1/audit/logs` | Riwayat jejak audit aktivitas sistem dan keputusan manusia |

- **Menjalankan Backend FastAPI:**
  ```powershell
  .venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
  ```
- **Swagger OpenAPI Interaktif:** `http://127.0.0.1:8000/docs`

### Dual Portal Streamlit Standalone
1. **Portal Dosen Wali (Produk Operasional — `http://localhost:8501`):**
   ```powershell
   .venv\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501
   ```
   Berisi **Beranda** dan **Penilaian Mahasiswa** (tanpa metrik audit ML atau input PII/Gender).
2. **Portal Evaluasi & Audit Model (Prodi / Penjaminan Mutu — `http://localhost:8502`):**
   ```powershell
   .venv\Scripts\python.exe -m streamlit run frontend/audit_app.py --server.port 8502
   ```
   Berisi **Evaluasi & Perbandingan Model** (Baseline vs Reweighing vs GridSearch + Equalized Odds & Demographic Parity + Audit Multi-Dimensi) serta **Dampak Mitigasi & Riwayat** (`audit_logs` dalam WIB).
3. **Launcher Satu-Klik Windows:** Jalankan `start.bat` untuk seeding SQLite, menyalakan backend FastAPI, dan membuka kedua portal Streamlit secara bersamaan.

---

## 7. Deployment ke Hugging Face Spaces (Docker)

Repositori ini sudah siap dideploy sebagai **1 container Docker** di Hugging Face Spaces (`sdk: docker`, `app_port: 7860`) dengan Nginx reverse proxy (`deploy/nginx.conf`):

- `/` → **Portal Dosen Wali** (`frontend/app.py`)
- `/evaluasi/` → **Portal Evaluasi & Audit Model** (`frontend/audit_app.py`)
- `/docs` & `/health` → **Swagger OpenAPI & Status Backend FastAPI**

### Opsi B: Deploy Gratis ke Streamlit Community Cloud (Tanpa Kartu Kredit)
- **Main file path:** `frontend/cloud_app.py`
- **Python version (Advanced settings):** wajib pilih **`3.13`**
- **System dependency:** otomatis membaca `packages.txt` (`libgomp1`)
- **Akses Dual Portal Sinkron (1 Embedded FastAPI + SQLite `/tmp/fairedu.db`):**
  - `/` → **Portal Dosen Wali** (Beranda & Penilaian Mahasiswa)
  - `/?portal=evaluasi` → **Portal Evaluasi & Audit Model** (Evaluasi 3 Metode & Riwayat Evaluasi)

### Cara Deploy ke Hugging Face Spaces (Docker)
1. Buka [huggingface.co/new-space](https://huggingface.co/new-space), isi nama Space (mis. `fairedu-auditor`), pilih **Space SDK: Docker**, lalu buat Space.
2. Hubungkan/sinkronkan repositori GitHub `MuhammadFauzanL/IslamicRepo` ke Space tersebut (atau login CLI `hf auth login` lalu push ke remote Hugging Face Space). Container akan otomatis membangun image Python `3.13.2-slim`, melakukan seeding `3.630` data historis ke `/tmp/fairedu.db`, dan mengaktifkan ketiga layanan.

> **Catatan Penyimpanan Cloud:** Pada Hugging Face Spaces tier gratis (tanpa *Persistent Storage*), basis data SQLite disimpan di `/tmp/fairedu.db` dan bersifat sementara (*ephemeral*): data penilaian kasus baru dapat tereset saat container restart, sementara `3.630` data historis akan otomatis di-seed ulang saat startup.

---

## 8. Transparansi Penggunaan AI & Keterbatasan Prototipe

- **Deklarasi Transparansi AI (Pasal 7.2 Panduan Tugas Besar):** Asisten AI generatif dimanfaatkan sebagai alat bantu perancangan arsitektur, penyusunan kode pipeline ML/FastAPI/Streamlit, konfigurasi deploy Docker, dan pembuatan unit test otomatis; seluruh metrik eksperimen, logika gerbang etika, serta verifikasi kode tetap diaudit dan diuji langsung oleh tim pengembang.
- **Keterbatasan Sistem:** Model dilatih pada dataset UCI ID 697 (Portugal, 2008–2019), tidak memiliki autentikasi/RBAC produksi pada API lokal, dan berstatus `TIDAK_LOLOS_GERBANG` (`is_fallback_mode = true`), sehingga sistem hanya berfungsi sebagai pendukung peninjauan manusia (*Human-in-the-Loop*) dan **bukan** penentu keputusan akademik otomatis.
