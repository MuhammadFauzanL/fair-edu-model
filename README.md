# FairEdu Auditor — Backend REST API & Fairness ML Engine (v2.0)

**FairEdu Auditor** adalah sistem pendukung keputusan berbasis *machine learning* untuk deteksi dini risiko akademik mahasiswa Semester 1 sekaligus audit pemerataan layanan antar-subkelompok (*Gender*, *Usia*, dan *Status Perantau*) menggunakan **Gerbang Etika Berbasis Maqashid Syariah** (*Tugas Besar ICT dan Islam — Topik B*).

Repositori ini memuat **mesin ML & fairness (`ml/`, `artifacts/`, `data/`)** serta **Backend REST API FastAPI RBAC 3 tingkat (`backend/`)**, yang terpisah dari repositori Frontend Web SPA React+Vite (`fairedu-web`).

> **Catatan Metodologis:** Seluruh ambang batas numerik pada Gerbang Etika (`MAX_EO_TPR_DIFF = 0.08`, `MIN_RECALL = 0.70`, `MIN_PRECISION = 0.50`, `MAX_CASELOAD_PCT = 0.65`, `MAX_TPR_DROP = 0.05`) merupakan **operasionalisasi rekayasa tim** atas prinsip Maqashid Syariah dan etika Islam (*Al-'Adl*, *Al-Musawah*, *Hifz al-Mal*, dan *La Dharar wa la Dhirar*), bukan ketetapan fatwa ataupun nash syar'i.

---

## Tautan Produksi & Repositori Terkait

- **Aplikasi Web Live (Frontend SPA):** https://fairedu-auditor.vercel.app
- **REST API Live (Vercel Singapore `sin1`):** https://fairedu-auditor-api.vercel.app
- **Swagger / OpenAPI Docs (Developer):** https://fairedu-auditor-api.vercel.app/docs *(sengaja tidak ditautkan di UI pengguna)*
- **Repositori Frontend SPA (`fairedu-web`):** https://github.com/AuraGhifarani15/fairedu-auditor
- **Arsip Streamlit v1.0:** Tetap tersimpan utuh pada branch `streamlit-v1`.

---

## 1. Arsitektur End-to-End

```text
[Browser Pengguna]
        │  HTTPS (SPA)
        ▼
┌──────────────────────────────────────────────────────────┐
│ Frontend — React + Vite + TypeScript (Vercel)            │
│ https://fairedu-auditor.vercel.app                       │
└───────────────────────────┬──────────────────────────────┘
                            │  REST API (JSON + JWT Bearer)
                            ▼
┌──────────────────────────────────────────────────────────┐
│ Backend — FastAPI + SQLModel + Python 3.13 (Vercel sin1) │
│ • Auth JWT HS256 + Argon2id + token_version + rate limit │
│ • RBAC 3 role (staff, manager_admin, system_admin)       │
│ • ML Singleton: LightGBM + TreeSHAP + verify SHA-256     │
└───────────────────────────┬──────────────────────────────┘
                            │  SQL (TLS, ap-southeast-1)
                            ▼
┌──────────────────────────────────────────────────────────┐
│ Database — Neon PostgreSQL 18 (AWS Singapore)            │
│ 12 Tabel Inti + Trigger SQL Append-Only untuk Log        │
└──────────────────────────────────────────────────────────┘
```

### Ringkasan Pipeline ML & Fairness (`ml/`)
1. **Akuisisi Dataset Resmi (UCI ID 697):** Mengunduh dataset *Predict Students' Dropout and Academic Success* (CC BY 4.0) via `ucimlrepo`, memverifikasi pemetaan `Gender` (`0 = Perempuan`, `1 = Laki-laki`) dan `Displaced` (`0 = Tidak Merantau`, `1 = Merantau`), serta membuang `794` baris `Enrolled` (*right-censored*) menjadi `3.630` baris biner (`Dropout = 1`: `1.421`; `Graduate = 0`: `2.209`).
2. **Anti-Leakage & Split Beku 70/15/15:** Membuang fitur makroekonomi (`Unemployment rate`, `Inflation rate`, `GDP`) dan seluruh fitur Semester 2, mengisolasi atribut sensitif `Gender` dari matriks fitur `X`, lalu melakukan *stratified split* berdasarkan `(Target, Gender)` dengan `RANDOM_SEED = 42` (`2.541` Train / `544` Validation / `545` Test).
3. **Pelatihan 28 Kandidat Deterministik & 5-Fold CV (`LGBMClassifier`):**
   - `baseline`: `LGBMClassifier(random_state=42, deterministic=True)` tanpa pembobotan.
   - `reweighing`: Pembobotan Kamiran & Calders mandiri di `ml/reweighing.py` dengan validasi sel kosong `(Gender, Target)` (varian standar dan 6 varian teregularisasi dengan `alpha` `0.5`–`3.0` + 5-Fold Stratified CV di Train Set).
   - `gridsearch`: `fairlearn.reductions.GridSearch` dengan `TruePositiveRateParity()` (`grid_size=20`).
4. **Seleksi Anti-Test Leakage & Gerbang Etika:** Seluruh `28` kandidat disaring dan diperingkat murni di Validation Set, kemudian peringkat #1 diuji **tepat satu kali** di Test Set dengan estimasi titik + Bootstrap 95% CI (`n_bootstrap=1000`) dan `equalized_odds_difference`.
5. **Explainability & Artefak Handoff:** Menghasilkan 5 berkas artefak di `artifacts/` serta data seed di `data/historical_students_seed.csv` yang kompatibel dengan `shap.TreeExplainer` 2D `(N, 10)`.

---

## 2. Struktur Direktori

```text
IslamicRepo/
├── ml/
│   ├── __init__.py
│   ├── config.py                # Konstanta terkunci, 10 fitur Semester 1, ambang etika, disclaimer
│   ├── explore_uci.py           # Eksplorasi UCI 697 & spike teknis
│   ├── preprocessing.py         # Verifikasi metadata UCI, anti-leakage, stratified split 70/15/15
│   ├── reweighing.py            # Implementasi mandiri Kamiran & Calders + validasi sel kosong
│   ├── metrics.py               # Metrik performa, Fairlearn fairness, Bootstrap 95% CI, multi-dimensi
│   ├── ethics_gate.py           # Seleksi Validation & 4 Hard Gate
│   ├── inference.py             # Wrapper inferensi singleton tervalidasi (JSON, TreeSHAP, error 422)
│   └── train.py                 # Orkestrasi pelatihan end-to-end & generator 5 berkas artefak
├── artifacts/
│   ├── active_model.joblib
│   ├── baseline_model.joblib
│   ├── audit_metrics.json
│   ├── comparison_samples.json
│   └── feature_schema.json
├── data/
│   └── historical_students_seed.csv
├── backend/
│   ├── __init__.py
│   ├── assets/
│   │   └── logo.svg             # Logo SVG bawaan untuk initial site_settings
│   ├── config.py                # Konfigurasi env (DATABASE_URL, JWT, CORS, rate limits)
│   ├── database.py              # Engine SQLite/PostgreSQL & trigger SQL append-only
│   ├── models.py                # 12 tabel SQLModel (RBAC, asesmen, revisi, tindak lanjut, branding, logs)
│   ├── security.py              # Argon2id hashing, PyJWT HS256, token_version, sliding-window rate limiter
│   ├── deps.py                  # Dependency auth JWT, RBAC 3 role, & row-level isolation staff
│   ├── schemas.py               # Skema Pydantic v2 ketat (extra="forbid")
│   ├── service.py               # Wrapper ML singleton thread-safe (FairEduPredictor + TreeSHAP)
│   ├── reports.py               # Validasi unggah CSV massal anonim & ekspor laporan CSV/PDF (fpdf2)
│   ├── seed_db.py               # Seeding idempoten 3.630 historis, 12 prodi, periode, 4 akun, 2 kasus
│   ├── routers/                 # Endpoint modular: auth, operational, management, audit, admin
│   ├── main.py                  # Aplikasi FastAPI v2.0 + CORSMiddleware + Swagger /docs
│   └── vercel_entry.py          # Entrypoint ASGI Vercel Serverless Functions
├── tests/
│   ├── __init__.py
│   ├── test_ml.py               # 10 unit test ML (reweighing, schema, determinisme, TreeSHAP, gate)
│   ├── test_inference.py        # 41 tes QC: payload JSON, concurrency, overflow, SHAP additivity, replay
│   └── test_api.py              # 11 tes integrasi API v2.0: auth, RBAC 3 role, append-only, CSV/PDF, branding
├── .env.example                 # Template environment variables lokal & produksi
├── .python-version              # Pin Python 3.13.2
├── pyproject.toml               # Manifest Vercel Python Serverless & dependensi produksi
├── vercel.json                  # Konfigurasi Vercel region sin1 & exclusion bundle
├── requirements-backend.txt     # Dependensi produksi backend (bebas ucimlrepo/pytest)
├── requirements.txt             # Dependensi lengkap pengembangan, ML training & pengujian
├── Dockerfile                   # Image Docker opsional untuk self-hosting (python:3.13.2-slim)
└── README.md
```

---

## 3. Prasyarat & Instalasi Lokal

- **Versi Python Wajib:** `3.13.x` (terverifikasi pada `3.13.2`, lihat `.python-version`) agar deserialisasi `joblib.load()` artefak LightGBM berjalan konsisten.

### Langkah Instalasi

1. **Buat Virtual Environment & Pasang Dependensi:**
   - **Windows PowerShell:**
     ```powershell
     python -m venv .venv
     .venv\Scripts\python.exe -m pip install --upgrade pip
     .venv\Scripts\python.exe -m pip install -r requirements.txt
     ```
   - **macOS / Linux:**
     ```bash
     python3.13 -m venv .venv
     .venv/bin/python -m pip install --upgrade pip
     .venv/bin/python -m pip install -r requirements.txt
     ```

2. **Siapkan Konfigurasi Environment (`.env`):**
   ```powershell
   Copy-Item .env.example .env
   ```
   Untuk pengujian lokal cepat tanpa PostgreSQL, kosongkan/hapus `DATABASE_URL` sehingga backend otomatis memakai SQLite lokal (`fairedu.db`).

3. **Jalankan Seeding Database (Idempoten):**
   Mengisi `3.630` baris `historical_students`, `12` Program Studi (`IF`, `SI`, `TE`, `TS`, `TIN`, `MN`, `AK`, `ES`, `PAI`, `HK`, `PSI`, `KOM`), `1` periode akademik aktif, `site_settings`, `4` akun demo, dan `2` kasus contoh.
   ```powershell
   .venv\Scripts\python.exe -m backend.seed_db
   ```

4. **Jalankan Server Backend FastAPI Lokal:**
   ```powershell
   .venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
   ```
   - Health check: `http://127.0.0.1:8000/health`
   - Dokumentasi Swagger / OpenAPI: `http://127.0.0.1:8000/docs`

---

## 4. Menjalankan Pipeline ML & Pengujian Otomatis

1. **Eksplorasi UCI 697:**
   ```powershell
   .venv\Scripts\python.exe -m ml.explore_uci
   ```
2. **Pelatihan End-to-End & Regenerasi 5 Artefak:**
   ```powershell
   .venv\Scripts\python.exe -m ml.train
   ```
3. **Pengujian Otomatis (`pytest` — 62 tes):**
   ```powershell
   .venv\Scripts\python.exe -m pytest tests/ -v
   ```

---

## 5. Akun Demo Bawaan (3 Role RBAC)

| Role | Username | Password Bawaan | Ruang Lingkup |
| :--- | :--- | :--- | :--- |
| `system_admin` | `sysadmin` | `SysAdmin123!` | Manajemen penuh pengguna semua role, role matrix, branding/logo, log aktivitas sistem, & kesehatan sistem |
| `manager_admin` | `kaprodi_if` | `Kaprodi123!` | Kelola semua kasus lintas prodi, edit input & re-inferensi, batch CSV, data master, akun `staff`, evaluasi model & ekspor |
| `staff` | `dosen_andi` | `Dosen123!` | Dosen wali IF (`DEMO-IF-001`, terisolasi per akun) |
| `staff` | `dosen_budi` | `Dosen123!` | Dosen wali SI (`DEMO-SI-001`, terisolasi per akun) |

---

## 6. Ringkasan Hasil Audit Model (Test Set)

- **Kandidat Peringkat #1 Validation Set (`28` kandidat + 5-Fold CV):** `reweighing_reg_a2.0` (`LGBMClassifier` teregularisasi + Reweighing `alpha = 2.0`, `val eo_tpr_diff = 0.0677`). Pada evaluasi tunggal Test Set (`n = 545`), kandidat ini menurunkan `eo_tpr_diff` menjadi `0.0230` (`acc = 0.8936`, `prec = 0.9016`, `rec = 0.8169`), tetapi memicu Hard Gate 3 (*Anti-Leveling Down*: penurunan TPR Laki-laki `0.0571 > 0.05`).
- **Model Aktif (`active_model.joblib`):** `baseline` *(Mode Fallback aktif: `is_fallback_mode = true`, `gate_status = "TIDAK_LOLOS_GERBANG"` demi disiplin anti-test leakage dan perlindungan anti-leveling down).*
- **Performa Model Aktif (Test Set, `n = 545`):** `Accuracy = 0.8789`, `Precision = 0.8621`, `Recall = 0.8216` (95% CI `[0.7711, 0.8744]`), `F1 = 0.8413`, `ROC-AUC = 0.9283`, `EO TPR Diff = 0.1265` (95% CI `[0.0246, 0.2323]`), `EO Diff = 0.1265`, `DP Diff = 0.2921`.
- **Audit Multi-Dimensi (Test Set):** `Gender` (`eo_tpr_diff = 0.1265`), `Kelompok Usia <23 vs >=23` (`eo_tpr_diff = 0.1399`), dan `Status Perantau / Displaced` (`eo_tpr_diff = 0.2102`).
- **`artifact_hash` SHA-256:** `d1ffa5599a584c819a773b1ac840d7e648ee356e6910e9f017fc78129dce876e`.

---

## 7. Panduan Deployment Produksi

### A. Produksi Aktif: Vercel Serverless Python (`sin1`) + Neon PostgreSQL (`ap-southeast-1`)
1. **Database PostgreSQL (Neon):**
   - Buat proyek PostgreSQL di region **AWS Singapore (`ap-southeast-1`)** agar satu wilayah dengan fungsi API dan latensi rendah.
   - Salin connection string (`postgresql://...?sslmode=require`) dan jalankan seeding sekali dari lokal dengan `DATABASE_URL` mengarah ke Neon (`python -m backend.seed_db`).
2. **Backend API di Vercel:**
   - Import repositori ini di Vercel (menggunakan `pyproject.toml`, `backend/vercel_entry.py`, dan `vercel.json` dengan `"regions": ["sin1"]`).
   - Tambahkan Environment Variables di Vercel Project Settings:
     - `DATABASE_URL`: connection string PostgreSQL Neon
     - `JWT_SECRET_KEY`: string acak minimal 32 karakter
     - `CORS_ORIGINS`: `https://fairedu-auditor.vercel.app`
3. **Frontend Web SPA:**
   - Deploy repositori [`fairedu-web`](https://github.com/AuraGhifarani15/fairedu-auditor) di Vercel dengan `VITE_API_BASE_URL=https://fairedu-auditor-api.vercel.app`.

### B. Opsi Self-Hosting via Docker
```bash
docker build -t fairedu-api .
docker run -p 7860:7860 \
  -e DATABASE_URL="postgresql://..." \
  -e JWT_SECRET_KEY="secret-acak-min-32-karakter" \
  -e CORS_ORIGINS="https://fairedu-auditor.vercel.app" \
  fairedu-api
```

---

## 8. Transparansi Penggunaan AI & Keterbatasan Prototipe

- **Deklarasi Transparansi AI (Pasal 7.2 Panduan Tugas Besar):** Asisten AI generatif dimanfaatkan sebagai alat bantu perancangan arsitektur, penyusunan kode pipeline ML/FastAPI/React, konfigurasi deploy, dan pembuatan pengujian otomatis; seluruh metrik eksperimen, logika gerbang etika, kontrol RBAC, serta verifikasi kode diaudit langsung oleh tim pengembang.
- **Keterbatasan Sistem:** Model dilatih pada dataset UCI ID 697 (Portugal, 2008–2019) dan berstatus fallback (`is_fallback_mode = true`), sehingga berfungsi sebagai sistem pendukung peninjauan manusia (*Human-in-the-Loop*) dan **bukan** penentu keputusan akademik otomatis.
