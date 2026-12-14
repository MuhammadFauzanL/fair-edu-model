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
│   ├── config.py            # Konfigurasi env (DATABASE_URL, JWT, CORS, rate limits)
│   ├── database.py          # Engine SQLite/PostgreSQL & trigger append-only
│   ├── models.py            # 12 tabel SQLModel (RBAC, asesmen, revisi, tindak lanjut, branding, logs)
│   ├── security.py          # Argon2id hashing, PyJWT HS256, token_version, sliding-window rate limiter
│   ├── deps.py              # Dependency auth JWT, RBAC 3 role, & row-level isolation staff
│   ├── schemas.py           # Skema Pydantic v2 ketat (extra="forbid")
│   ├── service.py           # Wrapper ML singleton thread-safe (FairEduPredictor + TreeSHAP) & serializer
│   ├── reports.py           # Validasi unggah CSV massal anonim & ekspor laporan CSV/PDF (fpdf2)
│   ├── seed_db.py           # Seeding idempoten 3.630 historis + unit, periode, site_settings, 4 akun, 2 kasus
│   ├── routers/             # Endpoint modular: auth, operational, management, audit, admin
│   └── main.py              # Aplikasi FastAPI v2.0 + CORSMiddleware + Swagger /docs
├── tests/
│   ├── __init__.py
│   ├── test_ml.py           # 10 unit test ML (reweighing, schema, determinisme, TreeSHAP, gate)
│   ├── test_inference.py    # 41 tes QC: payload JSON, concurrency, overflow, SHAP additivity, replay Test Set
│   ├── test_api.py          # 11 tes integrasi API v2.0: auth, RBAC 3 role, trigger append-only, CSV/PDF, branding
│   └── test_frontend_utils.py # 6 tes utilitas UI & kompilasi portal Streamlit warisan
├── Dockerfile               # Image produksi Hugging Face Spaces (python:3.13.2-slim, port 7860)
├── requirements-backend.txt # Dependensi produksi backend (bebas ucimlrepo/pytest/streamlit)
├── requirements.txt         # Dependensi lengkap pengembangan & pengujian lokal
├── .python-version          # Pin Python 3.13.2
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

## 6. Arsitektur Aplikasi Web v2.0 (Backend RBAC Terpisah + Frontend SPA)

Arsitektur produksi memisahkan **Backend REST API** (`IslamicRepo`) dan **Frontend Web SPA React+Vite** (`fairedu-web`).

### Backend FastAPI v2.0, Database 12 Tabel, & Swagger `/docs`
- **Database Dual-Dialect:** Menggunakan PostgreSQL (`DATABASE_URL` via `psycopg`) di produksi dan SQLite (`FAIREDU_DB_URL` atau `fairedu.db`) untuk pengembangan lokal & `pytest`, dilengkapi **trigger SQL *append-only*** pada `audit_logs` dan `activity_logs`.
- **Seeding Otomatis & Akun Demo 3 Role:**
  ```powershell
  .venv\Scripts\python.exe -m backend.seed_db
  ```
  | Role | Username | Password Bawaan | Ruang Lingkup |
  |---|---|---|---|
  | `system_admin` | `sysadmin` | `SysAdmin123!` | Manajemen penuh pengguna, role, branding/logo, log sistem, & health check |
  | `manager_admin` | `kaprodi_if` | `Kaprodi123!` | Kelola semua kasus, edit/re-inferensi, batch CSV, data master, staf, audit & ekspor |
  | `staff` | `dosen_andi` | `Dosen123!` | Dosen wali IF (`DEMO-IF-001`, terisolasi per akun) |
  | `staff` | `dosen_budi` | `Dosen123!` | Dosen wali SI (`DEMO-SI-001`, terisolasi per akun) |

- **Menjalankan Backend Secara Lokal:**
  ```powershell
  .venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
  ```
- **Dokumentasi Swagger / OpenAPI (Khusus Developer):** `http://127.0.0.1:8000/docs` *(sengaja tidak ditautkan di antarmuka pengguna web).*

---

## 7. Panduan Deployment Gratis & Persisten

1. **Database PostgreSQL (Neon / Supabase):**
   - Buat proyek PostgreSQL gratis lalu salin connection string (`postgresql://...`) sebagai secret `DATABASE_URL` pada Backend.
2. **Backend REST API di Hugging Face Spaces (Docker SDK):**
   - Gunakan `Dockerfile` (`python:3.13.2-slim`, port `7860`, memakai `requirements-backend.txt` tanpa `ucimlrepo`/`pytest`/`streamlit`).
   - Setel **Secrets/Variables** di Space Settings:
     - `DATABASE_URL`: connection string PostgreSQL Neon/Supabase
     - `JWT_SECRET_KEY`: string acak minimal 32 karakter
     - `CORS_ORIGINS`: URL frontend produksi (mis. `https://fairedu-web.vercel.app`)
3. **Frontend Web SPA (`fairedu-web`) di Vercel / Cloudflare Pages:**
   - Deploy repositori terpisah `fairedu-web` (`npm run build` -> `dist`) dengan `VITE_API_BASE_URL` mengarah ke URL backend Hugging Face Spaces.

---

## 8. Transparansi Penggunaan AI & Keterbatasan Prototipe

- **Deklarasi Transparansi AI (Pasal 7.2 Panduan Tugas Besar):** Asisten AI generatif dimanfaatkan sebagai alat bantu perancangan arsitektur, penyusunan kode pipeline ML/FastAPI/React, konfigurasi deploy, dan pembuatan pengujian otomatis; seluruh metrik eksperimen, logika gerbang etika, kontrol RBAC, serta verifikasi kode diaudit langsung oleh tim pengembang.
- **Keterbatasan Sistem:** Model dilatih pada dataset UCI ID 697 (Portugal, 2008–2019) dan berstatus fallback (`is_fallback_mode = true`), sehingga berfungsi sebagai sistem pendukung peninjauan manusia (*Human-in-the-Loop*) dan **bukan** penentu keputusan akademik otomatis.
