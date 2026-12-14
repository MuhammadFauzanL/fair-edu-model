# FairEdu Auditor — Pipeline Model AI & Fairness Engine

**FairEdu Auditor** adalah sistem pendukung keputusan berbasis machine learning untuk deteksi dini risiko putus studi (*dropout*) mahasiswa pada akhir Semester 1 sekaligus mengaudit keadilan algoritmik antar subkelompok gender menggunakan kerangka **Gerbang Etika Berbasis Maqashid Syariah** (*Tugas Besar ICT dan Islam — Topik B*).

> **Catatan Metodologis:** Seluruh ambang batas numerik pada Gerbang Etika (`MAX_EO_TPR_DIFF = 0.08`, `MIN_RECALL = 0.70`, `MIN_PRECISION = 0.50`, `MAX_CASELOAD_PCT = 0.65`, `MAX_TPR_DROP = 0.05`) merupakan **operasionalisasi rekayasa tim** atas prinsip Maqashid Syariah dan etika Islam (*Al-'Adl*, *Al-Musawah*, *Hifz al-Mal*, dan *La Dharar wa la Dhirar*), bukan ketetapan fatwa ataupun nash syar'i.

---

## 1. Ringkasan Arsitektur Pipeline ML & Fairness

1. **Akuisisi Dataset Resmi (UCI ID 697):** Mengunduh dataset *Predict Students' Dropout and Academic Success* (CC BY 4.0) via `ucimlrepo`, memverifikasi pemetaan `Gender` langsung dari metadata (`0 = Perempuan`, `1 = Laki-laki`), serta membuang `794` baris `Enrolled` (*right-censored*) menjadi `3.630` baris biner (`Dropout = 1`: `1.421`; `Graduate = 0`: `2.209`).
2. **Anti-Leakage & Split Beku 70/15/15:** Membuang fitur makroekonomi (`Unemployment rate`, `Inflation rate`, `GDP`) dan seluruh fitur Semester 2, mengisolasi atribut sensitif `Gender` dari matriks fitur `X`, lalu melakukan *stratified split* berdasarkan `(Target, Gender)` dengan `RANDOM_SEED = 42` (`2.541` Train / `544` Validation / `545` Test).
3. **Pelatihan 3 Skenario Deterministik (`LGBMClassifier`):**
   - `baseline`: `LGBMClassifier(random_state=42, deterministic=True)` tanpa pembobotan.
   - `reweighing`: Pembobotan Kamiran & Calders mandiri di `ml/reweighing.py` dengan validasi sel kosong `(Gender, Target)`.
   - `gridsearch`: `fairlearn.reductions.GridSearch` dengan `TruePositiveRateParity()` (`grid_size=20`).
4. **Seleksi Anti-Test Leakage & Gerbang Etika:** Seluruh `22` kandidat disaring dan diperingkat murni di Validation Set (dilengkapi cabang penyelamat apabila `0` kandidat lolos), kemudian peringkat #1 diuji **tepat satu kali** di Test Set menggunakan estimasi titik + pelaporan Bootstrap 95% CI (`n_bootstrap=1000`) dan `equalized_odds_difference` (`eo_diff`).
5. **Explainability & Artefak Handoff:** Menghasilkan 5 berkas artefak di `artifacts/` serta data seed di `data/historical_students_seed.csv` yang kompatibel langsung dengan `shap.TreeExplainer`.

---

## 2. Struktur Direktori

```text
IslamicRepo/
├── ml/
│   ├── __init__.py
│   ├── config.py            # Konstanta terkunci, 10 fitur Semester 1, ambang Maqashid, disclaimer
│   ├── explore_uci.py       # Eksplorasi UCI 697 & spike teknis Tahap 1
│   ├── preprocessing.py     # Verifikasi metadata UCI, anti-leakage, stratified split 70/15/15
│   ├── reweighing.py        # Implementasi mandiri Kamiran & Calders + validasi sel kosong
│   ├── metrics.py           # Metrik performa, Fairlearn fairness (eo_diff), Bootstrap 95% CI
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
├── tests/
│   ├── __init__.py
│   ├── test_ml.py           # 9 unit test otomatis (kontrak schema, determinisme, TreeSHAP, gate)
│   └── test_inference.py    # 41 tes QC: payload JSON, concurrency, overflow, SHAP additivity, replay Test Set
├── .python-version          # Pin Python 3.13.2
├── requirements.txt         # Pin pustaka (produksi FastAPI, opsional audit, training/dev)
├── AI_AGENT_WEBSITE_GUIDE.md # Panduan utama siap-eksekusi untuk AI Agent pengembang website
├── HANDOFF_WEBSITE.md       # Kontrak integrasi lengkap untuk tim website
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
3. **Pengujian Otomatis (`pytest`):**
   ```powershell
   .venv\Scripts\python.exe -m pytest tests/ -v
   ```

---

## 5. Ringkasan Hasil Audit Model Terbaru (Test Set)

- **Model Aktif (`active_model.joblib`):** `baseline` *(Mode Fallback aktif: `is_fallback_mode = true`, `gate_status = "TIDAK_LOLOS_GERBANG"` karena kandidat peringkat #1 di Validation Set gagal memenuhi Hard Gate 1 `eo_tpr_diff <= 0.08` pada evaluasi tunggal Test Set dengan `eo_tpr_diff = 0.1265`)*.
- **Performa Model Aktif (Test Set, `n = 545`):** `Accuracy = 0.8789`, `Precision = 0.8621`, `Recall = 0.8216` (95% CI `[0.7711, 0.8744]`), `F1 = 0.8413`, `ROC-AUC = 0.9283`, `EO TPR Diff = 0.1265` (95% CI `[0.0246, 0.2323]`), `EO Diff = 0.1265`.
- **`artifact_hash` SHA-256:** `f86f4c3669d890850e57228c901b82d0045a19b2732124e5066504d9ff95ec6d`.
- **Untuk AI Agent / Tim Pengembang Website:** Baca terlebih dahulu [AI_AGENT_WEBSITE_GUIDE.md](AI_AGENT_WEBSITE_GUIDE.md) sebagai panduan eksekusi utama (beserta detail kontrak di [HANDOFF_WEBSITE.md](HANDOFF_WEBSITE.md)).

---

## 6. Integrasi Website (Akan Dilengkapi Tim Website)

### Backend FastAPI & Swagger `/docs`
> *Placeholder untuk rekan tim website (mengacu pada PRD Website v1.1):*
> - Lokasi modul backend: `backend/` *(belum dibuat di repositori ML ini)*.
> - Skrip *seeding* database dari `data/historical_students_seed.csv`: `...`
> - Kontrak 8 endpoint REST API: `GET /health`, `POST /api/v1/assess`, `PATCH /api/v1/assessments/{case_code}/decision`, `GET /api/v1/assessments`, `GET /api/v1/audit/summary`, `GET /api/v1/audit/compare`, `POST /api/v1/audit/evaluate` (idempoten via `artifact_hash`), `GET /api/v1/audit/logs`.
> - Perintah menjalankan server API:
>   ```powershell
>   uvicorn backend.main:app --reload --port 8000
>   ```
> - Dokumentasi interaktif Swagger UI: `http://127.0.0.1:8000/docs`

### Frontend Streamlit
> *Placeholder untuk rekan tim website (mengacu pada PRD Website v1.1):*
> - Lokasi modul frontend: `frontend/` *(belum dibuat di repositori ML ini)*.
> - 3 halaman utama: `1_Penilaian_Kasus.py` (form anonim, prediksi & SHAP lokal, banner fallback), `2_Dasbor_Audit_Etika.py` (status Gerbang Etika, 4 KPI, Bootstrap CI, komparasi 3 model & subkelompok Gender), dan `3_Simulasi_Komparasi.py` (perbandingan metrik grup, *empty state* `comparison_samples.json == []`, riwayat `audit_logs`).
> - Perintah menjalankan antarmuka Streamlit:
>   ```powershell
>   streamlit run frontend/app.py
>   ```
