# AI_AGENT_WEBSITE_GUIDE.md — Panduan Handoff untuk AI Agent Website (FairEdu Auditor)

> **UNTUK AI AGENT PENGEMBANG WEBSITE (FastAPI + SQLModel + Streamlit):**
> Bacalah dokumen ini secara menyeluruh sebelum menulis satu baris pun kode di `backend/` atau `frontend/`. Seluruh pipeline **ML & Fairness Engine**, artefak model, skema fitur, dan *wrapper* inferensi **SUDAH SELESAI, TERVERIFIKASI, DAN TERKUNCI**. Tugas Anda hanya membangun lapisan **website** (`backend/` dan `frontend/`) di atas kontrak yang tercantum di bawah ini—**tanpa melatih ulang atau memodifikasi model ML**.

---

## 1. TL;DR, Status Terkini, & Batas Kepemilikan

- **Status Sistem ML Saat Ini:**
  - `active_model_name`: `"baseline"` *(Mode Fallback aktif)*
  - `gate_status`: `"TIDAK_LOLOS_GERBANG"`
  - `is_fallback_mode`: `true`
  - `requires_manual_verification`: `true`
  - `comparison_samples.json`: `[]` *(array kosong — kondisi normal karena `active_model.joblib` identik bit-per-bit dengan `baseline_model.joblib`)*
  - `artifact_hash` (SHA-256 `active_model.joblib` + `historical_students_seed.csv` + `ml/config.py`):
    `f86f4c3669d890850e57228c901b82d0045a19b2732124e5066504d9ff95ec6d`
- **Versi Runtime Wajib:** Python **`3.13.x`** (terverifikasi pada `3.13.2`, lihat `.python-version`). Backend FastAPI wajib menggunakan Python `3.13.x` dan versi paket di `requirements.txt` agar `joblib.load()` pada model LightGBM tidak gagal deserialisasi.
- **Pemisahan Dependensi (`requirements.txt`):**
  - *Produksi FastAPI Minimal:* `lightgbm==4.7.0`, `scikit-learn==1.10.0`, `shap==0.54.1`, `numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1`, `joblib==1.6.0` (tambahkan `fastapi`, `uvicorn`, `sqlmodel`, `pydantic`, `streamlit`, `requests`/`httpx`, dll. sesuai kebutuhan website).
  - *Opsional Backend Audit:* `fairlearn==0.15.0` (hanya jika `POST /api/v1/audit/evaluate` menghitung ulang metrik keadilan saat runtime; tidak wajib jika membaca `artifacts/audit_metrics.json`).
  - *Dev / Training Saja (JANGAN pasang di container produksi FastAPI):* `ucimlrepo==0.0.7`, `pytest==9.2.0`.

### Aturan Kepemilikan Berkas (`DO` vs `DO NOT`)
- **DILARANG MENGUBAH / MELATIH ULANG (`READ-ONLY`):**
  - `ml/` (`config.py`, `preprocessing.py`, `reweighing.py`, `metrics.py`, `ethics_gate.py`, `train.py`, `explore_uci.py`, **`inference.py`**)
  - `artifacts/` (`active_model.joblib`, `baseline_model.joblib`, `audit_metrics.json`, `comparison_samples.json`, `feature_schema.json`)
  - `data/historical_students_seed.csv`
  - `tests/test_ml.py`, `tests/test_inference.py`, `.python-version`
  *(Perubahan pada `ml/config.py`, `data/historical_students_seed.csv`, atau `artifacts/active_model.joblib` akan membatalkan `artifact_hash`!)*
- **WILAYAH KERJA WEBSITE AGENT (`CREATE / OWN`):**
  - `backend/` (FastAPI, SQLModel, `seed_db.py`, router REST API)
  - `frontend/` (Streamlit multipage app: Halaman 1, 2, 3)
  - Tes unit/integrasi website (mis. `tests/test_api.py` / `tests/test_frontend.py`)
  - Melengkapi Bagian 6 pada `README.md` (cara menjalankan `uvicorn` & `streamlit`)

---

## 2. Peta Repositori & Inventaris Artefak

| Berkas | Fungsi untuk AI Agent Website |
| :--- | :--- |
| `ml/inference.py` | **Pintu masuk tunggal inferensi** (`FairEduPredictor`, `PayloadValidationError`, `validate_and_normalize_payload`). Gunakan kelas ini di FastAPI—jangan memanggil `joblib.load()` / `shap.TreeExplainer()` manual! |
| `artifacts/feature_schema.json` | Sumber tunggal skema 10 fitur input Semester 1 (label Bahasa Indonesia, `dtype`, `min`, `max`, `default_value`, `options`, `constraint_note`). |
| `artifacts/audit_metrics.json` | Sumber tunggal metrik Test Set model aktif, Bootstrap 95% CI, `eo_diff`, status 4 Hard Gate, 22 kandidat Validation, perbandingan 3 model, subkelompok Gender, dan teks disclaimer. |
| `artifacts/comparison_samples.json` | Sampel profil Test Set yang mengalami perubahan prediksi (`0–5` objek; saat ini `[]`). |
| `artifacts/active_model.joblib` | Objek `LGBMClassifier` aktif (dimuat otomatis oleh `FairEduPredictor`). |
| `artifacts/baseline_model.joblib` | Objek `LGBMClassifier` baseline untuk pembanding Halaman 3. |
| `data/historical_students_seed.csv` | `3.630` baris split beku (`train=2541`, `val=544`, `test=545`) untuk *seeding* tabel historis SQLModel (`seed_db.py`). |
| `tests/test_ml.py` & `tests/test_inference.py` | 50 tes otomatis ML & QC inferensi yang wajib tetap lulus (`pytest tests/ -v`). |

---

## 3. Cara Memakai `ml/inference.py` di FastAPI (`FairEduPredictor`)

`ml/inference.py` sudah menangani:
- Pengurutan tepat 10 kolom fitur dan konversi 3 kolom biner (`Tuition fees up to date`, `Scholarship holder`, `Debtor`) menjadi **`int64` (`0`/`1`)**—bukan `pandas.Categorical` (yang memicu `ValueError` pada LightGBM).
- Penolakan eksplisit atribut sensitif & PII (`Gender`, `gender_group`, `jenis_kelamin`, `sex`, `nim`, `nik`, `nama`, `name`, `email`, `phone`, dll.) dengan kode `FORBIDDEN_SENSITIVE_FIELD`.
- Validasi tipe ketat (menolak `bool`, string angka `"20"`, `Decimal`, `NaN`/`Inf`, dan integer/float overflow).
- Validasi batas rentang (`min`..`max`), opsi valid (`0`/`1`), serta aturan lintas-kolom `Curricular units 1st sem (approved) <= Curricular units 1st sem (enrolled)`.
- Komputasi `shap.TreeExplainer` kelas positif `Dropout = 1` secara **thread-safe** (teruji 24 thread × 360 request paralel dengan **0 warning**) serta pengecekan aditivitas & determinisme.
- Kemandirian *working directory* (`CWD`-independent saat FastAPI dijalankan dari subdirektori mana pun).

### Pola Penggunaan yang Wajib Diikuti di FastAPI

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from ml.inference import FairEduPredictor, PayloadValidationError

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Muat sekali saat startup, BUKAN per request
    predictor = FairEduPredictor()
    if not predictor.verify_artifact_hash():
        raise RuntimeError("artifact_hash mismatch: artefak ML tidak sinkron!")
    app.state.predictor = predictor
    yield

app = FastAPI(lifespan=lifespan)

# Di handler POST /api/v1/assess:
def run_assess(payload: dict) -> dict:
    try:
        return app.state.predictor.predict_one(payload)
    except PayloadValidationError as exc:
        # Petakan error validasi terstruktur langsung ke HTTP 422
        raise HTTPException(status_code=422, detail=exc.errors) from exc
```

### Tanda Tangan & Return Schema `FairEduPredictor.predict_one(...)`
```python
predict_one(
    payload: dict[str, Any],
    *,
    top_k_shap: int = 4,              # rentang valid int 1..10
    enforce_schema_bounds: bool = True # False HANYA saat replay baris historis seed CSV
) -> dict[str, Any]
```
> **Catatan penting `enforce_schema_bounds`:** `feature_schema.json` memakai `min`/`max` murni dari **Train Set** (`Previous qualification (grade)` `min = 97.0`), sedangkan di `historical_students_seed.csv` terdapat 2 baris split non-train bernilai `95.0`. Biarkan `enforce_schema_bounds=True` untuk input form user baru; kirim `enforce_schema_bounds=False` hanya jika backend me-replay baris historis CSV.

**Struktur JSON Return `predict_one()` (100% JSON-serializable, bebas NaN):**
```json
{
  "prediction": 1,
  "risk_label": "Berisiko Putus Studi",
  "risk_probability": 0.941205,
  "decision_threshold": 0.5,
  "active_model_name": "baseline",
  "gate_status": "TIDAK_LOLOS_GERBANG",
  "is_fallback_mode": true,
  "requires_manual_verification": true,
  "artifact_hash": "f86f4c3669d890850e57228c901b82d0045a19b2732124e5066504d9ff95ec6d",
  "base_value": -0.286585,
  "shap_values": {
    "Curricular units 1st sem (approved)": 2.410512,
    "...": "..."
  },
  "top_factors": [
    {
      "feature": "Curricular units 1st sem (approved)",
      "label_id": "Jumlah Mata Kuliah (Unit Kurikulum) Lulus Semester 1",
      "feature_value": 0,
      "shap_value": 2.410512,
      "direction": "meningkatkan_risiko"
    }
  ]
}
```
- Nilai `risk_label`: `"Berisiko Putus Studi"` (`prediction == 1`) atau `"Risiko Rendah (Cenderung Lulus)"` (`prediction == 0`).
- Nilai `direction` pada `top_factors`: `"meningkatkan_risiko"` (`shap_value > 0`), `"menurunkan_risiko"` (`shap_value < 0`), atau `"netral"` (`0.0`).
- Nilai `exc.errors` pada `PayloadValidationError`: list objek `{"field": str, "code": str, "message": str}` dengan kode error: `PAYLOAD_NOT_OBJECT`, `FORBIDDEN_SENSITIVE_FIELD`, `UNKNOWN_FIELD`, `MISSING_FIELD`, `NULL_VALUE`, `INVALID_TYPE_BOOL`, `INVALID_TYPE_INT`, `INVALID_TYPE_FLOAT`, `INTEGER_OVERFLOW`, `FLOAT_OVERFLOW`, `NON_FINITE_VALUE`, `INVALID_OPTION`, `OUT_OF_RANGE`, `CROSS_COLUMN_VIOLATION`.

---

## 4. Kontrak Artefak Data & JSON

### A. `artifacts/feature_schema.json` (10 Fitur Terkunci)
Gunakan langsung untuk membangun widget Streamlit Halaman 1 dan skema dokumentasi OpenAPI:

| # | `column_name` (Kunci JSON Request) | `label_id` (Label UI) | `dtype` (UI) | Dtype di Model | `min`..`max` | `default_value` | `options` / `constraint_note` |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | `Curricular units 1st sem (approved)` | Jumlah Mata Kuliah (Unit Kurikulum) Lulus Semester 1 | `int` | `int64` | `0`..`26` | `5` | `approved <= enrolled` |
| 2 | `Curricular units 1st sem (grade)` | Rata-rata Nilai Semester 1 (Skala 0–20) | `float` | `float64` | `0.0`..`18.875` | `12.3333` | `null` |
| 3 | `Curricular units 1st sem (enrolled)` | Jumlah Mata Kuliah (Unit Kurikulum) Diambil Semester 1 | `int` | `int64` | `0`..`26` | `6` | `approved <= enrolled` |
| 4 | `Curricular units 1st sem (evaluations)` | Jumlah Evaluasi/Ujian Diikuti Semester 1 | `int` | `int64` | `0`..`45` | `8` | `null` |
| 5 | `Tuition fees up to date` | Status Pembayaran Biaya Kuliah Tepat Waktu | `category` | **`int64`** | `0`..`1` | `1` | `0: Tidak / Menunggak`, `1: Ya / Tepat Waktu` |
| 6 | `Scholarship holder` | Status Penerima Beasiswa | `category` | **`int64`** | `0`..`1` | `0` | `0: Tidak`, `1: Ya` |
| 7 | `Debtor` | Status Memiliki Tunggakan (Debitur) | `category` | **`int64`** | `0`..`1` | `0` | `0: Tidak`, `1: Ya` |
| 8 | `Admission grade` | Nilai Ujian Masuk Perguruan Tinggi (0–200) | `float` | `float64` | `95.0`..`190.0` | `126.4` | `null` |
| 9 | `Previous qualification (grade)` | Nilai Kualifikasi Pendidikan Sebelumnya (0–200) | `float` | `float64` | `97.0`..`190.0` | `133.1` | `null` |
| 10 | `Age at enrollment` | Usia Saat Pendaftaran (Tahun) | `int` | `int64` | `17`..`70` | `20` | `null` |

> **PERINGATAN KRITIS:** `"dtype": "category"` pada fitur #5, #6, #7 **HANYA** penanda widget dropdown/selectbox Streamlit. Saat mengirim JSON ke FastAPI atau membangun `DataFrame` model, nilainya **WAJIB integer `0` atau `1` (`int64`)**, **JANGAN** `.astype("category")`. Selain itu, pastikan form Streamlit tidak menampilkan field `Gender` untuk inferensi.

### B. `data/historical_students_seed.csv` (Untuk `seed_db.py`)
- Total `3.630` baris × `14` kolom: `row_index`, 10 kolom fitur di atas, `gender_group`, `actual_label`, `split_group`.
- `gender_group`: `0` = `"Perempuan"`, `1` = `"Laki-laki"` (terverifikasi dari metadata UCI 697 `"1 – male 0 – female"`).
- `actual_label`: `0` = `"Graduate"`, `1` = `"Dropout"`.
- `split_group`: `"train"` (`2.541`), `"val"` (`544`), `"test"` (`545`).

### C. `artifacts/audit_metrics.json`
- **Root metadata & disclaimer:** `timestamp`, `random_seed`, `artifact_hash`, `is_fallback_mode`, `gate_status`, `active_model_name`, `primary_candidate_name`, `feature_names`, `cross_column_constraints`, `gender_mapping`, `temporal_validity_note`, `proxy_disclaimer`, `shap_contract`, `runtime_environment`.
  *(Catatan UI: `temporal_validity_note` dan `proxy_disclaimer` sudah terpisah tanpa teks duplikat—tampilkan keduanya sesuai konteks masing-masing tanpa khawatir duplikasi).*
- **Metrik aktif Test Set (root):** `accuracy`, `precision_dropout`, `recall_dropout`, `recall_ci_low`, `recall_ci_high`, `f1_score`, `roc_auc`, `caseload_flagged`, `caseload_pct`, `dp_diff`, `disparate_impact`, `eo_tpr_diff`, `eo_tpr_ci_low`, `eo_tpr_ci_high`, `eo_fpr_diff`, `eo_diff`.
- **Kunci `model_comparison`:** tepat 3 kunci yaitu **`"baseline"`**, **`"reweighing"`**, dan **`"gridsearch"`** (di dalam `"gridsearch"` terdapat `"model_id": "gridsearch_10"` dan `"selected_grid_index": 10`). Setiap entri memiliki metrik Test Set lengkap termasuk `caseload_flagged`, `caseload_pct`, `dp_diff`, `disparate_impact`, `eo_fpr_diff`, `eo_diff`, `eo_tpr_ci_low`, `eo_tpr_ci_high`, `recall_ci_low`, `recall_ci_high`, serta rincian subkelompok pada `"subgroups"` (dan `"subgroup_metrics"`).
- **Kunci Subkelompok (`"Perempuan"` & `"Laki-laki"`):** memuat `gender_code` (`0`/`1`), `label`, `count`, `selection_rate`, `tpr`, `fpr`, `tpr_delta_vs_baseline`.
- **`gate_details`:** memuat `passed_all_hard_gates`, `evaluation_mode` (`"point_estimate"`), `evaluation_policy`, `thresholds`, `hard_gates` (`gate_1_al_adl_equal_opportunity`, `gate_2_hifz_al_mal_utility_efficiency`, `gate_3_la_dharar_anti_leveling_down`, `gate_4_determinism`), `warning_flags` (`warn_dp_diff`, `warn_disparate_impact`, `warn_fpr_diff`), `failure_reasons`, dan `validation_selection` (termasuk `candidates_summary` berisi seluruh `22` kandidat).

---

## 5. Pemetaan Endpoint FastAPI & Halaman Streamlit

| Komponen Website | Sumber Data / Modul ML yang Dipakai | Aturan Penting |
| :--- | :--- | :--- |
| `GET /health` | `FairEduPredictor.verify_artifact_hash()` & `audit_metrics.json` | Kembalikan status model aktif, `gate_status`, `is_fallback_mode`, `artifact_hash`. |
| `POST /api/v1/assess` | `FairEduPredictor.predict_one(payload)` + simpan ke DB (tanpa PII/`Gender`) | Tangkap `PayloadValidationError` -> HTTP 422; catat `is_fallback_mode` & `requires_manual_verification`. |
| `PATCH /api/v1/assessments/{case_code}/decision` | DB SQLModel (`assessments`) | Simpan keputusan verifikasi manual dosen wali (`pendampingan` / `abaikan` + catatan). |
| `GET /api/v1/assessments` | DB SQLModel (`assessments`) | Daftar riwayat asesmen anonim per `case_code`. |
| `GET /api/v1/audit/summary` | `artifacts/audit_metrics.json` | Sajikan KPI aktif, Bootstrap 95% CI, status 4 Hard Gate, `temporal_validity_note`, dan `proxy_disclaimer`. |
| `GET /api/v1/audit/compare` | `audit_metrics.json["model_comparison"]` & `artifacts/comparison_samples.json` | Sajikan komparasi 3 model (`baseline`, `reweighing`, `gridsearch`) dan daftar sampel flip (`[]` diizinkan). |
| `POST /api/v1/audit/evaluate` | `audit_metrics.json` & tabel `audit_logs` | Terapkan **idempotensi berbasis `artifact_hash`** agar tidak mencatat duplikat jika hash sama. |
| `GET /api/v1/audit/logs` | DB SQLModel (`audit_logs`) | Riwayat eksekusi audit gerbang etika. |
| **Halaman 1 (`1_Penilaian_Kasus.py`)** | `feature_schema.json` -> `POST /api/v1/assess` | Render form dari `feature_schema.json` (widget dropdown untuk `category`, tetap kirim `int` `0`/`1`); tampilkan banner peringatan mode fallback jika `is_fallback_mode == true`; tampilkan grafik SHAP lokal dari `top_factors`. |
| **Halaman 2 (`2_Dasbor_Audit_Etika.py`)** | `GET /api/v1/audit/summary` & `compare` | Tampilkan 4 Hard Gate Maqashid + Bootstrap 95% CI + `eo_diff` + grafik perbandingan 3 model & subkelompok `Perempuan` vs `Laki-laki` + `temporal_validity_note` & `proxy_disclaimer` terpisah. |
| **Halaman 3 (`3_Simulasi_Komparasi.py`)** | `GET /api/v1/audit/compare` & `logs` | **WAJIB tangani `comparison_samples == []` dengan Empty State** di bawah ini! |

### Redaksi Wajib Empty State Halaman 3 (`comparison_samples.json == []`)
> **Mode Cadangan (Fallback) Aktif — 0 Kasus Perubahan Prediksi**
>
> Dari 5 kandidat model yang lolos saringan efisiensi dan *anti-leveling down* di Validation Set (`recall >= 0.70`, `precision >= 0.50`, `caseload_pct <= 0.65`, `max_tpr_drop <= 0.05`), kandidat peringkat #1 (`baseline`, `eo_tpr_diff = 0.1243` di Validation Set) **gagal memenuhi Hard Gate 1 (*Equal Opportunity* `eo_tpr_diff <= 0.08`)** saat dievaluasi satu kali pada Test Set (`eo_tpr_diff = 0.1265`). Sesuai aturan anti-*test leakage*, sistem tidak memilih ulang model lain dari Test Set melainkan mengaktifkan **Mode Fallback** (`is_fallback_mode = true`, `gate_status = "TIDAK_LOLOS_GERBANG"`). Karena `active_model.joblib` identik bit-per-bit dengan `baseline_model.joblib`, terdapat **0 kasus perbedaan prediksi (*flip*)** di Test Set sehingga `comparison_samples.json` bernilai `[]` secara normal dan verifikasi manual oleh operator sangat dianjurkan.

---

## 6. Referensi Angka Terverifikasi & Checklist Verifikasi Website Agent

### Angka Kunci Test Set (`n = 545`, `artifacts/audit_metrics.json`)

| Skenario (`model_comparison` key) | `model_id` | Accuracy | Precision | Recall (95% CI) | F1-Score | Caseload | `eo_tpr_diff` (95% CI) | `eo_fpr_diff` | `eo_diff` | `dp_diff` | DI |
| :--- | :--- | ---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `baseline` *(Aktif / Fallback)* | `baseline` | `0.8789` | `0.8621` | `0.8216` `[0.7711, 0.8744]` | `0.8413` | `203` (`37.25%`) | `0.1265` `[0.0246, 0.2323]` | `0.0964` | `0.1265` | `0.2921` | `0.4819` |
| `reweighing` *(Pembanding)* | `reweighing` | `0.8936` | `0.8856` | `0.8357` `[0.7793, 0.8864]` | `0.8599` | `201` (`36.88%`) | `0.0799` `[0.0053, 0.1783]` | `0.0683` | `0.0799` | `0.2652` | `0.5111` |
| `gridsearch` *(Pembanding)* | `gridsearch_10` | `0.8789` | `0.8621` | `0.8216` `[0.7711, 0.8744]` | `0.8413` | `203` (`37.25%`) | `0.1265` `[0.0246, 0.2323]` | `0.0964` | `0.1265` | `0.2921` | `0.4819` |

*(Catatan ilmiah: `reweighing` mencatat `eo_tpr_diff = 0.0799 <= 0.08` di Test Set, tetapi pada Validation Set peringkat #1 berdasarkan `eo_tpr_diff` terkecil adalah `baseline` (`0.1243` vs `0.1434`). Sistem sengaja tidak mengganti model berdasarkan Test Set demi bebas test leakage.)*

### Checklist Wajib Website Agent Sebelum Selesai
1. Pastikan seluruh pengujian ML & inferensi yang sudah ada tetap lulus (`0` regresi):
   ```powershell
   .venv\Scripts\python.exe -m pytest tests/test_ml.py tests/test_inference.py -v
   ```
2. Jalankan tes API FastAPI + SQLModel (`seed_db.py`, `/health`, `/api/v1/assess` 200 & 422, idempotensi `/api/v1/audit/evaluate`, `/api/v1/audit/summary`, `/api/v1/audit/compare`) dan pastikan halaman Streamlit 1–3 berjalan bersih tanpa error.
3. Lengkapi Bagian 6 pada `README.md` dengan instruksi menjalankan backend & frontend yang sudah dibangun.
