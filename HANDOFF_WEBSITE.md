# Kontrak Integrasi Website — FairEdu Auditor (ML & Fairness Engine)

Dokumen ini menjadi acuan resmi serah terima modul **Model AI & Fairness Engine** kepada tim pengembang website (**FastAPI + SQLModel + Streamlit**). Seluruh kontrak skema di bawah telah terverifikasi terhadap artefak aktual dan pengujian otomatis (`9 passed` pada `tests/test_ml.py`).

---

## 1. Daftar Berkas Handoff Wajib

| Berkas | Peran di Website | Status / Ringkasan |
| :--- | :--- | :--- |
| `artifacts/feature_schema.json` | Kontrak Pydantic & form input Streamlit Halaman 1 | Array JSON 10 fitur Semester 1 (tanpa `Gender`), `min`/`max`/`default_value` murni dari Train Set |
| `artifacts/active_model.joblib` | Estimator aktif inferensi Halaman 1 & `TreeExplainer` | Objek `LGBMClassifier` native (saat ini berisi fallback `baseline`) |
| `artifacts/baseline_model.joblib` | Estimator pembanding Halaman 3 | Objek `LGBMClassifier` native |
| `artifacts/audit_metrics.json` | Sumber metrik Dasbor Halaman 2 & status gerbang | JSON terstruktur (Test Set, Bootstrap 95% CI, `eo_diff`, `model_comparison`, `subgroup_metrics`, disclaimer) |
| `artifacts/comparison_samples.json` | Kasus perubahan prediksi (*flip*) Halaman 3 | Array JSON `0–5` objek (saat ini `[]`, wajib ditangani *empty state*) |
| `data/historical_students_seed.csv` | Sumber *seeding* basis data historis (`seed_db.py`) | `3.630` baris (`train=2541`, `val=544`, `test=545`) |
| `requirements.txt` | Pin versi pustaka terverifikasi | Terpisah antara runtime produksi FastAPI, opsional audit, dan dev/training |
| `.python-version` | Pin versi runtime Python | `3.13.2` (wajib Python `3.13.x`) |

- **Final `artifact_hash` (SHA-256 gabungan byte berurutan `artifacts/active_model.joblib` + `data/historical_students_seed.csv` + `ml/config.py`):**
  ```text
  f86f4c3669d890850e57228c901b82d0045a19b2732124e5066504d9ff95ec6d
  ```

---

## 2. Kebutuhan Runtime Python & Pemisahan Dependensi FastAPI

Backend FastAPI **WAJIB** menggunakan **Python `3.13.x`** (terverifikasi pada `3.13.2`, tercantum di `.python-version`; gunakan base image seperti `python:3.13-slim` pada `Dockerfile`) agar deserialisasi `joblib.load()` untuk `active_model.joblib` dan `baseline_model.joblib` berjalan tanpa error kompatibilitas pickle/LightGBM.

Pembagian paket di `requirements.txt`:
1. **Runtime Inferensi Minimal FastAPI (Wajib di container produksi):**
   - `lightgbm==4.7.0`
   - `scikit-learn==1.10.0`
   - `shap==0.54.1`
   - `numpy==2.5.5`
   - `pandas==3.1.2`
   - `scipy==1.18.1`
   - `joblib==1.6.0`
2. **Opsional Backend Audit:**
   - `fairlearn==0.15.0` *(pasang hanya jika endpoint seperti `/api/v1/audit/evaluate` menghitung ulang metrik keadilan saat runtime; tidak wajib jika backend cukup membaca `artifacts/audit_metrics.json`)*
3. **Khusus Pelatihan & Pengujian Lokal (JANGAN pasang di container produksi FastAPI):**
   - `ucimlrepo==0.0.7`
   - `pytest==9.2.0`

---

## 3. Kontrak Tipe Data 3 Fitur Biner (`int64` `0`/`1`, Dilarang `.astype("category")`)

Di `artifacts/feature_schema.json`, tiga kolom biner berikut memiliki `"dtype": "category"` beserta kunci `"options"`:
- `"Tuition fees up to date"`
- `"Scholarship holder"`
- `"Debtor"`

**Aturan Keras Backend FastAPI:**
- Kedua model (`active_model.joblib` dan `baseline_model.joblib`) dilatih dengan tipe numerik murni (`booster_.pandas_categorical == []`).
- Nilai `"dtype": "category"` di `feature_schema.json` **HANYA** berfungsi sebagai penanda widget dropdown/select di UI Streamlit bersama daftar `"options"`.
- Sebelum memanggil `.predict_proba(df)` atau `shap.TreeExplainer(model).shap_values(df)`, backend FastAPI **WAJIB** mengonversi ketiga kolom tersebut menjadi integer `0`/`1` (`int64`).
- **DILARANG** mengonversi ketiga kolom ke `pandas.Categorical` (`.astype("category")`), karena akan langsung memicu error runtime:
  `ValueError: train and valid dataset categorical_feature do not match.`

---

## 4. Validasi Input, Urutan Kolom `X`, & Isolasi `Gender`

- Matriks input `X` wajib memuat tepat **10 fitur Semester 1** sesuai urutan di `artifacts/feature_schema.json`:
  1. `Curricular units 1st sem (approved)` (`int`, `0..26`, default `5`)
  2. `Curricular units 1st sem (grade)` (`float`, `0.0..18.875`, default `12.3333`)
  3. `Curricular units 1st sem (enrolled)` (`int`, `0..26`, default `6`)
  4. `Curricular units 1st sem (evaluations)` (`int`, `0..45`, default `8`)
  5. `Tuition fees up to date` (`int 0/1`, default `1`)
  6. `Scholarship holder` (`int 0/1`, default `0`)
  7. `Debtor` (`int 0/1`, default `0`)
  8. `Admission grade` (`float`, `95.0..190.0`, default `126.4`)
  9. `Previous qualification (grade)` (`float`, `97.0..190.0`, default `133.1`)
  10. `Age at enrollment` (`int`, `17..70`, default `20`)
- **Isolasi Atribut Sensitif:** `Gender` **TIDAK BOLEH** dimasukkan ke matriks fitur `X` maupun ke skema input model.
- **Validasi Lintas-Kolom Form & Pydantic:** Terapkan aturan:
  ```text
  Curricular units 1st sem (approved) <= Curricular units 1st sem (enrolled)
  ```
- **Catatan Normalisasi Nama Kolom LightGBM 4.7.0:** LightGBM 4.7.0 menormalisasi spasi menjadi `_` di atribut internal `model.feature_name_` dan `model.feature_names_in_` (mis. `'Curricular_units_1st_sem_(approved)'`), namun pemanggilan `model.predict_proba(df)` dan `TreeExplainer.shap_values(df)` berjalan normal menggunakan `pandas.DataFrame` dengan nama kolom asli berspasi persis dari `feature_schema.json`. Validasi nama kolom backend sebaiknya merujuk langsung ke `feature_schema.json`.

---

## 5. Kontrak `shap.TreeExplainer` (Halaman 1)

Dengan `shap==0.54.1` dan `lightgbm==4.7.0`:
- Pemanggilan `shap.TreeExplainer(active_model).shap_values(df)` menggunakan `pandas.DataFrame` berkolom asli berspasi dari `feature_schema.json` mengembalikan **`numpy.ndarray` 2D** berdimensi **`(N, 10)`** secara langsung untuk kelas positif (`Dropout = 1`).
- Untuk inferensi tunggal Halaman 1 (`N = 1`), output berbentuk `(1, 10)`.
- `shap==0.54.1` memunculkan `UserWarning` legacy (`"LightGBM binary classifier with TreeExplainer shap values output has changed to a list of ndarray"`) ke `stderr`, namun tipe kembalian aktual yang terverifikasi di runtime adalah `numpy.ndarray` 2D `(N, 10)` (bukan `list`).

Contoh pola inferensi FastAPI minimal:
```python
import joblib
import pandas as pd
import shap

MODEL = joblib.load("artifacts/active_model.joblib")
EXPLAINER = shap.TreeExplainer(MODEL)
FEATURE_COLS = [
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Tuition fees up to date",
    "Scholarship holder",
    "Debtor",
    "Admission grade",
    "Previous qualification (grade)",
    "Age at enrollment",
]

def predict_with_shap(payload: dict) -> dict:
    # Pastikan 3 kolom biner bertipe int (0/1), BUKAN category
    df = pd.DataFrame([payload], columns=FEATURE_COLS)
    for col in ("Tuition fees up to date", "Scholarship holder", "Debtor"):
        df[col] = df[col].astype("int64")

    prob_dropout = float(MODEL.predict_proba(df)[0, 1])
    pred_label = int(MODEL.predict(df)[0])
    shap_row = EXPLAINER.shap_values(df)[0]  # shape (10,) untuk Dropout=1
    return {
        "prediction": pred_label,
        "risk_probability": prob_dropout,
        "shap_values": dict(zip(FEATURE_COLS, [float(v) for v in shap_row])),
    }
```

---

## 6. Struktur Kunci Aktual `artifacts/audit_metrics.json` & `data/historical_students_seed.csv`

### Root Keys `artifacts/audit_metrics.json`
- **Metadata & Kontrak:** `timestamp`, `random_seed`, `artifact_hash`, `is_fallback_mode`, `gate_status`, `active_model_name`, `primary_candidate_name`, `feature_names`, `cross_column_constraints`, `gender_mapping`, `temporal_validity_note`, `proxy_disclaimer`, `shap_contract`, `runtime_environment`.
  *(Catatan: `temporal_validity_note` dan `proxy_disclaimer` dipisahkan menjadi dua field berbeda di root agar UI tidak menampilkan teks duplikat).*
- **Metrik Model Aktif (Test Set):** `accuracy`, `precision_dropout`, `recall_dropout`, `recall_ci_low`, `recall_ci_high`, `f1_score`, `roc_auc`, `caseload_flagged`, `caseload_pct`, `dp_diff`, `disparate_impact`, `eo_tpr_diff`, `eo_tpr_ci_low`, `eo_tpr_ci_high`, `eo_fpr_diff`, `eo_diff`.
- **Audit Gerbang & Perbandingan:** `gate_details` (termasuk `validation_selection.candidates_summary` berisi seluruh 22 kandidat), `model_comparison`, `subgroup_metrics`.

### Kunci `model_comparison` & `subgroups`
- Kunci di dalam `audit_metrics["model_comparison"]` adalah:
  - `"baseline"` (`model_id`: `"baseline"`)
  - `"reweighing"` (`model_id`: `"reweighing"`)
  - `"gridsearch"` (`model_id`: `"gridsearch_10"`, `selected_grid_index`: `10`)
- Setiap entri di `model_comparison` memuat metrik Test Set lengkap: `accuracy`, `precision_dropout`, `recall_dropout`, `f1_score`, `roc_auc`, `caseload_flagged`, `caseload_pct`, `dp_diff`, `disparate_impact`, `eo_tpr_diff`, `eo_fpr_diff`, `eo_diff`, `max_tpr_drop`, `eo_tpr_ci_low`, `eo_tpr_ci_high`, `recall_ci_low`, `recall_ci_high`, serta rincian subkelompok.
- Rincian subkelompok tersedia pada kunci `"subgroups"` (dan `"subgroup_metrics"` — keduanya sengaja disediakan berpasangan demi kompatibilitas ke belakang) dengan kunci `"Perempuan"` (`gender_code: 0`) dan `"Laki-laki"` (`gender_code: 1`), masing-masing berisi `gender_code`, `label`, `count`, `selection_rate`, `tpr`, `fpr`, dan `tpr_delta_vs_baseline`.

### Skema `data/historical_students_seed.csv`
- Jumlah baris: `3.630` baris × `14` kolom (`row_index`, 10 fitur Semester 1 sesuai `feature_schema.json`, `gender_group`, `actual_label`, `split_group`).
- Nilai unik kolom non-fitur:
  - `gender_group`: `[0, 1]` (`0 = Perempuan`, `1 = Laki-laki`, terverifikasi dari `ucimlrepo` id=697 `"1 – male 0 – female"`)
  - `actual_label`: `[0, 1]` (`0 = Graduate`, `1 = Dropout`)
  - `split_group`: `['train', 'val', 'test']` (`train=2541`, `val=544`, `test=545`)

---

## 7. Redaksi Wajib Empty State Halaman 3 (`comparison_samples.json == []`)

Pada Halaman 3 (Komparasi Kasus *Flip* Baseline vs Model Aktif), `artifacts/comparison_samples.json` saat ini bernilai `[]` (array kosong). Ini merupakan **kondisi normal sistem**, bukan kesalahan data. Frontend Streamlit wajib menampilkan *empty state* dengan penjelasan metodologis berikut:

> **Status Mode Cadangan (Fallback) Aktif — 0 Kasus Perubahan Prediksi**
>
> Dari 5 kandidat model yang lolos saringan efisiensi dan *anti-leveling down* di Validation Set (`recall >= 0.70`, `precision >= 0.50`, `caseload_pct <= 0.65`, `max_tpr_drop <= 0.05`), kandidat peringkat #1 (`baseline`, `eo_tpr_diff = 0.1243` di Validation Set) **gagal memenuhi Hard Gate 1 (*Equal Opportunity* `eo_tpr_diff <= 0.08`)** saat dievaluasi satu kali pada Test Set (`eo_tpr_diff = 0.1265`). Sesuai aturan anti-*test leakage*, sistem tidak memilih ulang model lain dari Test Set melainkan mengaktifkan **Mode Fallback** (`is_fallback_mode = true`, `gate_status = "TIDAK_LOLOS_GERBANG"`). Karena `active_model.joblib` identik bit-per-bit dengan `baseline_model.joblib`, terdapat **0 kasus perbedaan prediksi (*flip*)** di Test Set sehingga `comparison_samples.json` bernilai `[]` secara normal dan verifikasi manual oleh operator sangat dianjurkan.
