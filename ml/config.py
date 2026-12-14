"""Konfigurasi terpusat dan terkunci untuk pipeline FairEdu Auditor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Seed deterministik global
RANDOM_SEED: int = 42

# Identitas dataset resmi UCI Machine Learning Repository
UCI_DATASET_ID: int = 697
TARGET_COLUMN_RAW: str = "Target"
DROPPED_TARGET_CLASS: str = "Enrolled"
TARGET_LABEL_MAP: dict[str, int] = {"Dropout": 1, "Graduate": 0}

# Atribut sensitif (dipisahkan dari matriks fitur X)
SENSITIVE_COLUMN: str = "Gender"
# Terverifikasi langsung dari metadata resmi ucimlrepo id=697 pada Tahap 1
GENDER_UCI_METADATA_DESC: str = "1 – male 0 – female"
GENDER_LABELS: dict[int, str] = {0: "Perempuan", 1: "Laki-laki"}

# Proporsi stratified split beku (70% Train / 15% Validation / 15% Test)
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# Fitur makroekonomi yang wajib dibuang permanen (anti-leakage kohort)
MACRO_COLUMNS: tuple[str, ...] = ("Unemployment rate", "Inflation rate", "GDP")

# 10 fitur Semester 1 terpilih (urutan terkunci 1:1 dengan artifacts/feature_schema.json)
# Gender TIDAK BOLEH masuk ke daftar ini maupun ke feature_schema.json.
SELECTED_FEATURES: list[str] = [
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

# Spesifikasi antarmuka Streamlit per fitur (selaras dengan SELECTED_FEATURES).
# Catatan kontrak FastAPI: nilai "dtype": "category" pada 3 fitur biner hanya menjadi
# penanda widget dropdown UI bersama "options"; saat inferensi model, matriks fitur X
# WAJIB diisi tipe numerik int (0/1), JANGAN dikonversi ke pandas.Categorical.
FEATURE_UI_SPECS: dict[str, dict[str, Any]] = {
    "Curricular units 1st sem (approved)": {
        "label_id": "Jumlah Mata Kuliah (Unit Kurikulum) Lulus Semester 1",
        "dtype": "int",
        "options": None,
        "constraint_note": "Curricular units 1st sem (approved) <= Curricular units 1st sem (enrolled)",
    },
    "Curricular units 1st sem (grade)": {
        "label_id": "Rata-rata Nilai Semester 1 (Skala 0–20)",
        "dtype": "float",
        "options": None,
        "constraint_note": None,
    },
    "Curricular units 1st sem (enrolled)": {
        "label_id": "Jumlah Mata Kuliah (Unit Kurikulum) Diambil Semester 1",
        "dtype": "int",
        "options": None,
        "constraint_note": "Curricular units 1st sem (approved) <= Curricular units 1st sem (enrolled)",
    },
    "Curricular units 1st sem (evaluations)": {
        "label_id": "Jumlah Evaluasi/Ujian Diikuti Semester 1",
        "dtype": "int",
        "options": None,
        "constraint_note": None,
    },
    "Tuition fees up to date": {
        "label_id": "Status Pembayaran Biaya Kuliah Tepat Waktu",
        "dtype": "category",
        "options": [
            {"value": 0, "label": "Tidak / Menunggak"},
            {"value": 1, "label": "Ya / Tepat Waktu"},
        ],
        "constraint_note": None,
    },
    "Scholarship holder": {
        "label_id": "Status Penerima Beasiswa",
        "dtype": "category",
        "options": [
            {"value": 0, "label": "Tidak"},
            {"value": 1, "label": "Ya"},
        ],
        "constraint_note": None,
    },
    "Debtor": {
        "label_id": "Status Memiliki Tunggakan (Debitur)",
        "dtype": "category",
        "options": [
            {"value": 0, "label": "Tidak"},
            {"value": 1, "label": "Ya"},
        ],
        "constraint_note": None,
    },
    "Admission grade": {
        "label_id": "Nilai Ujian Masuk Perguruan Tinggi (0–200)",
        "dtype": "float",
        "options": None,
        "constraint_note": None,
    },
    "Previous qualification (grade)": {
        "label_id": "Nilai Kualifikasi Pendidikan Sebelumnya (0–200)",
        "dtype": "float",
        "options": None,
        "constraint_note": None,
    },
    "Age at enrollment": {
        "label_id": "Usia Saat Pendaftaran (Tahun)",
        "dtype": "int",
        "options": None,
        "constraint_note": None,
    },
}

CROSS_COLUMN_CONSTRAINTS: list[str] = [
    "Curricular units 1st sem (approved) <= Curricular units 1st sem (enrolled)"
]

# Hyperparameter deterministik untuk estimator dasar LightGBM
LGBM_PARAMS: dict[str, Any] = {
    "random_state": RANDOM_SEED,
    "deterministic": True,
    "n_jobs": 1,
    "force_col_wise": True,
    "verbosity": -1,
}

# Hyperparameter regularisasi tervalidasi untuk mengurangi overfitting & menstabilkan bias
LGBM_REGULARIZED_PARAMS: dict[str, Any] = {
    **LGBM_PARAMS,
    "max_depth": 3,
    "num_leaves": 7,
    "min_child_samples": 40,
    "reg_lambda": 5.0,
    "learning_rate": 0.05,
    "n_estimators": 120,
}

REWEIGHING_ALPHAS: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
CV_N_SPLITS: int = 5

# Dimensi audit tambahan (diisolasi dari fitur prediksi jika bukan fitur Semester 1)
AGE_ADULT_THRESHOLD: int = 23
AGE_GROUP_LABELS: dict[int, str] = {
    0: "Usia Muda (<23 thn)",
    1: "Usia Dewasa (>=23 thn)",
}
DISPLACED_COLUMN: str = "Displaced"
DISPLACED_UCI_METADATA_DESC: str = "1 – yes 0 – no"
DISPLACED_LABELS: dict[int, str] = {
    0: "Tidak Merantau (Lokal)",
    1: "Merantau (Displaced)",
}

GRIDSEARCH_GRID_SIZE: int = 20
BOOTSTRAP_N_RESAMPLES: int = 1000
DECISION_THRESHOLD: float = 0.50

# Ambang batas Gerbang Etika Berbasis Maqashid (terkunci sebelum pelatihan).
# Catatan: Seluruh ambang numerik di bawah merupakan operasionalisasi rekayasa tim
# atas prinsip Maqashid Syariah, bukan ketetapan fatwa atau nash syar'i.
MAX_EO_TPR_DIFF: float = 0.08  # Hard Gate 1 (Al-'Adl / Equal Opportunity)
MIN_RECALL: float = 0.70  # Hard Gate 2 (Hifz al-Mal / Recall Floor)
MIN_PRECISION: float = 0.50  # Hard Gate 2 (Hifz al-Mal / Efficiency Floor)
MAX_CASELOAD_PCT: float = 0.65  # Hard Gate 2 (Hifz al-Mal / Max Caseload [0.0, 1.0])
MAX_TPR_DROP: float = 0.05  # Hard Gate 3 (La Dharar wa la Dhirar / Anti-Leveling Down)

# Ambang peringatan non-blokir
WARN_DP_DIFF: float = 0.10
WARN_MIN_DI: float = 0.80
WARN_FPR_DIFF: float = 0.10

# Kebijakan evaluasi gerbang etika (terkunci)
GATE_EVALUATION_MODE: str = "point_estimate"
GATE_EVALUATION_POLICY: str = (
    "Hard Gate mengevaluasi estimasi titik (eo_tpr_diff <= 0.08, "
    "recall_dropout >= 0.70, precision_dropout >= 0.50, caseload_pct <= 0.65, "
    "max_tpr_drop <= 0.05), sedangkan rentang Bootstrap 95% CI "
    "(eo_tpr_ci_low, eo_tpr_ci_high, recall_ci_low, recall_ci_high) "
    "ditampilkan sebagai indikator ketidakpastian pengukuran."
)

# Lokasi berkas proyek & artefak handoff
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"

SEED_CSV_PATH: Path = DATA_DIR / "historical_students_seed.csv"
FEATURE_SCHEMA_PATH: Path = ARTIFACTS_DIR / "feature_schema.json"
ACTIVE_MODEL_PATH: Path = ARTIFACTS_DIR / "active_model.joblib"
BASELINE_MODEL_PATH: Path = ARTIFACTS_DIR / "baseline_model.joblib"
AUDIT_METRICS_PATH: Path = ARTIFACTS_DIR / "audit_metrics.json"
COMPARISON_SAMPLES_PATH: Path = ARTIFACTS_DIR / "comparison_samples.json"
CONFIG_FILE_PATH: Path = Path(__file__).resolve()

# Catatan jujur validitas temporal fitur finansial
FINANCIAL_TEMPORAL_NOTE: str = (
    "Dokumentasi resmi UCI ID 697 tidak mencantumkan stempel waktu (timestamp) pencatatan "
    "untuk fitur finansial ('Tuition fees up to date', 'Debtor', dan 'Scholarship holder'). "
    "Mengingat laju dropout pada kelompok 'Tuition fees up to date = 0' mencapai 94,03%, "
    "ketiga fitur finansial tersebut berpotensi mengandung ambiguitas temporal dan reverse causality "
    "(misalnya mahasiswa menghentikan pembayaran biaya kuliah setelah memutuskan putus studi) "
    "sehingga tidak diklaim terbukti tercatat murni pada akhir Semester 1."
)

# Penafian batasan proksi dan representasi dataset (terpisah dari temporal_validity_note)
PROXY_DISCLAIMER: str = (
    "Model dilatih menggunakan dataset publik UCI ID 697 (Portugal) dengan membuang "
    "794 baris kelas Enrolled (right-censored), yang berpotensi menimbulkan bias seleksi. "
    "Kondisi sosio-ekonomi dan sistem biaya pendidikan tinggi Portugal tidak dapat "
    "digeneralisasi secara langsung ke perguruan tinggi di Indonesia tanpa kalibrasi lokal. "
    "Seluruh ambang numerik Gerbang Etika merupakan operasionalisasi rekayasa tim atas "
    "prinsip Maqashid Syariah, bukan ketetapan fatwa atau nash."
)
