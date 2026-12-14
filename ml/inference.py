"""Modul inferensi tervalidasi dan penanganan error payload untuk backend FastAPI.

Modul ini menjadi pintu masuk tunggal antara JSON request body dari FastAPI/Streamlit
dan artefak model ML (active_model.joblib + TreeSHAP) agar:
1. Urutan kolom, tipe data (int64 untuk 3 kolom biner, bukan pandas.Categorical),
   rentang nilai, dan constraint approved <= enrolled selalu divalidasi ketat.
2. Field sensitif/PII (Gender, NIM, Nama) ditolak secara eksplisit di lapisan ML.
3. Kesalahan input menghasilkan PayloadValidationError terstruktur (siap dipetakan ke HTTP 422),
   bukan crash runtime 500 atau prediksi diam-diam keliru.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier

from ml.config import (
    ACTIVE_MODEL_PATH,
    AUDIT_METRICS_PATH,
    CONFIG_FILE_PATH,
    DECISION_THRESHOLD,
    FEATURE_SCHEMA_PATH,
    SEED_CSV_PATH,
)

INT64_MIN: int = int(np.iinfo(np.int64).min)
INT64_MAX: int = int(np.iinfo(np.int64).max)

FORBIDDEN_SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "gender",
        "gender_group",
        "jenis_kelamin",
        "jenis kelamin",
        "sex",
        "sex_code",
        "nim",
        "nik",
        "nama",
        "name",
        "student_name",
        "full_name",
        "email",
        "no_hp",
        "phone",
    }
)


class PayloadValidationError(ValueError):
    """Error validasi terstruktur untuk payload inferensi (siap dipetakan ke HTTP 422)."""

    def __init__(self, errors: list[dict[str, Any]]) -> None:
        self.errors = errors
        summary = "; ".join(f"{e['field']}: {e['message']}" for e in errors)
        super().__init__(f"Payload inferensi tidak valid ({len(errors)} kesalahan): {summary}")


def _add_error(errors: list[dict[str, Any]], field: str, code: str, message: str) -> None:
    errors.append({"field": field, "code": code, "message": message})


def validate_and_normalize_payload(
    payload: Any,
    schema: list[dict[str, Any]],
    *,
    enforce_schema_bounds: bool = True,
) -> dict[str, int | float]:
    """Memvalidasi payload JSON mentah terhadap feature_schema.json dan menormalisasi tipe."""
    errors: list[dict[str, Any]] = []

    if not isinstance(payload, dict):
        _add_error(
            errors,
            "__root__",
            "PAYLOAD_NOT_OBJECT",
            "Request body wajib berupa objek JSON (dict) berisi 10 fitur Semester 1.",
        )
        raise PayloadValidationError(errors)

    expected_cols = [item["column_name"] for item in schema]
    expected_set = set(expected_cols)

    # 1. Tolak eksplisit atribut sensitif/PII dan kunci asing
    for key in payload:
        key_norm = str(key).strip().lower()
        if key_norm in FORBIDDEN_SENSITIVE_KEYS:
            _add_error(
                errors,
                str(key),
                "FORBIDDEN_SENSITIVE_FIELD",
                "Atribut sensitif/PII (seperti Gender, NIM, atau Nama) dilarang masuk ke payload inferensi.",
            )
        elif key not in expected_set:
            _add_error(
                errors,
                str(key),
                "UNKNOWN_FIELD",
                f"Field '{key}' tidak dikenal dalam feature_schema.json.",
            )

    # 2. Validasi tiap kolom sesuai skema
    normalized: dict[str, int | float] = {}
    for item in schema:
        col = item["column_name"]
        dtype = item["dtype"]
        min_val = item["min"]
        max_val = item["max"]

        if col not in payload:
            _add_error(errors, col, "MISSING_FIELD", f"Field wajib '{col}' tidak ada pada payload.")
            continue

        raw_val = payload[col]
        if raw_val is None:
            _add_error(errors, col, "NULL_VALUE", f"Field '{col}' tidak boleh bernilai null/None.")
            continue

        if isinstance(raw_val, (bool, np.bool_)):
            _add_error(
                errors,
                col,
                "INVALID_TYPE_BOOL",
                f"Field '{col}' wajib berupa angka, bukan boolean ({raw_val}).",
            )
            continue

        if dtype in {"int", "category"}:
            if isinstance(raw_val, (int, np.integer)):
                val_int = int(raw_val)
            elif isinstance(raw_val, (float, np.floating)):
                val_f = float(raw_val)
                if not math.isfinite(val_f) or not val_f.is_integer():
                    _add_error(
                        errors,
                        col,
                        "INVALID_TYPE_INT",
                        f"Field '{col}' wajib berupa bilangan bulat (int), diterima {type(raw_val).__name__} ({raw_val!r}).",
                    )
                    continue
                val_int = int(val_f)
            else:
                _add_error(
                    errors,
                    col,
                    "INVALID_TYPE_INT",
                    f"Field '{col}' wajib berupa bilangan bulat (int), diterima {type(raw_val).__name__} ({raw_val!r}).",
                )
                continue

            if not (INT64_MIN <= val_int <= INT64_MAX):
                _add_error(
                    errors,
                    col,
                    "INTEGER_OVERFLOW",
                    f"Field '{col}' melebihi batas signed int64 [{INT64_MIN}, {INT64_MAX}].",
                )
                continue

            if dtype == "category":
                allowed_vals = {int(opt["value"]) for opt in (item.get("options") or [])}
                if allowed_vals and val_int not in allowed_vals:
                    _add_error(
                        errors,
                        col,
                        "INVALID_OPTION",
                        f"Field '{col}' hanya menerima nilai {sorted(allowed_vals)}, diterima {val_int}.",
                    )
                    continue

            if enforce_schema_bounds and not (min_val <= val_int <= max_val):
                _add_error(
                    errors,
                    col,
                    "OUT_OF_RANGE",
                    f"Field '{col}' bernilai {val_int}, di luar rentang valid [{min_val}, {max_val}].",
                )
                continue

            normalized[col] = val_int

        elif dtype == "float":
            if not isinstance(raw_val, (int, float, np.integer, np.floating)):
                _add_error(
                    errors,
                    col,
                    "INVALID_TYPE_FLOAT",
                    f"Field '{col}' wajib berupa angka desimal (float/int), diterima {type(raw_val).__name__} ({raw_val!r}).",
                )
                continue

            try:
                val_float = float(raw_val)
            except OverflowError:
                _add_error(
                    errors,
                    col,
                    "FLOAT_OVERFLOW",
                    f"Field '{col}' terlalu besar untuk dikonversi ke float64.",
                )
                continue

            if not math.isfinite(val_float):
                _add_error(
                    errors,
                    col,
                    "NON_FINITE_VALUE",
                    f"Field '{col}' tidak boleh bernilai NaN atau Infinity.",
                )
                continue

            if val_float == 0.0:
                val_float = 0.0

            if enforce_schema_bounds and not (float(min_val) <= val_float <= float(max_val)):
                _add_error(
                    errors,
                    col,
                    "OUT_OF_RANGE",
                    f"Field '{col}' bernilai {val_float}, di luar rentang valid [{min_val}, {max_val}].",
                )
                continue

            normalized[col] = val_float
        else:
            _add_error(errors, col, "UNSUPPORTED_SCHEMA_DTYPE", f"Tipe skema tidak didukung: {dtype!r}.")

    # 3. Validasi lintas-kolom: approved <= enrolled
    col_approved = "Curricular units 1st sem (approved)"
    col_enrolled = "Curricular units 1st sem (enrolled)"
    if col_approved in normalized and col_enrolled in normalized:
        if normalized[col_approved] > normalized[col_enrolled]:
            _add_error(
                errors,
                col_approved,
                "CROSS_COLUMN_VIOLATION",
                (
                    f"Jumlah mata kuliah lulus ({normalized[col_approved]}) tidak boleh melebihi "
                    f"jumlah mata kuliah diambil ({normalized[col_enrolled]})."
                ),
            )

    if errors:
        raise PayloadValidationError(errors)

    return normalized


class FairEduPredictor:
    """Wrapper inferensi tervalidasi (model + TreeSHAP) untuk dipakai langsung oleh FastAPI."""

    def __init__(
        self,
        model_path: Path = ACTIVE_MODEL_PATH,
        schema_path: Path = FEATURE_SCHEMA_PATH,
        audit_metrics_path: Path = AUDIT_METRICS_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.schema_path = Path(schema_path)
        self.audit_metrics_path = Path(audit_metrics_path)

        self.schema: list[dict[str, Any]] = json.loads(
            self.schema_path.read_text(encoding="utf-8")
        )
        self.feature_names: list[str] = [item["column_name"] for item in self.schema]
        self.schema_by_name: dict[str, dict[str, Any]] = {
            item["column_name"]: item for item in self.schema
        }
        self.audit_metadata: dict[str, Any] = json.loads(
            self.audit_metrics_path.read_text(encoding="utf-8")
        )

        loaded_model = joblib.load(self.model_path)
        if not isinstance(loaded_model, LGBMClassifier):
            raise TypeError(f"Artefak model wajib LGBMClassifier, ditemukan {type(loaded_model).__name__}.")
        self.model: LGBMClassifier = loaded_model
        self._verify_model_schema_alignment()
        self.explainer = shap.TreeExplainer(self.model)

        raw_ev = self.explainer.expected_value
        if isinstance(raw_ev, (list, np.ndarray)):
            self.base_value: float = float(raw_ev[1] if len(raw_ev) > 1 else raw_ev[0])
        else:
            self.base_value = float(raw_ev)

    def _verify_model_schema_alignment(self) -> None:
        """Memastikan artefak model, feature_schema.json, dan audit_metrics.json sinkron saat startup."""
        expected_norm = [col.replace(" ", "_") for col in self.feature_names]
        if self.model.n_features_in_ != len(self.feature_names):
            raise RuntimeError(
                f"Jumlah fitur model ({self.model.n_features_in_}) tidak cocok dengan schema ({len(self.feature_names)})."
            )
        if list(self.model.feature_name_) != expected_norm:
            raise RuntimeError(
                "Nama/urutan fitur pada active_model.joblib tidak cocok dengan feature_schema.json."
            )
        if self.model.booster_.pandas_categorical != []:
            raise RuntimeError(
                "Model mengandung pandas_categorical non-kosong; melanggar kontrak input int64."
            )
        if self.audit_metadata.get("feature_names") != self.feature_names:
            raise RuntimeError(
                "feature_names pada audit_metrics.json tidak cocok dengan feature_schema.json."
            )

    def verify_artifact_hash(
        self,
        seed_csv_path: Path = SEED_CSV_PATH,
        config_path: Path = CONFIG_FILE_PATH,
    ) -> bool:
        """Memverifikasi kecocokan SHA-256 artefak lokal terhadap audit_metrics.json."""
        hasher = hashlib.sha256()
        for path in (self.model_path, Path(seed_csv_path), Path(config_path)):
            if not path.exists():
                return False
            hasher.update(path.read_bytes())
        return hasher.hexdigest() == str(self.audit_metadata.get("artifact_hash", ""))

    def _build_dataframe(self, normalized: dict[str, int | float]) -> pd.DataFrame:
        """Menyusun DataFrame 1 baris dengan urutan kolom persis dan dtype numerik (int64/float64)."""
        row = {col: [normalized[col]] for col in self.feature_names}
        df = pd.DataFrame(row, columns=self.feature_names)
        for item in self.schema:
            col = item["column_name"]
            if item["dtype"] in {"int", "category"}:
                df[col] = df[col].astype("int64")
            else:
                df[col] = df[col].astype("float64")
        return df

    def _compute_shap_row(self, df: pd.DataFrame) -> np.ndarray:
        """Menghitung vektor SHAP (10,) kelas positif Dropout=1 secara thread-safe tanpa UserWarning."""
        explanation = self.explainer(df)
        arr = np.asarray(explanation.values, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]

        if arr.shape != (1, len(self.feature_names)):
            raise RuntimeError(
                f"Dimensi output SHAP tidak sesuai kontrak: {arr.shape}, diharapkan (1, {len(self.feature_names)})."
            )
        if not np.all(np.isfinite(arr)):
            raise RuntimeError("Output SHAP mengandung nilai NaN atau Infinity.")
        return arr[0]

    def predict_one(
        self,
        payload: dict[str, Any],
        *,
        top_k_shap: int = 4,
        enforce_schema_bounds: bool = True,
    ) -> dict[str, Any]:
        """Menjalankan validasi payload, prediksi risiko, dan penjelasan TreeSHAP lokal."""
        if isinstance(top_k_shap, (bool, np.bool_)) or not isinstance(top_k_shap, (int, np.integer)):
            raise ValueError(
                f"Parameter top_k_shap wajib berupa integer 1..{len(self.feature_names)}, diterima {top_k_shap!r}."
            )
        top_k = int(top_k_shap)
        if not (1 <= top_k <= len(self.feature_names)):
            raise ValueError(
                f"Parameter top_k_shap harus berada dalam rentang 1..{len(self.feature_names)}, diterima {top_k}."
            )

        normalized = validate_and_normalize_payload(
            payload,
            self.schema,
            enforce_schema_bounds=enforce_schema_bounds,
        )
        df = self._build_dataframe(normalized)

        probs = self.model.predict_proba(df)
        prob_dropout = float(probs[0, 1])
        if not math.isfinite(prob_dropout) or not (0.0 <= prob_dropout <= 1.0):
            raise RuntimeError(f"Probabilitas prediksi tidak valid: {prob_dropout!r}")

        # Menggunakan argmax agar identik 100% dengan LGBMClassifier.predict() termasuk pada titik 0.50
        pred_label = int(np.argmax(probs[0]))
        shap_row = self._compute_shap_row(df)

        shap_map = {
            col: round(float(shap_row[idx]), 6) for idx, col in enumerate(self.feature_names)
        }

        ranked_indices = sorted(
            range(len(self.feature_names)),
            key=lambda idx: (-abs(float(shap_row[idx])), self.feature_names[idx]),
        )[:top_k]

        top_factors: list[dict[str, Any]] = []
        for idx in ranked_indices:
            col = self.feature_names[idx]
            sv = round(float(shap_row[idx]), 6)
            direction = (
                "meningkatkan_risiko" if sv > 0 else ("menurunkan_risiko" if sv < 0 else "netral")
            )
            top_factors.append(
                {
                    "feature": col,
                    "label_id": self.schema_by_name[col]["label_id"],
                    "feature_value": normalized[col],
                    "shap_value": sv,
                    "direction": direction,
                }
            )

        is_fallback = bool(self.audit_metadata["is_fallback_mode"])
        return {
            "prediction": pred_label,
            "risk_label": "Berisiko Putus Studi" if pred_label == 1 else "Risiko Rendah (Cenderung Lulus)",
            "risk_probability": round(prob_dropout, 6),
            "decision_threshold": DECISION_THRESHOLD,
            "active_model_name": str(self.audit_metadata["active_model_name"]),
            "gate_status": str(self.audit_metadata["gate_status"]),
            "is_fallback_mode": is_fallback,
            "requires_manual_verification": is_fallback,
            "artifact_hash": str(self.audit_metadata["artifact_hash"]),
            "base_value": round(self.base_value, 6),
            "shap_values": shap_map,
            "top_factors": top_factors,
        }
