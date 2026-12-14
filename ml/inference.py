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

import json
import math
import warnings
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
    DECISION_THRESHOLD,
    FEATURE_SCHEMA_PATH,
)

FORBIDDEN_SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "gender",
        "jenis_kelamin",
        "sex",
        "nim",
        "nama",
        "name",
        "student_name",
        "full_name",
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

        if isinstance(raw_val, bool):
            _add_error(
                errors,
                col,
                "INVALID_TYPE_BOOL",
                f"Field '{col}' wajib berupa angka, bukan boolean ({raw_val}).",
            )
            continue

        if dtype in {"int", "category"}:
            if isinstance(raw_val, int):
                val_int = int(raw_val)
            elif isinstance(raw_val, float) and math.isfinite(raw_val) and raw_val.is_integer():
                val_int = int(raw_val)
            else:
                _add_error(
                    errors,
                    col,
                    "INVALID_TYPE_INT",
                    f"Field '{col}' wajib berupa bilangan bulat (int), diterima {type(raw_val).__name__} ({raw_val!r}).",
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
            if not isinstance(raw_val, (int, float)):
                _add_error(
                    errors,
                    col,
                    "INVALID_TYPE_FLOAT",
                    f"Field '{col}' wajib berupa angka desimal (float/int), diterima {type(raw_val).__name__} ({raw_val!r}).",
                )
                continue

            val_float = float(raw_val)
            if not math.isfinite(val_float):
                _add_error(
                    errors,
                    col,
                    "NON_FINITE_VALUE",
                    f"Field '{col}' tidak boleh bernilai NaN atau Infinity.",
                )
                continue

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
        self.explainer = shap.TreeExplainer(self.model)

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
        """Menghitung vektor SHAP (10,) kelas positif Dropout=1 tanpa spam UserWarning legacy."""
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="LightGBM binary classifier with TreeExplainer shap values output has changed*",
                category=UserWarning,
            )
            raw_sv = self.explainer.shap_values(df)

        if isinstance(raw_sv, list):
            arr = np.asarray(raw_sv[1] if len(raw_sv) > 1 else raw_sv[0], dtype=float)
        else:
            arr = np.asarray(raw_sv, dtype=float)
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

        pred_label = int(prob_dropout >= DECISION_THRESHOLD)
        shap_row = self._compute_shap_row(df)

        shap_map = {
            col: round(float(shap_row[idx]), 6) for idx, col in enumerate(self.feature_names)
        }

        ranked_indices = sorted(
            range(len(self.feature_names)),
            key=lambda idx: (-abs(float(shap_row[idx])), self.feature_names[idx]),
        )[: max(1, min(int(top_k_shap), len(self.feature_names)))]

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
            "shap_values": shap_map,
            "top_factors": top_factors,
        }
