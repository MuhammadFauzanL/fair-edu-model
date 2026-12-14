"""Lapisan layanan runtime ML, verifikasi integritas, dan serialisasi data."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from backend.models import Assessment, AuditLog
from ml.config import (
    ACTIVE_MODEL_PATH,
    AUDIT_METRICS_PATH,
    BASELINE_MODEL_PATH,
    COMPARISON_SAMPLES_PATH,
    FEATURE_SCHEMA_PATH,
)
from ml.inference import FairEduPredictor, validate_and_normalize_payload

EMPTY_STATE_EXPLANATION: str = (
    "Mode Cadangan (Fallback) Aktif — 0 Kasus Perubahan Prediksi. "
    "Dari 5 kandidat model yang lolos saringan efisiensi dan anti-leveling down di Validation Set "
    "(recall >= 0.70, precision >= 0.50, caseload_pct <= 0.65, max_tpr_drop <= 0.05), "
    "kandidat peringkat #1 ('baseline', eo_tpr_diff = 0.1243 di Validation Set) gagal memenuhi "
    "Hard Gate 1 (Equal Opportunity eo_tpr_diff <= 0.08) saat dievaluasi satu kali pada Test Set "
    "(eo_tpr_diff = 0.1265). Sesuai aturan anti-test leakage, sistem tidak memilih ulang model lain "
    "dari Test Set melainkan mengaktifkan Mode Fallback (is_fallback_mode = true, "
    "gate_status = 'TIDAK_LOLOS_GERBANG'). Karena active_model.joblib identik bit-per-bit dengan "
    "baseline_model.joblib, terdapat 0 kasus perbedaan prediksi (flip) di Test Set sehingga "
    "comparison_samples.json bernilai [] secara normal dan verifikasi manual oleh operator sangat dianjurkan."
)


class FairEduRuntimeService:
    """Pengelola siklus hidup FairEduPredictor, pembanding baseline, dan artefak audit."""

    def __init__(
        self,
        active_model_path: Path = ACTIVE_MODEL_PATH,
        baseline_model_path: Path = BASELINE_MODEL_PATH,
        schema_path: Path = FEATURE_SCHEMA_PATH,
        audit_metrics_path: Path = AUDIT_METRICS_PATH,
        comparison_samples_path: Path = COMPARISON_SAMPLES_PATH,
    ) -> None:
        self._lock = threading.Lock()
        self.predictor = FairEduPredictor(
            model_path=active_model_path,
            schema_path=schema_path,
            audit_metrics_path=audit_metrics_path,
        )
        self.artifact_hash_valid: bool = self.predictor.verify_artifact_hash()
        if not self.artifact_hash_valid:
            raise RuntimeError(
                "artifact_hash mismatch: artefak ML tidak sinkron dengan audit_metrics.json!"
            )

        if active_model_path.read_bytes() == baseline_model_path.read_bytes():
            self.baseline_predictor = self.predictor
        else:
            self.baseline_predictor = FairEduPredictor(
                model_path=baseline_model_path,
                schema_path=schema_path,
                audit_metrics_path=audit_metrics_path,
            )

        self.audit_metrics: dict[str, Any] = json.loads(
            audit_metrics_path.read_text(encoding="utf-8")
        )
        self.comparison_samples: list[dict[str, Any]] = json.loads(
            comparison_samples_path.read_text(encoding="utf-8")
        )

    def get_empty_state_explanation(self) -> str:
        """Menyusun narasi Empty State aktual dari audit_metrics.json."""
        if self.comparison_samples:
            return ""
        primary = str(self.audit_metrics.get("primary_candidate_name") or "baseline")
        val_reason = str(
            self.audit_metrics.get("gate_details", {})
            .get("validation_selection", {})
            .get("selection_reason", "")
        )
        failures = "; ".join(
            self.audit_metrics.get("gate_details", {}).get("failure_reasons", [])
        )
        return (
            f"Mode Cadangan (Fallback) Aktif — 0 Kasus Perubahan Prediksi. "
            f"{val_reason} Saat dievaluasi satu kali pada Test Set, kandidat '{primary}' "
            f"tidak memenuhi syarat gerbang ({failures}). Sesuai aturan anti-test leakage, "
            "sistem tidak memilih ulang model lain dari Test Set melainkan mengaktifkan Mode Fallback "
            "(is_fallback_mode = true, gate_status = 'TIDAK_LOLOS_GERBANG'). Karena active_model.joblib "
            "identik bit-per-bit dengan baseline_model.joblib, terdapat 0 kasus perbedaan prediksi (flip)."
        )

    @property
    def schema(self) -> list[dict[str, Any]]:
        """Mengembalikan daftar skema 10 fitur Semester 1."""
        return self.predictor.schema

    def predict(self, features: dict[str, Any], top_k_shap: int = 4) -> dict[str, Any]:
        """Menjalankan inferensi tervalidasi thread-safe pada model aktif dan baseline."""
        normalized_features = validate_and_normalize_payload(features, self.schema)
        with self._lock:
            result = self.predictor.predict_one(features, top_k_shap=top_k_shap)
            if self.baseline_predictor is self.predictor:
                baseline_prob = float(result["risk_probability"])
            else:
                baseline_res = self.baseline_predictor.predict_one(features, top_k_shap=1)
                baseline_prob = float(baseline_res["risk_probability"])

        is_fallback = bool(result["is_fallback_mode"])
        gate_passed = (not is_fallback) and result["gate_status"] == "MEMENUHI_AMBANG"
        auto_rec: str | None = None
        if gate_passed:
            auto_rec = (
                "PRIORITAS_PENDAMPINGAN" if result["prediction"] == 1 else "PEMANTAUAN_RUTIN"
            )

        return {
            **result,
            "baseline_risk_probability": baseline_prob,
            "automatic_recommendation": auto_rec,
            "normalized_features": normalized_features,
        }


def serialize_assessment(row: Assessment) -> dict[str, Any]:
    """Mengonversi baris tabel Assessment menjadi dictionary siap respons JSON API."""
    return {
        "case_code": row.case_code,
        "features": json.loads(row.features_json),
        "baseline_risk_probability": row.baseline_risk_probability,
        "risk_probability": row.risk_probability,
        "prediction": row.prediction,
        "risk_label": row.risk_label,
        "decision_threshold": row.decision_threshold,
        "active_model_name": row.active_model_name,
        "gate_status": row.gate_status,
        "is_fallback_mode": row.is_fallback_mode,
        "requires_manual_verification": row.requires_manual_verification,
        "automatic_recommendation": row.automatic_recommendation,
        "artifact_hash": row.artifact_hash,
        "base_value": row.base_value,
        "shap_values": json.loads(row.shap_values_json),
        "top_factors": json.loads(row.top_factors_json),
        "human_decision": row.human_decision,
        "decision_note": row.decision_note,
        "created_at": row.created_at.isoformat(),
        "updated_at": row.updated_at.isoformat(),
    }


def serialize_audit_log(row: AuditLog) -> dict[str, Any]:
    """Mengonversi baris tabel AuditLog menjadi dictionary siap respons JSON API."""
    return {
        "id": row.id,
        "action": row.action,
        "artifact_hash": row.artifact_hash,
        "case_code": row.case_code,
        "gate_status": row.gate_status,
        "is_fallback_mode": row.is_fallback_mode,
        "description": row.description,
        "created_at": row.created_at.isoformat(),
    }
