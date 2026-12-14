"""Lapisan layanan runtime ML, verifikasi integritas, audit trail, dan serialisasi v2.0."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from sqlmodel import Session

from backend.models import (
    AcademicPeriod,
    AcademicUnit,
    ActivityLog,
    Assessment,
    AssessmentRevision,
    AuditLog,
    CaseFollowup,
    CorrectionRequest,
    PasswordResetRequest,
    SiteSetting,
    User,
)
from ml.config import (
    ACTIVE_MODEL_PATH,
    AUDIT_METRICS_PATH,
    BASELINE_MODEL_PATH,
    COMPARISON_SAMPLES_PATH,
    FEATURE_SCHEMA_PATH,
)
from ml.inference import FairEduPredictor, validate_and_normalize_payload

EMPTY_STATE_EXPLANATION: str = (
    "Belum ada kasus yang berubah prediksinya karena model yang aktif saat ini masih memakai model standar "
    "(baseline). Keputusan pendampingan tetap melalui verifikasi dosen wali, dan perbandingan antar-metode "
    "dapat dilihat pada grafik di bawah."
)

ROLE_MATRIX_DEFINITION: list[dict[str, Any]] = [
    {
        "role": "staff",
        "label": "Dosen Wali / Staf Pendamping",
        "description": "Eksekutor operasional dengan isolasi data per pengguna untuk penilaian anonim dan pendampingan.",
        "permissions": {
            "dashboard": ["Lihat ringkasan & KPI kasus pribadi", "Lihat pengingat jadwal tindak lanjut pribadi"],
            "asesmen": [
                "Buat penilaian kasus anonim baru",
                "Gunakan simulator skenario intervensi (What-If)",
                "Lihat & kelola kasus yang ditugaskan kepada dirinya saja",
                "Tetapkan keputusan pendampingan & catatan tindak lanjut berkala",
                "Ajukan tiket koreksi data kasus",
            ],
            "akun": ["Ubah nama tampilan & kata sandi pribadi", "Lihat riwayat aktivitas akun pribadi"],
            "administrasi": [],
        },
    },
    {
        "role": "manager_admin",
        "label": "Admin Pengelola / Kaprodi / Penjaminan Mutu",
        "description": "Pengelola program studi yang memantau beban pendampingan, meninjau koreksi, dan mengakses evaluasi model.",
        "permissions": {
            "dashboard": ["Lihat ringkasan agregat lintas staf", "Lihat rekap beban pendampingan per dosen wali"],
            "asesmen": [
                "Lihat seluruh kasus lintas staf termasuk filter arsip",
                "Edit 10 fitur input kasus dengan alasan wajib (memicu prediksi ulang otomatis & riwayat revisi)",
                "Override keputusan pendampingan, alihkan kepemilikan kasus, & arsipkan/pulihkan kasus",
                "Unggah penilaian massal CSV anonim",
                "Tinjau & setujui/tolak tiket koreksi kasus dari dosen wali",
            ],
            "evaluasi_model": [
                "Akses perbandingan 3 metode mitigasi & pemerataan antar-kelompok",
                "Catat peninjauan evaluasi model secara idempoten",
                "Ekspor laporan pendampingan & ringkasan evaluasi (CSV/PDF)",
            ],
            "data_master_dan_staf": [
                "Kelola data master Program Studi/Unit & Periode Akademik",
                "Kelola akun khusus role staff & proses tiket lupa password role staff",
            ],
        },
    },
    {
        "role": "system_admin",
        "label": "Admin Sistem",
        "description": "Administrator penuh lintas unit dengan kontrol konfigurasi portal, seluruh role pengguna, dan integritas sistem.",
        "permissions": {
            "operasional_dan_evaluasi": ["Memiliki seluruh hak operasional, pengelolaan kasus, data master, & evaluasi model"],
            "manajemen_pengguna": [
                "Kelola pengguna lintas seluruh role (staff, manager_admin, system_admin)",
                "Ubah role pengguna (dengan pengaman anti self-lockout admin tunggal)",
                "Reset kata sandi & paksa hentikan seluruh sesi aktif (revoke-sessions)",
                "Proses tiket lupa password seluruh level pengguna",
            ],
            "pengaturan_dan_sistem": [
                "Kelola identitas portal, nama instansi, warna aksen, & unggah logo persisten",
                "Akses penuh log aktivitas sistem (append-only) & ekspor CSV",
                "Pantau kesehatan sistem, integritas SHA-256 artefak ML, & statistik tabel database",
            ],
        },
    },
]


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
        """Menyusun narasi kondisi kosong sampel perubahan prediksi dengan bahasa operasional lugas."""
        if self.comparison_samples:
            return ""
        is_fallback = bool(self.audit_metrics.get("is_fallback_mode"))
        if is_fallback:
            return EMPTY_STATE_EXPLANATION
        return (
            "Belum ditemukan sampel perubahan prediksi antara model standar dan model aktif pada himpunan uji."
        )

    @property
    def schema(self) -> list[dict[str, Any]]:
        """Mengembalikan daftar skema 10 fitur Semester 1."""
        return self.predictor.schema

    def predict(
        self,
        features: dict[str, Any],
        top_k_shap: int = 4,
        *,
        enforce_schema_bounds: bool = True,
    ) -> dict[str, Any]:
        """Menjalankan inferensi tervalidasi thread-safe pada model aktif dan baseline."""
        normalized_features = validate_and_normalize_payload(
            features,
            self.schema,
            enforce_schema_bounds=enforce_schema_bounds,
        )
        with self._lock:
            result = self.predictor.predict_one(
                features,
                top_k_shap=top_k_shap,
                enforce_schema_bounds=enforce_schema_bounds,
            )
            if self.baseline_predictor is self.predictor:
                baseline_prob = float(result["risk_probability"])
            else:
                baseline_res = self.baseline_predictor.predict_one(
                    features,
                    top_k_shap=1,
                    enforce_schema_bounds=enforce_schema_bounds,
                )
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


def log_activity(
    session: Session,
    *,
    actor_user_id: int | None,
    actor_role: str,
    action: str,
    target_type: str | None = None,
    target_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    ip_address: str | None = None,
) -> ActivityLog:
    """Menambahkan satu entri log aktivitas baru (append-only) ke sesi database."""
    entry = ActivityLog(
        actor_user_id=actor_user_id,
        actor_role=actor_role,
        action=action,
        target_type=target_type,
        target_id=target_id,
        metadata_json=json.dumps(metadata or {}, ensure_ascii=False),
        ip_address=ip_address,
    )
    session.add(entry)
    return entry


def build_assessment_snapshot(row: Assessment) -> dict[str, Any]:
    """Membuat snapshot lengkap kondisi kasus sebelum/sesudah perubahan untuk assessment_revisions."""
    return {
        "features": json.loads(row.input_features_json),
        "prediction": row.prediction,
        "risk_label": row.risk_label,
        "risk_probability": row.risk_probability,
        "baseline_risk_probability": row.baseline_risk_probability,
        "human_decision": row.human_decision,
        "decision_note": row.decision_note,
        "workflow_status": row.workflow_status,
        "assigned_to_user_id": row.assigned_to_user_id,
        "unit_id": row.unit_id,
        "period_id": row.period_id,
        "is_archived": row.is_archived,
        "archived_reason": row.archived_reason,
        "revision_count": row.revision_count,
    }


def serialize_unit(row: AcademicUnit) -> dict[str, Any]:
    """Mengonversi entitas AcademicUnit ke dictionary siap respons JSON."""
    return {
        "id": row.id,
        "code": row.code,
        "name": row.name,
        "faculty": row.faculty,
        "is_active": row.is_active,
        "created_at": row.created_at.isoformat(),
        "updated_at": row.updated_at.isoformat(),
    }


def serialize_period(row: AcademicPeriod) -> dict[str, Any]:
    """Mengonversi entitas AcademicPeriod ke dictionary siap respons JSON."""
    return {
        "id": row.id,
        "code": row.code,
        "name": row.name,
        "start_date": row.start_date.isoformat() if row.start_date else None,
        "end_date": row.end_date.isoformat() if row.end_date else None,
        "is_active": row.is_active,
        "created_at": row.created_at.isoformat(),
        "updated_at": row.updated_at.isoformat(),
    }


def serialize_user(
    row: User,
    *,
    unit_map: dict[int, AcademicUnit] | None = None,
) -> dict[str, Any]:
    """Mengonversi entitas User ke dictionary aman tanpa mengekspos password_hash."""
    unit = unit_map.get(row.unit_id) if (unit_map and row.unit_id is not None) else None
    return {
        "id": row.id,
        "username": row.username,
        "full_name": row.full_name,
        "role": row.role,
        "unit_id": row.unit_id,
        "unit_code": unit.code if unit else None,
        "unit_name": unit.name if unit else None,
        "is_active": row.is_active,
        "must_change_password": row.must_change_password,
        "last_login_at": row.last_login_at.isoformat() if row.last_login_at else None,
        "created_at": row.created_at.isoformat(),
        "updated_at": row.updated_at.isoformat(),
    }


def serialize_assessment(
    row: Assessment,
    *,
    unit_map: dict[int, AcademicUnit] | None = None,
    period_map: dict[int, AcademicPeriod] | None = None,
    user_map: dict[int, User] | None = None,
) -> dict[str, Any]:
    """Mengonversi entitas Assessment ke dictionary siap respons JSON API."""
    unit = unit_map.get(row.unit_id) if unit_map else None
    period = period_map.get(row.period_id) if period_map else None
    assignee = user_map.get(row.assigned_to_user_id) if user_map else None
    creator = user_map.get(row.created_by_user_id) if user_map else None
    features = json.loads(row.input_features_json)
    return {
        "id": row.id,
        "case_code": row.case_code,
        "unit_id": row.unit_id,
        "unit_code": unit.code if unit else None,
        "unit_name": unit.name if unit else None,
        "period_id": row.period_id,
        "period_code": period.code if period else None,
        "period_name": period.name if period else None,
        "created_by_user_id": row.created_by_user_id,
        "created_by_name": creator.full_name if creator else None,
        "assigned_to_user_id": row.assigned_to_user_id,
        "assigned_to_name": assignee.full_name if assignee else None,
        "updated_by_user_id": row.updated_by_user_id,
        "features": features,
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
        "workflow_status": row.workflow_status,
        "revision_count": row.revision_count,
        "is_archived": row.is_archived,
        "archived_reason": row.archived_reason,
        "created_at": row.created_at.isoformat(),
        "updated_at": row.updated_at.isoformat(),
    }


def serialize_revision(
    row: AssessmentRevision,
    *,
    user_map: dict[int, User] | None = None,
) -> dict[str, Any]:
    """Mengonversi baris AssessmentRevision ke dictionary siap respons JSON."""
    editor = user_map.get(row.edited_by_user_id) if user_map else None
    return {
        "id": row.id,
        "assessment_id": row.assessment_id,
        "revision_number": row.revision_number,
        "edited_by_user_id": row.edited_by_user_id,
        "edited_by_name": editor.full_name if editor else None,
        "edit_type": row.edit_type,
        "reason": row.reason,
        "before_snapshot": json.loads(row.before_snapshot_json),
        "after_snapshot": json.loads(row.after_snapshot_json),
        "created_at": row.created_at.isoformat(),
    }


def serialize_correction_request(
    row: CorrectionRequest,
    *,
    assessment_map: dict[int, Assessment] | None = None,
    user_map: dict[int, User] | None = None,
) -> dict[str, Any]:
    """Mengonversi baris CorrectionRequest ke dictionary siap respons JSON."""
    assessment = assessment_map.get(row.assessment_id) if assessment_map else None
    requester = user_map.get(row.requested_by_user_id) if user_map else None
    reviewer = (
        user_map.get(row.reviewed_by_user_id)
        if (user_map and row.reviewed_by_user_id is not None)
        else None
    )
    return {
        "id": row.id,
        "assessment_id": row.assessment_id,
        "case_code": assessment.case_code if assessment else None,
        "requested_by_user_id": row.requested_by_user_id,
        "requested_by_name": requester.full_name if requester else None,
        "requested_changes": json.loads(row.requested_changes_json),
        "reason": row.reason,
        "status": row.status,
        "reviewed_by_user_id": row.reviewed_by_user_id,
        "reviewed_by_name": reviewer.full_name if reviewer else None,
        "review_note": row.review_note,
        "created_at": row.created_at.isoformat(),
        "reviewed_at": row.reviewed_at.isoformat() if row.reviewed_at else None,
    }


def serialize_followup(
    row: CaseFollowup,
    *,
    user_map: dict[int, User] | None = None,
) -> dict[str, Any]:
    """Mengonversi baris CaseFollowup ke dictionary siap respons JSON."""
    author = user_map.get(row.author_user_id) if user_map else None
    return {
        "id": row.id,
        "assessment_id": row.assessment_id,
        "author_user_id": row.author_user_id,
        "author_name": author.full_name if author else None,
        "action_type": row.action_type,
        "note": row.note,
        "next_review_date": row.next_review_date.isoformat() if row.next_review_date else None,
        "created_at": row.created_at.isoformat(),
    }


def serialize_password_reset(
    row: PasswordResetRequest,
    *,
    user_map: dict[int, User] | None = None,
    unit_map: dict[int, AcademicUnit] | None = None,
) -> dict[str, Any]:
    """Mengonversi tiket PasswordResetRequest ke dictionary siap respons JSON."""
    target_user = user_map.get(row.user_id) if user_map else None
    handler = (
        user_map.get(row.handled_by_user_id)
        if (user_map and row.handled_by_user_id is not None)
        else None
    )
    unit = (
        unit_map.get(target_user.unit_id)
        if (unit_map and target_user and target_user.unit_id is not None)
        else None
    )
    return {
        "id": row.id,
        "user_id": row.user_id,
        "username": target_user.username if target_user else None,
        "full_name": target_user.full_name if target_user else None,
        "user_role": target_user.role if target_user else None,
        "unit_name": unit.name if unit else None,
        "note": row.note,
        "status": row.status,
        "handled_by_user_id": row.handled_by_user_id,
        "handled_by_name": handler.full_name if handler else None,
        "handled_note": row.handled_note,
        "created_at": row.created_at.isoformat(),
        "handled_at": row.handled_at.isoformat() if row.handled_at else None,
    }


def serialize_audit_log(
    row: AuditLog,
    *,
    user_map: dict[int, User] | None = None,
) -> dict[str, Any]:
    """Mengonversi baris AuditLog ke dictionary siap respons JSON."""
    evaluator = (
        user_map.get(row.evaluated_by_user_id)
        if (user_map and row.evaluated_by_user_id is not None)
        else None
    )
    return {
        "id": row.id,
        "artifact_hash": row.artifact_hash,
        "active_model_name": row.active_model_name,
        "gate_status": row.gate_status,
        "is_fallback_mode": row.is_fallback_mode,
        "evaluated_by_user_id": row.evaluated_by_user_id,
        "evaluated_by_name": evaluator.full_name if evaluator else None,
        "summary": json.loads(row.summary_json),
        "created_at": row.created_at.isoformat(),
    }


def serialize_activity_log(
    row: ActivityLog,
    *,
    user_map: dict[int, User] | None = None,
) -> dict[str, Any]:
    """Mengonversi baris ActivityLog ke dictionary siap respons JSON."""
    actor = (
        user_map.get(row.actor_user_id)
        if (user_map and row.actor_user_id is not None)
        else None
    )
    return {
        "id": row.id,
        "actor_user_id": row.actor_user_id,
        "actor_username": actor.username if actor else None,
        "actor_name": actor.full_name if actor else None,
        "actor_role": row.actor_role,
        "action": row.action,
        "target_type": row.target_type,
        "target_id": row.target_id,
        "metadata": json.loads(row.metadata_json),
        "ip_address": row.ip_address,
        "created_at": row.created_at.isoformat(),
    }


def serialize_branding(row: SiteSetting) -> dict[str, Any]:
    """Mengonversi singleton SiteSetting ke dictionary respons branding publik."""
    return {
        "app_name": row.app_name,
        "institution_name": row.institution_name,
        "login_tagline": row.login_tagline,
        "primary_color": row.primary_color,
        "logo_data_uri": row.logo_data_uri,
        "updated_at": row.updated_at.isoformat(),
    }
