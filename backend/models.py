"""Definisi skema tabel database SQLModel untuk FairEdu Auditor."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlmodel import Field, SQLModel


def utc_now() -> datetime:
    """Mengembalikan stempel waktu UTC sadar zona waktu (timezone-aware)."""
    return datetime.now(timezone.utc)


class HistoricalStudent(SQLModel, table=True):
    """Tabel mahasiswa historis dari split beku UCI 697 untuk keperluan audit."""

    __tablename__ = "historical_students"

    id: int | None = Field(default=None, primary_key=True)
    row_index: int = Field(unique=True, index=True)
    features_json: str
    gender_group: int = Field(index=True)
    actual_label: int = Field(index=True)
    split_group: str = Field(index=True, max_length=16)


class Assessment(SQLModel, table=True):
    """Tabel riwayat asesmen risiko mahasiswa anonim dan keputusan manusia."""

    __tablename__ = "assessments"

    id: int | None = Field(default=None, primary_key=True)
    case_code: str = Field(unique=True, index=True, max_length=40)
    features_json: str
    baseline_risk_probability: float
    risk_probability: float
    prediction: int
    risk_label: str = Field(max_length=64)
    decision_threshold: float
    active_model_name: str = Field(max_length=64)
    gate_status: str = Field(max_length=64)
    is_fallback_mode: bool
    requires_manual_verification: bool
    automatic_recommendation: str | None = Field(default=None, max_length=64)
    artifact_hash: str = Field(max_length=64)
    base_value: float
    shap_values_json: str
    top_factors_json: str
    human_decision: str = Field(default="MENUNGGU_PENINJAUAN", index=True, max_length=64)
    decision_note: str | None = Field(default=None)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class AuditLog(SQLModel, table=True):
    """Tabel jejak audit aktivitas sistem, keputusan manusia, dan gerbang etika."""

    __tablename__ = "audit_logs"

    id: int | None = Field(default=None, primary_key=True)
    action: str = Field(index=True, max_length=64)
    artifact_hash: str | None = Field(default=None, index=True, max_length=64)
    case_code: str | None = Field(default=None, index=True, max_length=40)
    gate_status: str | None = Field(default=None, max_length=64)
    is_fallback_mode: bool | None = Field(default=None)
    description: str
    created_at: datetime = Field(default_factory=utc_now)
