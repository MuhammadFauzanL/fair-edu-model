"""Definisi 12 skema tabel database SQLModel untuk FairEdu Auditor PRD v2.0."""

from __future__ import annotations

from datetime import date, datetime, timezone

from sqlalchemy import Column, Text
from sqlmodel import Field, SQLModel


def utc_now() -> datetime:
    """Mengembalikan stempel waktu UTC sadar zona waktu (timezone-aware)."""
    return datetime.now(timezone.utc)


class AcademicUnit(SQLModel, table=True):
    """Tabel data master Program Studi / Unit Akademik."""

    __tablename__ = "academic_units"

    id: int | None = Field(default=None, primary_key=True)
    code: str = Field(unique=True, index=True, max_length=24)
    name: str = Field(max_length=120)
    faculty: str = Field(max_length=120)
    is_active: bool = Field(default=True, index=True)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class AcademicPeriod(SQLModel, table=True):
    """Tabel data master Periode Akademik (hanya satu periode aktif dalam satu waktu)."""

    __tablename__ = "academic_periods"

    id: int | None = Field(default=None, primary_key=True)
    code: str = Field(unique=True, index=True, max_length=24)
    name: str = Field(max_length=120)
    start_date: date | None = Field(default=None)
    end_date: date | None = Field(default=None)
    is_active: bool = Field(default=False, index=True)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class User(SQLModel, table=True):
    """Tabel pengguna sistem dengan RBAC 3 tingkat dan manajemen sesi token_version."""

    __tablename__ = "users"

    id: int | None = Field(default=None, primary_key=True)
    username: str = Field(unique=True, index=True, max_length=64)
    full_name: str = Field(max_length=120)
    password_hash: str = Field(sa_column=Column(Text, nullable=False))
    role: str = Field(index=True, max_length=32)
    unit_id: int | None = Field(default=None, foreign_key="academic_units.id", index=True)
    is_active: bool = Field(default=True, index=True)
    must_change_password: bool = Field(default=False)
    token_version: int = Field(default=1)
    last_login_at: datetime | None = Field(default=None)
    created_by_user_id: int | None = Field(default=None, foreign_key="users.id")
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class PasswordResetRequest(SQLModel, table=True):
    """Tabel antrean tiket Lupa Password tanpa SMTP berbasis persetujuan admin."""

    __tablename__ = "password_reset_requests"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    note: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    status: str = Field(default="PENDING", index=True, max_length=24)
    handled_by_user_id: int | None = Field(default=None, foreign_key="users.id")
    handled_note: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    created_at: datetime = Field(default_factory=utc_now)
    handled_at: datetime | None = Field(default=None)


class Assessment(SQLModel, table=True):
    """Tabel kasus penilaian risiko mahasiswa anonim dengan kepemilikan staf & alur kerja."""

    __tablename__ = "assessments"

    id: int | None = Field(default=None, primary_key=True)
    case_code: str = Field(unique=True, index=True, max_length=40)
    unit_id: int = Field(foreign_key="academic_units.id", index=True)
    period_id: int = Field(foreign_key="academic_periods.id", index=True)
    created_by_user_id: int = Field(foreign_key="users.id")
    assigned_to_user_id: int = Field(foreign_key="users.id", index=True)
    updated_by_user_id: int | None = Field(default=None, foreign_key="users.id")
    input_features_json: str = Field(sa_column=Column(Text, nullable=False))
    baseline_risk_probability: float
    prediction: int
    risk_label: str = Field(max_length=64)
    risk_probability: float
    decision_threshold: float
    base_value: float
    shap_values_json: str = Field(sa_column=Column(Text, nullable=False))
    top_factors_json: str = Field(sa_column=Column(Text, nullable=False))
    active_model_name: str = Field(max_length=64)
    gate_status: str = Field(max_length=64)
    is_fallback_mode: bool
    requires_manual_verification: bool
    automatic_recommendation: str | None = Field(default=None, max_length=64)
    artifact_hash: str = Field(max_length=64)
    human_decision: str = Field(default="MENUNGGU_PENINJAUAN", index=True, max_length=64)
    decision_note: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    workflow_status: str = Field(default="MENUNGGU_PENINJAUAN", index=True, max_length=32)
    revision_count: int = Field(default=0)
    is_archived: bool = Field(default=False, index=True)
    archived_reason: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class AssessmentRevision(SQLModel, table=True):
    """Tabel rekam jejak revisi input, override keputusan, pengalihan, atau pengarsipan."""

    __tablename__ = "assessment_revisions"

    id: int | None = Field(default=None, primary_key=True)
    assessment_id: int = Field(foreign_key="assessments.id", index=True)
    revision_number: int
    edited_by_user_id: int = Field(foreign_key="users.id")
    edit_type: str = Field(max_length=32)
    reason: str = Field(sa_column=Column(Text, nullable=False))
    before_snapshot_json: str = Field(sa_column=Column(Text, nullable=False))
    after_snapshot_json: str = Field(sa_column=Column(Text, nullable=False))
    created_at: datetime = Field(default_factory=utc_now)


class CorrectionRequest(SQLModel, table=True):
    """Tabel ajuan koreksi input kasus oleh dosen wali untuk ditinjau admin pengelola."""

    __tablename__ = "correction_requests"

    id: int | None = Field(default=None, primary_key=True)
    assessment_id: int = Field(foreign_key="assessments.id", index=True)
    requested_by_user_id: int = Field(foreign_key="users.id", index=True)
    requested_changes_json: str = Field(sa_column=Column(Text, nullable=False))
    reason: str = Field(sa_column=Column(Text, nullable=False))
    status: str = Field(default="PENDING", index=True, max_length=24)
    reviewed_by_user_id: int | None = Field(default=None, foreign_key="users.id")
    review_note: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    created_at: datetime = Field(default_factory=utc_now)
    reviewed_at: datetime | None = Field(default=None)


class CaseFollowup(SQLModel, table=True):
    """Tabel timeline tindak lanjut pendampingan akademik per kasus."""

    __tablename__ = "case_followups"

    id: int | None = Field(default=None, primary_key=True)
    assessment_id: int = Field(foreign_key="assessments.id", index=True)
    author_user_id: int = Field(foreign_key="users.id")
    action_type: str = Field(max_length=32)
    note: str = Field(sa_column=Column(Text, nullable=False))
    next_review_date: date | None = Field(default=None)
    created_at: datetime = Field(default_factory=utc_now)


class SiteSetting(SQLModel, table=True):
    """Tabel singleton identitas visual portal & logo persisten Base64 di database."""

    __tablename__ = "site_settings"

    id: int | None = Field(default=1, primary_key=True)
    app_name: str = Field(default="FairEdu Auditor", max_length=80)
    institution_name: str = Field(default="Portal Pendampingan Akademik", max_length=120)
    login_tagline: str = Field(
        default="Platform pemantauan mahasiswa Semester 1 untuk membantu dosen wali mengenali kendala akademik dan mengatur jadwal pendampingan.",
        sa_column=Column(Text, nullable=False),
    )
    primary_color: str = Field(default="#15803D", max_length=16)
    logo_data_uri: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    updated_by_user_id: int | None = Field(default=None, foreign_key="users.id")
    updated_at: datetime = Field(default_factory=utc_now)


class AuditLog(SQLModel, table=True):
    """Tabel append-only riwayat peninjauan evaluasi model (dilindungi trigger SQL)."""

    __tablename__ = "audit_logs"

    id: int | None = Field(default=None, primary_key=True)
    artifact_hash: str = Field(index=True, max_length=64)
    active_model_name: str = Field(max_length=64)
    gate_status: str = Field(max_length=64)
    is_fallback_mode: bool
    evaluated_by_user_id: int | None = Field(default=None, foreign_key="users.id")
    summary_json: str = Field(sa_column=Column(Text, nullable=False))
    created_at: datetime = Field(default_factory=utc_now)


class ActivityLog(SQLModel, table=True):
    """Tabel append-only log aktivitas seluruh aktor sistem (dilindungi trigger SQL)."""

    __tablename__ = "activity_logs"

    id: int | None = Field(default=None, primary_key=True)
    actor_user_id: int | None = Field(default=None, foreign_key="users.id", index=True)
    actor_role: str = Field(index=True, max_length=32)
    action: str = Field(index=True, max_length=64)
    target_type: str | None = Field(default=None, index=True, max_length=40)
    target_id: str | None = Field(default=None, index=True, max_length=64)
    metadata_json: str = Field(default="{}", sa_column=Column(Text, nullable=False))
    ip_address: str | None = Field(default=None, max_length=64)
    created_at: datetime = Field(default_factory=utc_now, index=True)


class HistoricalStudent(SQLModel, table=True):
    """Tabel mahasiswa historis read-only dari split beku UCI 697 (3.630 baris)."""

    __tablename__ = "historical_students"

    id: int | None = Field(default=None, primary_key=True)
    row_index: int = Field(unique=True, index=True)
    features_json: str = Field(sa_column=Column(Text, nullable=False))
    gender_group: int = Field(index=True)
    actual_label: int = Field(index=True)
    split_group: str = Field(index=True, max_length=16)
