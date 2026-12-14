"""Skema validasi Pydantic v2 untuk seluruh endpoint REST FairEdu Auditor v2.0."""

from __future__ import annotations

import base64
import binascii
import json
import re
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.config import MAX_LOGO_BYTES
from backend.security import validate_password_strength
from ml.config import FEATURE_SCHEMA_PATH
from ml.inference import FORBIDDEN_SENSITIVE_KEYS

CASE_CODE_REGEX = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
USERNAME_REGEX = re.compile(r"^[A-Za-z0-9_.-]{3,64}$")
CODE_REGEX = re.compile(r"^[A-Za-z0-9_-]{2,24}$")
HEX_COLOR_REGEX = re.compile(r"^#[0-9A-Fa-f]{6}$")
DATA_URI_LOGO_REGEX = re.compile(
    r"^data:(image/png|image/webp|image/svg\+xml)(?:;charset=[^;,]+)?;base64,([A-Za-z0-9+/=\s]+)$"
)
SVG_UNSAFE_REGEX = re.compile(
    r"(<\s*script\b|javascript\s*:|on[a-z]+\s*=|<\s*iframe\b|<\s*object\b|<\s*embed\b)",
    re.IGNORECASE,
)


def _load_example_features() -> dict[str, int | float]:
    """Memuat contoh nilai bawaan 10 fitur dari feature_schema.json untuk Swagger."""
    if FEATURE_SCHEMA_PATH.exists():
        schema = json.loads(FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))
        return {item["column_name"]: item["default_value"] for item in schema}
    return {}


def _clean_required_text(value: str, field_label: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_label} tidak boleh kosong atau hanya berisi spasi.")
    return cleaned


class LoginRequest(BaseModel):
    """Payload autentikasi masuk menggunakan username dan kata sandi."""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)

    @field_validator("username")
    @classmethod
    def clean_username(cls, value: str) -> str:
        return _clean_required_text(value, "Username")


class ForgotPasswordRequest(BaseModel):
    """Payload permintaan reset kata sandi berbasis tiket admin (tanpa SMTP)."""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(..., min_length=1, max_length=64)
    note: str | None = Field(default=None, max_length=500)

    @field_validator("username")
    @classmethod
    def clean_username(cls, value: str) -> str:
        return _clean_required_text(value, "Username")

    @field_validator("note")
    @classmethod
    def clean_note(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ProfileUpdateRequest(BaseModel):
    """Payload pembaruan profil mandiri pengguna."""

    model_config = ConfigDict(extra="forbid")

    full_name: str = Field(..., min_length=2, max_length=120)

    @field_validator("full_name")
    @classmethod
    def clean_full_name(cls, value: str) -> str:
        return _clean_required_text(value, "Nama lengkap")


class ChangePasswordRequest(BaseModel):
    """Payload penggantian kata sandi akun mandiri."""

    model_config = ConfigDict(extra="forbid")

    old_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=8, max_length=128)

    @field_validator("new_password")
    @classmethod
    def check_strength(cls, value: str) -> str:
        return validate_password_strength(value)


class AssessRequest(BaseModel):
    """Payload permintaan asesmen risiko mahasiswa (tanpa PII maupun atribut Gender)."""

    model_config = ConfigDict(extra="forbid")

    case_code: str | None = Field(default=None, max_length=40)
    features: dict[str, Any] = Field(
        ...,
        json_schema_extra={"example": _load_example_features()},
    )
    top_k_shap: int = Field(default=4, ge=1, le=10)
    unit_id: int | None = Field(default=None, ge=1)
    period_id: int | None = Field(default=None, ge=1)
    assigned_to_user_id: int | None = Field(default=None, ge=1)

    @field_validator("case_code")
    @classmethod
    def validate_case_code(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if not CASE_CODE_REGEX.fullmatch(cleaned):
            raise ValueError(
                "Kode kasus hanya boleh berisi huruf, angka, tanda hubung (-), atau garis bawah (_), maksimal 40 karakter."
            )
        return cleaned


class SimulateRequest(BaseModel):
    """Payload simulasi what-if tanpa menyimpan ke database."""

    model_config = ConfigDict(extra="forbid")

    features: dict[str, Any] = Field(
        ...,
        json_schema_extra={"example": _load_example_features()},
    )
    top_k_shap: int = Field(default=4, ge=1, le=10)


class DecisionUpdateRequest(BaseModel):
    """Payload pembaruan keputusan verifikasi manual (Human-in-the-Loop)."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal[
        "PERLU_PENDAMPINGAN",
        "PERLU_EVALUASI_LANJUT",
        "TIDAK_PERLU_PENDAMPINGAN",
    ]
    note: str = Field(..., min_length=1, max_length=1000)
    workflow_status: Literal[
        "MENUNGGU_PENINJAUAN",
        "DALAM_PENDAMPINGAN",
        "ESKALASI",
        "SELESAI",
    ] | None = Field(default=None)

    @field_validator("note")
    @classmethod
    def validate_non_empty_note(cls, value: str) -> str:
        return _clean_required_text(value, "Alasan keputusan")


class FollowupCreateRequest(BaseModel):
    """Payload penambahan catatan tindak lanjut pendampingan berkala."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal[
        "KONSELING_AKADEMIK",
        "RUJUKAN_BEASISWA",
        "HUBUNGI_WALI",
        "CATATAN_EVALUASI",
    ]
    note: str = Field(..., min_length=1, max_length=2000)
    next_review_date: date | None = Field(default=None)

    @field_validator("note")
    @classmethod
    def clean_note(cls, value: str) -> str:
        return _clean_required_text(value, "Catatan tindak lanjut")


class CorrectionRequestCreate(BaseModel):
    """Payload pengajuan koreksi input kasus oleh dosen wali."""

    model_config = ConfigDict(extra="forbid")

    case_code: str = Field(..., min_length=1, max_length=40)
    requested_changes: dict[str, Any] = Field(..., min_length=1)
    reason: str = Field(..., min_length=1, max_length=1000)

    @field_validator("case_code")
    @classmethod
    def clean_case_code(cls, value: str) -> str:
        return _clean_required_text(value, "Kode kasus")

    @field_validator("requested_changes")
    @classmethod
    def check_requested_changes(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not value:
            raise ValueError("Daftar perubahan fitur tidak boleh kosong.")
        for key in value:
            if str(key).strip().lower() in FORBIDDEN_SENSITIVE_KEYS:
                raise ValueError(
                    f"Atribut sensitif/PII '{key}' tidak diizinkan pada ajuan koreksi kasus."
                )
        return value

    @field_validator("reason")
    @classmethod
    def clean_reason(cls, value: str) -> str:
        return _clean_required_text(value, "Alasan pengajuan koreksi")


class AssessmentEditRequest(BaseModel):
    """Payload edit 10 data input kasus oleh pengelola/admin sistem (wajib reason, anti-manipulasi skor)."""

    model_config = ConfigDict(extra="forbid")

    features: dict[str, Any]
    reason: str = Field(..., min_length=1, max_length=1000)
    correction_request_id: int | None = Field(default=None, ge=1)

    @field_validator("reason")
    @classmethod
    def clean_reason(cls, value: str) -> str:
        return _clean_required_text(value, "Alasan revisi")


class AssessmentReassignRequest(BaseModel):
    """Payload pengalihan kepemilikan kasus ke dosen wali lain."""

    model_config = ConfigDict(extra="forbid")

    assigned_to_user_id: int = Field(..., ge=1)
    reason: str = Field(..., min_length=1, max_length=1000)

    @field_validator("reason")
    @classmethod
    def clean_reason(cls, value: str) -> str:
        return _clean_required_text(value, "Alasan pengalihan")


class AssessmentArchiveRequest(BaseModel):
    """Payload arsip atau pemulihan kasus (soft-delete)."""

    model_config = ConfigDict(extra="forbid")

    is_archived: bool
    reason: str = Field(..., min_length=1, max_length=1000)

    @field_validator("reason")
    @classmethod
    def clean_reason(cls, value: str) -> str:
        return _clean_required_text(value, "Alasan pengarsipan")


class CorrectionRequestReview(BaseModel):
    """Payload persetujuan atau penolakan tiket koreksi oleh pengelola/admin."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["APPROVED", "REJECTED"]
    review_note: str = Field(..., min_length=1, max_length=1000)
    apply_changes: bool = Field(default=True)

    @field_validator("review_note")
    @classmethod
    def clean_review_note(cls, value: str) -> str:
        return _clean_required_text(value, "Catatan peninjauan")


class UnitCreateRequest(BaseModel):
    """Payload pembuatan Program Studi / Unit Akademik baru."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(..., min_length=2, max_length=24)
    name: str = Field(..., min_length=2, max_length=120)
    faculty: str = Field(..., min_length=2, max_length=120)
    is_active: bool = Field(default=True)

    @field_validator("code")
    @classmethod
    def validate_code(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not CODE_REGEX.fullmatch(cleaned):
            raise ValueError("Kode unit hanya boleh berisi huruf, angka, '-', atau '_' (2–24 karakter).")
        return cleaned

    @field_validator("name", "faculty")
    @classmethod
    def clean_names(cls, value: str) -> str:
        return _clean_required_text(value, "Nama unit/fakultas")


class UnitUpdateRequest(BaseModel):
    """Payload pembaruan Program Studi / Unit Akademik."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=2, max_length=120)
    faculty: str | None = Field(default=None, min_length=2, max_length=120)
    is_active: bool | None = Field(default=None)

    @field_validator("name", "faculty")
    @classmethod
    def clean_optional_names(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _clean_required_text(value, "Nama unit/fakultas")


class PeriodCreateRequest(BaseModel):
    """Payload pembuatan Periode Akademik baru."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(..., min_length=2, max_length=24)
    name: str = Field(..., min_length=2, max_length=120)
    start_date: date | None = Field(default=None)
    end_date: date | None = Field(default=None)
    is_active: bool = Field(default=False)

    @field_validator("code")
    @classmethod
    def validate_code(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not CODE_REGEX.fullmatch(cleaned):
            raise ValueError("Kode periode hanya boleh berisi huruf, angka, '-', atau '_' (2–24 karakter).")
        return cleaned

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        return _clean_required_text(value, "Nama periode")

    @model_validator(mode="after")
    def validate_dates(self) -> "PeriodCreateRequest":
        if self.start_date and self.end_date and self.end_date < self.start_date:
            raise ValueError("Tanggal selesai periode tidak boleh mendahului tanggal mulai.")
        return self


class PeriodUpdateRequest(BaseModel):
    """Payload pembaruan Periode Akademik."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=2, max_length=120)
    start_date: date | None = Field(default=None)
    end_date: date | None = Field(default=None)
    is_active: bool | None = Field(default=None)

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _clean_required_text(value, "Nama periode")


class StaffCreateRequest(BaseModel):
    """Payload pembuatan akun khusus role staff oleh manager_admin (tanpa kolom role)."""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(..., min_length=3, max_length=64)
    full_name: str = Field(..., min_length=2, max_length=120)
    unit_id: int = Field(..., ge=1)
    temporary_password: str | None = Field(default=None, min_length=8, max_length=128)

    @field_validator("username")
    @classmethod
    def validate_username(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not USERNAME_REGEX.fullmatch(cleaned):
            raise ValueError("Username hanya boleh berisi huruf, angka, titik, '-' atau '_' (3–64 karakter).")
        return cleaned

    @field_validator("full_name")
    @classmethod
    def clean_full_name(cls, value: str) -> str:
        return _clean_required_text(value, "Nama lengkap")

    @field_validator("temporary_password")
    @classmethod
    def validate_temp_pwd(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_password_strength(value)


class StaffUpdateRequest(BaseModel):
    """Payload pembaruan akun staff oleh manager_admin (tidak dapat mengubah role)."""

    model_config = ConfigDict(extra="forbid")

    full_name: str | None = Field(default=None, min_length=2, max_length=120)
    unit_id: int | None = Field(default=None, ge=1)
    is_active: bool | None = Field(default=None)

    @field_validator("full_name")
    @classmethod
    def clean_full_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _clean_required_text(value, "Nama lengkap")


class AdminUserCreateRequest(BaseModel):
    """Payload pembuatan akun lintas semua role oleh system_admin."""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(..., min_length=3, max_length=64)
    full_name: str = Field(..., min_length=2, max_length=120)
    role: Literal["staff", "manager_admin", "system_admin"]
    unit_id: int | None = Field(default=None, ge=1)
    temporary_password: str | None = Field(default=None, min_length=8, max_length=128)

    @field_validator("username")
    @classmethod
    def validate_username(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not USERNAME_REGEX.fullmatch(cleaned):
            raise ValueError("Username hanya boleh berisi huruf, angka, titik, '-' atau '_' (3–64 karakter).")
        return cleaned

    @field_validator("full_name")
    @classmethod
    def clean_full_name(cls, value: str) -> str:
        return _clean_required_text(value, "Nama lengkap")

    @field_validator("temporary_password")
    @classmethod
    def validate_temp_pwd(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_password_strength(value)


class AdminUserUpdateRequest(BaseModel):
    """Payload pembaruan akun pengguna termasuk perubahan role oleh system_admin."""

    model_config = ConfigDict(extra="forbid")

    full_name: str | None = Field(default=None, min_length=2, max_length=120)
    role: Literal["staff", "manager_admin", "system_admin"] | None = Field(default=None)
    unit_id: int | None = Field(default=None, ge=1)
    is_active: bool | None = Field(default=None)

    @field_validator("full_name")
    @classmethod
    def clean_full_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _clean_required_text(value, "Nama lengkap")


class PasswordResetActionRequest(BaseModel):
    """Payload pemrosesan tiket lupa password oleh admin berwenang."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["APPROVE", "REJECT"]
    handled_note: str | None = Field(default=None, max_length=500)

    @field_validator("handled_note")
    @classmethod
    def clean_note(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class BrandingUpdateRequest(BaseModel):
    """Payload pengaturan identitas dan logo portal pada tabel site_settings."""

    model_config = ConfigDict(extra="forbid")

    app_name: str = Field(..., min_length=2, max_length=80)
    institution_name: str = Field(..., min_length=2, max_length=120)
    login_tagline: str = Field(..., min_length=4, max_length=400)
    primary_color: str = Field(..., max_length=16)
    logo_data_uri: str | None = Field(default=None)
    remove_logo: bool = Field(default=False)

    @field_validator("app_name", "institution_name", "login_tagline")
    @classmethod
    def clean_texts(cls, value: str) -> str:
        return _clean_required_text(value, "Teks identitas portal")

    @field_validator("primary_color")
    @classmethod
    def validate_hex_color(cls, value: str) -> str:
        cleaned = value.strip()
        if not HEX_COLOR_REGEX.fullmatch(cleaned):
            raise ValueError("Warna aksen primer wajib berformat hex #RRGGBB (contoh: #15803D).")
        return cleaned.upper()

    @field_validator("logo_data_uri")
    @classmethod
    def validate_logo_uri(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        match = DATA_URI_LOGO_REGEX.fullmatch(cleaned)
        if not match:
            raise ValueError(
                "Logo wajib berupa Data URI base64 valid berformat PNG, WebP, atau SVG."
            )
        mime_type, b64_payload = match.group(1), re.sub(r"\s+", "", match.group(2))
        try:
            decoded = base64.b64decode(b64_payload, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("Encoding base64 logo tidak valid.") from exc

        if not decoded:
            raise ValueError("Berkas logo tidak boleh kosong.")
        if len(decoded) > MAX_LOGO_BYTES:
            raise ValueError("Ukuran logo melebihi batas maksimum 500 KB.")

        if mime_type == "image/svg+xml":
            try:
                svg_text = decoded.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError("Berkas SVG wajib menggunakan encoding UTF-8.") from exc
            if SVG_UNSAFE_REGEX.search(svg_text):
                raise ValueError("Berkas SVG ditolak karena mengandung elemen atau skrip berbahaya.")

        return f"data:{mime_type};base64,{b64_payload}"
