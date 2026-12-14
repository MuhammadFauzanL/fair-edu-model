"""Skema validasi Pydantic request body untuk API FairEdu Auditor."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ml.config import FEATURE_SCHEMA_PATH

CASE_CODE_REGEX = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def _load_example_features() -> dict[str, int | float]:
    """Memuat contoh nilai bawaan 10 fitur dari feature_schema.json untuk Swagger /docs."""
    if FEATURE_SCHEMA_PATH.exists():
        schema = json.loads(FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))
        return {item["column_name"]: item["default_value"] for item in schema}
    return {}


class AssessRequest(BaseModel):
    """Payload permintaan asesmen risiko mahasiswa (tanpa PII maupun atribut Gender)."""

    model_config = ConfigDict(extra="forbid")

    case_code: str | None = Field(
        default=None,
        max_length=40,
        description="Kode kasus anonim (huruf, angka, '-' atau '_'). Kosongkan untuk kode otomatis.",
    )
    features: dict[str, Any] = Field(
        ...,
        description="Objek JSON berisi tepat 10 fitur Semester 1 sesuai artifacts/feature_schema.json.",
        json_schema_extra={"example": _load_example_features()},
    )
    top_k_shap: int = Field(
        default=4,
        ge=1,
        le=10,
        description="Jumlah faktor kontribusi SHAP teratas yang dikembalikan (1..10).",
    )

    @field_validator("case_code")
    @classmethod
    def validate_case_code(cls, value: str | None) -> str | None:
        """Menormalisasi kode kasus dan menolak karakter selain alfanumerik, '-', '_'."""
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


class DecisionUpdateRequest(BaseModel):
    """Payload pembaruan keputusan verifikasi manual (Human-in-the-Loop)."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal[
        "PERLU_PENDAMPINGAN",
        "PERLU_EVALUASI_LANJUT",
        "TIDAK_PERLU_PENDAMPINGAN",
    ]
    note: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Alasan tertulis keputusan dosen wali / operator.",
    )

    @field_validator("note")
    @classmethod
    def validate_non_empty_note(cls, value: str) -> str:
        """Memastikan catatan keputusan tidak kosong setelah pemangkasan spasi."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Alasan keputusan tidak boleh kosong atau hanya berisi spasi.")
        return cleaned
