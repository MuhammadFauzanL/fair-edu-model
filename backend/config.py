"""Konfigurasi terpusat dan environment variables untuk Backend FairEdu Auditor v2.0."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH: Path = BASE_DIR / "fairedu.db"

DEV_JWT_FALLBACK: str = "dev-fairedu-change-me-in-production-32bytes!"
JWT_ALGORITHM: str = "HS256"

ROLES: tuple[str, ...] = ("staff", "manager_admin", "system_admin")

HUMAN_DECISIONS: tuple[str, ...] = (
    "MENUNGGU_PENINJAUAN",
    "PERLU_PENDAMPINGAN",
    "PERLU_EVALUASI_LANJUT",
    "TIDAK_PERLU_PENDAMPINGAN",
)

WORKFLOW_STATUSES: tuple[str, ...] = (
    "MENUNGGU_PENINJAUAN",
    "DALAM_PENDAMPINGAN",
    "ESKALASI",
    "SELESAI",
)

FOLLOWUP_ACTION_TYPES: tuple[str, ...] = (
    "KONSELING_AKADEMIK",
    "RUJUKAN_BEASISWA",
    "HUBUNGI_WALI",
    "CATATAN_EVALUASI",
)

EDIT_TYPES: tuple[str, ...] = (
    "INPUT_CORRECTION",
    "DECISION_OVERRIDE",
    "REASSIGNMENT",
    "ARCHIVE_TOGGLE",
)

MAX_LOGO_BYTES: int = 500 * 1024
MAX_BATCH_CSV_ROWS: int = 500


def normalize_database_url(url: str) -> str:
    """Menormalisasi skema URL PostgreSQL agar selalu menggunakan driver psycopg v3."""
    cleaned = url.strip()
    if cleaned.startswith("postgres://"):
        return "postgresql+psycopg://" + cleaned[len("postgres://") :]
    if cleaned.startswith("postgresql+psycopg2://"):
        return "postgresql+psycopg://" + cleaned[len("postgresql+psycopg2://") :]
    if cleaned.startswith("postgresql://"):
        return "postgresql+psycopg://" + cleaned[len("postgresql://") :]
    return cleaned


def get_database_url() -> str:
    """Mengambil URL database persisten dari environment atau SQLite lokal sebagai fallback."""
    raw = os.getenv("DATABASE_URL") or os.getenv("FAIREDU_DB_URL") or f"sqlite:///{DEFAULT_DB_PATH}"
    return normalize_database_url(raw)


def get_jwt_secret_key() -> str:
    """Mengambil secret key JWT dari environment atau fallback pengembangan lokal."""
    return os.getenv("JWT_SECRET_KEY", DEV_JWT_FALLBACK)


def is_using_dev_jwt_secret() -> bool:
    """Memeriksa apakah secret JWT masih menggunakan nilai fallback pengembangan."""
    return get_jwt_secret_key() == DEV_JWT_FALLBACK


def get_jwt_expire_minutes() -> int:
    """Mengambil masa berlaku token JWT dalam menit."""
    return int(os.getenv("JWT_EXPIRE_MINUTES", "480"))


def get_cors_origins() -> list[str]:
    """Mengurai daftar origin CORS yang diizinkan dari environment variable."""
    raw = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
    )
    return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]


def get_rate_limit_login_max() -> int:
    """Batas maksimum percobaan login per jendela waktu."""
    return int(os.getenv("FAIREDU_RATE_LIMIT_LOGIN_MAX", "10"))


def get_rate_limit_forgot_max() -> int:
    """Batas maksimum permintaan lupa password per jendela waktu."""
    return int(os.getenv("FAIREDU_RATE_LIMIT_FORGOT_MAX", "5"))


def get_rate_limit_window_sec() -> int:
    """Durasi jendela rate limiting dalam detik."""
    return int(os.getenv("FAIREDU_RATE_LIMIT_WINDOW_SEC", "60"))
