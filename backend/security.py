"""Utilitas keamanan otentikasi: Argon2id password hashing, JWT Bearer, dan rate limiter."""

from __future__ import annotations

import re
import secrets
import string
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import Request

from backend.config import JWT_ALGORITHM, get_jwt_expire_minutes, get_jwt_secret_key

if TYPE_CHECKING:
    from backend.models import User

_PASSWORD_HASHER = PasswordHasher(time_cost=2, memory_cost=65536, parallelism=2)
_DUMMY_PASSWORD_HASH: str = _PASSWORD_HASHER.hash("DummyTimingProtection99!")

_HAS_LETTER_RE = re.compile(r"[A-Za-z]")
_HAS_DIGIT_RE = re.compile(r"[0-9]")


def hash_password(plain: str) -> str:
    """Menghasilkan hash Argon2id dari kata sandi teks biasa."""
    return _PASSWORD_HASHER.hash(plain)


def verify_password(plain: str, hashed: str) -> bool:
    """Memverifikasi kecocokan kata sandi terhadap hash Argon2id."""
    try:
        return bool(_PASSWORD_HASHER.verify(hashed, plain))
    except (VerifyMismatchError, InvalidHashError, ValueError):
        return False


def verify_dummy_password(plain: str) -> None:
    """Menjalankan verifikasi dummy untuk menjaga waktu respons konstan saat username tidak ada."""
    verify_password(plain, _DUMMY_PASSWORD_HASH)


def validate_password_strength(password: str) -> str:
    """Memvalidasi kekuatan sandi baru (minimal 8 karakter, kombinasi huruf dan angka)."""
    if len(password) < 8:
        raise ValueError("Kata sandi wajib terdiri dari minimal 8 karakter.")
    if not _HAS_LETTER_RE.search(password) or not _HAS_DIGIT_RE.search(password):
        raise ValueError("Kata sandi wajib mengandung kombinasi huruf dan angka.")
    return password


def generate_temporary_password(length: int = 12) -> str:
    """Menghasilkan kata sandi sementara acak yang aman secara kriptografis."""
    effective_len = max(12, length)
    upper = string.ascii_uppercase
    lower = string.ascii_lowercase
    digits = string.digits
    symbols = "!@#$%&*?"
    pool = upper + lower + digits + symbols

    chars = [
        secrets.choice(upper),
        secrets.choice(lower),
        secrets.choice(digits),
        secrets.choice(symbols),
    ]
    chars.extend(secrets.choice(pool) for _ in range(effective_len - len(chars)))
    secrets.SystemRandom().shuffle(chars)
    return "".join(chars)


def create_access_token(user: User) -> tuple[str, int]:
    """Membuat token JWT HS256 berisi identitas peran dan token_version pengguna."""
    if user.id is None:
        raise ValueError("User ID wajib tersedia sebelum membuat token JWT.")
    expire_minutes = get_jwt_expire_minutes()
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(minutes=expire_minutes)
    payload: dict[str, Any] = {
        "sub": str(user.id),
        "username": user.username,
        "role": user.role,
        "unit_id": user.unit_id,
        "token_version": int(user.token_version),
        "must_change_password": bool(user.must_change_password),
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    token = jwt.encode(payload, get_jwt_secret_key(), algorithm=JWT_ALGORITHM)
    return str(token), expire_minutes * 60


def decode_access_token(token: str) -> dict[str, Any]:
    """Mendekode dan memvalidasi signature serta masa berlaku token JWT."""
    try:
        payload = jwt.decode(token, get_jwt_secret_key(), algorithms=[JWT_ALGORITHM])
    except jwt.PyJWTError as exc:
        raise ValueError("Token sesi tidak valid atau telah kedaluwarsa.") from exc
    if "sub" not in payload or "token_version" not in payload:
        raise ValueError("Klaim token sesi tidak lengkap.")
    return dict(payload)


class SlidingWindowRateLimiter:
    """Rate limiter thread-safe di memori dengan algoritma sliding window."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def check_and_record(self, key: str, max_attempts: int, window_sec: int) -> bool:
        """Mengembalikan True jika permintaan diizinkan dan mencatat timestamp; False jika melebihi batas."""
        now = time.monotonic()
        cutoff = now - float(window_sec)
        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= max_attempts:
                return False
            bucket.append(now)
            return True

    def reset(self) -> None:
        """Mengosongkan seluruh pencatatan bucket (berguna pada setup fixture pengujian)."""
        with self._lock:
            self._buckets.clear()


login_rate_limiter = SlidingWindowRateLimiter()
forgot_rate_limiter = SlidingWindowRateLimiter()


def get_client_ip(request: Request) -> str:
    """Mengambil alamat IP klien secara aman dengan dukungan reverse proxy."""
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        first_ip = forwarded.split(",")[0].strip()
        if first_ip:
            return first_ip[:64]
    if request.client and request.client.host:
        return str(request.client.host)[:64]
    return "unknown"
