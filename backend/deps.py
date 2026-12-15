"""Dependency injection FastAPI untuk otentikasi JWT, RBAC 3 tingkat, dan isolasi kasus."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlmodel import Session

from backend.database import get_session
from backend.models import Assessment, User
from backend.security import decode_access_token

if TYPE_CHECKING:
    from backend.service import FairEduRuntimeService

_bearer_scheme = HTTPBearer(auto_error=False)


def get_service(request: Request) -> FairEduRuntimeService:
    """Mengambil instance singleton FairEduRuntimeService secara aman (termasuk inisialisasi malas serverless)."""
    service = getattr(request.app.state, "service", None)
    if service is None:
        from backend.main import ensure_runtime_initialized

        service = ensure_runtime_initialized(request.app)
    return service


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    session: Session = Depends(get_session),
) -> User:
    """Memvalidasi Bearer JWT, status aktif pengguna, dan token_version."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Otentikasi diperlukan untuk mengakses sumber daya ini.",
        )

    try:
        payload = decode_access_token(credentials.credentials)
        user_id = int(payload["sub"])
        token_version = int(payload["token_version"])
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sesi tidak valid atau telah kedaluwarsa.",
        ) from exc

    user = session.get(User, user_id)
    if user is None or not user.is_active or int(user.token_version) != token_version:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sesi telah dihentikan atau akun dinonaktifkan. Silakan masuk kembali.",
        )
    return user


def require_password_changed(current_user: User = Depends(get_current_user)) -> User:
    """Memblokir akses operasional apabila pengguna masih memakai kata sandi sementara."""
    if current_user.must_change_password:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "MUST_CHANGE_PASSWORD",
                "message": "Anda wajib mengganti kata sandi sementara sebelum mengakses sistem.",
            },
        )
    return current_user


def require_roles(*allowed_roles: str) -> Callable[..., User]:
    """Memastikan pengguna terautentikasi memiliki salah satu role yang diizinkan."""

    def _dependency(current_user: User = Depends(require_password_changed)) -> User:
        if current_user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Anda tidak memiliki hak akses untuk melakukan tindakan ini.",
            )
        return current_user

    return _dependency


def assert_assessment_access(user: User, assessment: Assessment) -> None:
    """Menegakkan isolasi data tingkat baris untuk role staff dan memblokir kasus terarsip."""
    if user.role == "staff":
        if assessment.assigned_to_user_id != user.id or assessment.is_archived:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Anda tidak berwenang mengakses kasus milik dosen wali lain atau kasus terarsip.",
            )
