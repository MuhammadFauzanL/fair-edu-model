"""Router autentikasi JWT, lupa password berbasis tiket, dan manajemen profil mandiri."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlmodel import Session, select

from backend.config import (
    get_rate_limit_forgot_max,
    get_rate_limit_login_max,
    get_rate_limit_window_sec,
)
from backend.database import get_session
from backend.deps import get_current_user, require_password_changed
from backend.models import (
    AcademicUnit,
    ActivityLog,
    PasswordResetRequest,
    User,
    utc_now,
)
from backend.schemas import (
    ChangePasswordRequest,
    ForgotPasswordRequest,
    LoginRequest,
    ProfileUpdateRequest,
)
from backend.security import (
    create_access_token,
    forgot_rate_limiter,
    get_client_ip,
    hash_password,
    login_rate_limiter,
    verify_dummy_password,
    verify_password,
)
from backend.service import log_activity, serialize_activity_log, serialize_user

router = APIRouter(prefix="/api/v1", tags=["Autentikasi & Profil"])


def _load_unit_map(session: Session) -> dict[int, AcademicUnit]:
    return {u.id: u for u in session.exec(select(AcademicUnit)).all() if u.id is not None}


@router.post("/auth/login")
def login(
    payload: LoginRequest,
    request: Request,
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Memverifikasi kredensial dan menerbitkan JWT Bearer Token dengan rate limiting."""
    ip = get_client_ip(request)
    username = payload.username.strip().lower()
    rate_key = f"login:{ip}:{username}"
    if not login_rate_limiter.check_and_record(
        rate_key,
        get_rate_limit_login_max(),
        get_rate_limit_window_sec(),
    ):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Terlalu banyak percobaan masuk. Silakan tunggu beberapa saat sebelum mencoba lagi.",
        )

    user = session.exec(select(User).where(User.username == username)).first()
    if user is None:
        verify_dummy_password(payload.password)
        log_activity(
            session,
            actor_user_id=None,
            actor_role="anonymous",
            action="LOGIN_FAILED",
            target_type="user",
            target_id=username,
            metadata={"reason": "invalid_credentials"},
            ip_address=ip,
        )
        session.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Username atau kata sandi tidak valid.",
        )

    pwd_ok = verify_password(payload.password, user.password_hash)
    if not pwd_ok or not user.is_active:
        log_activity(
            session,
            actor_user_id=user.id,
            actor_role=user.role,
            action="LOGIN_FAILED",
            target_type="user",
            target_id=user.username,
            metadata={"reason": "inactive" if not user.is_active else "invalid_credentials"},
            ip_address=ip,
        )
        session.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Username atau kata sandi tidak valid.",
        )

    user.last_login_at = utc_now()
    user.updated_at = utc_now()
    session.add(user)
    token, expires_in = create_access_token(user)
    log_activity(
        session,
        actor_user_id=user.id,
        actor_role=user.role,
        action="LOGIN_SUCCESS",
        target_type="user",
        target_id=user.username,
        metadata={"must_change_password": user.must_change_password},
        ip_address=ip,
    )
    session.commit()
    session.refresh(user)

    unit_map = _load_unit_map(session)
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": expires_in,
        "must_change_password": bool(user.must_change_password),
        "user": serialize_user(user, unit_map=unit_map),
    }


@router.post("/auth/forgot-password")
def forgot_password(
    payload: ForgotPasswordRequest,
    request: Request,
    session: Session = Depends(get_session),
) -> dict[str, str]:
    """Mengajukan tiket lupa password tanpa membocorkan keberadaan akun (anti-enumeration)."""
    ip = get_client_ip(request)
    if not forgot_rate_limiter.check_and_record(
        f"forgot:{ip}",
        get_rate_limit_forgot_max(),
        get_rate_limit_window_sec(),
    ):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Terlalu banyak permintaan reset kata sandi. Silakan coba beberapa saat lagi.",
        )

    username = payload.username.strip().lower()
    user = session.exec(select(User).where(User.username == username)).first()
    if user is not None and user.is_active and user.id is not None:
        ticket = PasswordResetRequest(
            user_id=user.id,
            note=payload.note,
            status="PENDING",
        )
        session.add(ticket)
        session.flush()
        log_activity(
            session,
            actor_user_id=user.id,
            actor_role=user.role,
            action="PASSWORD_RESET_REQUESTED",
            target_type="password_reset_request",
            target_id=str(ticket.id),
            metadata={"username": user.username},
            ip_address=ip,
        )
        session.commit()

    return {
        "message": (
            "Permintaan pengaturan ulang kata sandi telah diterima. "
            "Jika akun terdaftar dan aktif, administrator akan menerbitkan kata sandi sementara."
        )
    }


@router.post("/auth/logout")
def logout(
    request: Request,
    current_user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
) -> dict[str, str]:
    """Menghentikan sesi aktif pengguna dengan menaikkan token_version."""
    current_user.token_version += 1
    current_user.updated_at = utc_now()
    session.add(current_user)
    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="LOGOUT",
        target_type="user",
        target_id=current_user.username,
        ip_address=get_client_ip(request),
    )
    session.commit()
    return {"message": "Sesi Anda telah dihentikan secara aman."}


@router.get("/profile/me")
def get_my_profile(
    current_user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Mengambil profil pengguna yang sedang masuk (tetap dapat diakses saat must_change_password)."""
    unit_map = _load_unit_map(session)
    return serialize_user(current_user, unit_map=unit_map)


@router.patch("/profile/me")
def update_my_profile(
    payload: ProfileUpdateRequest,
    request: Request,
    current_user: User = Depends(require_password_changed),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Memperbarui nama tampilan pengguna mandiri."""
    old_name = current_user.full_name
    current_user.full_name = payload.full_name
    current_user.updated_at = utc_now()
    session.add(current_user)
    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="PROFILE_UPDATED",
        target_type="user",
        target_id=current_user.username,
        metadata={"old_name": old_name, "new_name": payload.full_name},
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(current_user)
    return serialize_user(current_user, unit_map=_load_unit_map(session))


@router.post("/profile/change-password")
def change_password(
    payload: ChangePasswordRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Mengganti kata sandi pribadi, memutus sesi lama via token_version, dan memberi token baru."""
    if not verify_password(payload.old_password, current_user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Kata sandi lama tidak sesuai.",
        )
    if payload.new_password == payload.old_password:
        raise HTTPException(
            status_code=422,
            detail="Kata sandi baru tidak boleh sama dengan kata sandi lama.",
        )

    current_user.password_hash = hash_password(payload.new_password)
    current_user.must_change_password = False
    current_user.token_version += 1
    current_user.updated_at = utc_now()
    session.add(current_user)

    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="PASSWORD_CHANGED",
        target_type="user",
        target_id=current_user.username,
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(current_user)

    new_token, expires_in = create_access_token(current_user)
    return {
        "message": "Kata sandi berhasil diperbarui. Seluruh sesi sebelumnya telah dihentikan.",
        "access_token": new_token,
        "token_type": "bearer",
        "expires_in": expires_in,
        "must_change_password": False,
        "user": serialize_user(current_user, unit_map=_load_unit_map(session)),
    }


@router.get("/profile/activity")
def get_my_activity(
    limit: int = 20,
    current_user: User = Depends(require_password_changed),
    session: Session = Depends(get_session),
) -> list[dict[str, Any]]:
    """Mengambil riwayat aktivitas pribadi pengguna yang sedang masuk."""
    safe_limit = max(1, min(limit, 100))
    rows = session.exec(
        select(ActivityLog)
        .where(ActivityLog.actor_user_id == current_user.id)
        .order_by(ActivityLog.id.desc())
        .limit(safe_limit)
    ).all()
    user_map = {current_user.id: current_user} if current_user.id is not None else {}
    return [serialize_activity_log(row, user_map=user_map) for row in rows]
