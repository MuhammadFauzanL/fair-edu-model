"""Router administrasi sistem (system_admin) dan pengaturan branding publik."""

from __future__ import annotations

import sys
from datetime import date, datetime, time as dt_time, timezone
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy import func, text
from sqlmodel import Session, select

from backend.config import ROLES, is_using_dev_jwt_secret
from backend.database import get_session
from backend.deps import get_service, require_roles
from backend.models import (
    AcademicPeriod,
    AcademicUnit,
    ActivityLog,
    Assessment,
    AssessmentRevision,
    AuditLog,
    CaseFollowup,
    CorrectionRequest,
    HistoricalStudent,
    PasswordResetRequest,
    SiteSetting,
    User,
    utc_now,
)
from backend.reports import export_activity_logs_csv
from backend.schemas import (
    AdminUserCreateRequest,
    AdminUserUpdateRequest,
    BrandingUpdateRequest,
    PasswordResetActionRequest,
)
from backend.security import (
    generate_temporary_password,
    get_client_ip,
    hash_password,
)
from backend.service import (
    ROLE_MATRIX_DEFINITION,
    log_activity,
    serialize_activity_log,
    serialize_branding,
    serialize_password_reset,
    serialize_user,
)

router = APIRouter(prefix="/api/v1", tags=["Administrasi Sistem & Branding"])

_sysadmin_dep = require_roles("system_admin")


def _load_maps(session: Session) -> tuple[dict[int, AcademicUnit], dict[int, User]]:
    units = {u.id: u for u in session.exec(select(AcademicUnit)).all() if u.id is not None}
    users = {u.id: u for u in session.exec(select(User)).all() if u.id is not None}
    return units, users


@router.get("/settings/branding")
def get_public_branding(session: Session = Depends(get_session)) -> dict[str, Any]:
    """Mengambil identitas visual dan logo portal (publik untuk halaman login & sidebar)."""
    site = session.get(SiteSetting, 1)
    if site is None:
        return {
            "app_name": "FairEdu Auditor",
            "institution_name": "Portal Pendampingan Akademik",
            "login_tagline": "Platform pemantauan mahasiswa Semester 1 untuk membantu dosen wali mengenali kendala akademik dan mengatur jadwal pendampingan.",
            "primary_color": "#15803D",
            "logo_data_uri": None,
            "updated_at": utc_now().isoformat(),
        }
    return serialize_branding(site)


@router.put("/admin/settings/branding")
def update_branding(
    payload: BrandingUpdateRequest,
    request: Request,
    current_user: User = Depends(_sysadmin_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Memperbarui identitas portal, warna aksen, dan logo Base64 persisten di database."""
    site = session.get(SiteSetting, 1)
    if site is None:
        site = SiteSetting(id=1)

    site.app_name = payload.app_name
    site.institution_name = payload.institution_name
    site.login_tagline = payload.login_tagline
    site.primary_color = payload.primary_color
    if payload.remove_logo:
        site.logo_data_uri = None
    elif payload.logo_data_uri is not None:
        site.logo_data_uri = payload.logo_data_uri
    site.updated_by_user_id = current_user.id
    site.updated_at = utc_now()
    session.add(site)

    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="BRANDING_UPDATED",
        target_type="site_settings",
        target_id="1",
        metadata={
            "app_name": site.app_name,
            "institution_name": site.institution_name,
            "primary_color": site.primary_color,
            "has_logo": bool(site.logo_data_uri),
        },
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(site)
    return serialize_branding(site)


@router.get("/admin/users")
def list_all_users(
    role: str | None = Query(default=None),
    unit_id: int | None = Query(default=None, ge=1),
    is_active: bool | None = Query(default=None),
    _current_user: User = Depends(_sysadmin_dep),
    session: Session = Depends(get_session),
) -> list[dict[str, Any]]:
    """Mengambil seluruh daftar pengguna lintas 3 role dengan filter opsional."""
    stmt = select(User)
    if role:
        stmt = stmt.where(User.role == role)
    if unit_id is not None:
        stmt = stmt.where(User.unit_id == unit_id)
    if is_active is not None:
        stmt = stmt.where(User.is_active == is_active)
    rows = session.exec(stmt.order_by(User.id.asc())).all()
    unit_map, _ = _load_maps(session)
    return [serialize_user(r, unit_map=unit_map) for r in rows]


@router.post("/admin/users", status_code=status.HTTP_201_CREATED)
def create_admin_user(
    payload: AdminUserCreateRequest,
    request: Request,
    current_user: User = Depends(_sysadmin_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Membuat akun baru untuk role apa pun (staff, manager_admin, system_admin)."""
    existing = session.exec(select(User).where(User.username == payload.username)).first()
    if existing is not None:
        raise HTTPException(status_code=409, detail="Username sudah terdaftar.")

    if payload.unit_id is not None:
        unit = session.get(AcademicUnit, payload.unit_id)
        if unit is None:
            raise HTTPException(status_code=422, detail="Program Studi / Unit tidak ditemukan.")

    temp_pwd = payload.temporary_password or generate_temporary_password()
    user = User(
        username=payload.username,
        full_name=payload.full_name,
        password_hash=hash_password(temp_pwd),
        role=payload.role,
        unit_id=payload.unit_id,
        is_active=True,
        must_change_password=True,
        created_by_user_id=current_user.id,
    )
    session.add(user)
    session.flush()
    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="ADMIN_USER_CREATED",
        target_type="user",
        target_id=user.username,
        metadata={"role": user.role, "unit_id": user.unit_id},
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(user)
    unit_map, _ = _load_maps(session)
    return {
        "user": serialize_user(user, unit_map=unit_map),
        "temporary_password": temp_pwd,
    }


@router.patch("/admin/users/{user_id}")
def update_admin_user(
    user_id: int,
    payload: AdminUserUpdateRequest,
    request: Request,
    current_user: User = Depends(_sysadmin_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Memperbarui profil, role, unit, atau status aktif pengguna dengan pengaman anti self-lockout."""
    target = session.get(User, user_id)
    if target is None:
        raise HTTPException(status_code=404, detail="Pengguna tidak ditemukan.")

    new_role = payload.role if payload.role is not None else target.role
    new_active = payload.is_active if payload.is_active is not None else target.is_active

    # Pengaman anti self-lockout untuk Admin Sistem aktif terakhir
    if (
        target.id == current_user.id
        and target.role == "system_admin"
        and target.is_active
        and (new_role != "system_admin" or not new_active)
    ):
        other_active_sysadmins = int(
            session.exec(
                select(func.count())
                .select_from(User)
                .where(
                    User.role == "system_admin",
                    User.is_active == True,  # noqa: E712
                    User.id != target.id,
                )
            ).one()
        )
        if other_active_sysadmins == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "Tidak dapat menonaktifkan atau menurunkan role satu-satunya Admin Sistem aktif "
                    "(perlindungan anti self-lockout)."
                ),
            )

    if payload.unit_id is not None:
        unit = session.get(AcademicUnit, payload.unit_id)
        if unit is None:
            raise HTTPException(status_code=422, detail="Program Studi / Unit tidak ditemukan.")
        target.unit_id = payload.unit_id

    role_or_active_changed = (new_role != target.role) or (new_active != target.is_active)
    if payload.full_name is not None:
        target.full_name = payload.full_name
    target.role = new_role
    target.is_active = new_active
    if role_or_active_changed:
        target.token_version += 1
    target.updated_at = utc_now()
    session.add(target)

    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="ADMIN_USER_UPDATED",
        target_type="user",
        target_id=target.username,
        metadata=payload.model_dump(exclude_none=True),
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(target)
    unit_map, _ = _load_maps(session)
    return serialize_user(target, unit_map=unit_map)


@router.post("/admin/users/{user_id}/reset-password")
def admin_reset_user_password(
    user_id: int,
    request: Request,
    current_user: User = Depends(_sysadmin_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Menerbitkan kata sandi sementara 1x pakai untuk pengguna level apa pun."""
    target = session.get(User, user_id)
    if target is None:
        raise HTTPException(status_code=404, detail="Pengguna tidak ditemukan.")

    temp_pwd = generate_temporary_password()
    target.password_hash = hash_password(temp_pwd)
    target.must_change_password = True
    target.token_version += 1
    target.updated_at = utc_now()
    session.add(target)

    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="ADMIN_PASSWORD_RESET",
        target_type="user",
        target_id=target.username,
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(target)
    unit_map, _ = _load_maps(session)
    return {
        "user": serialize_user(target, unit_map=unit_map),
        "temporary_password": temp_pwd,
    }


@router.post("/admin/users/{user_id}/revoke-sessions")
def revoke_user_sessions(
    user_id: int,
    request: Request,
    current_user: User = Depends(_sysadmin_dep),
    session: Session = Depends(get_session),
) -> dict[str, str]:
    """Memaksa logout seluruh sesi aktif pengguna dengan menaikkan token_version."""
    target = session.get(User, user_id)
    if target is None:
        raise HTTPException(status_code=404, detail="Pengguna tidak ditemukan.")

    target.token_version += 1
    target.updated_at = utc_now()
    session.add(target)

    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="SESSIONS_REVOKED",
        target_type="user",
        target_id=target.username,
        ip_address=get_client_ip(request),
    )
    session.commit()
    return {"message": f"Seluruh sesi aktif pengguna '{target.username}' telah dihentikan."}


@router.get("/admin/password-resets")
def list_all_password_resets(
    status_filter: str | None = Query(default=None, alias="status"),
    _current_user: User = Depends(_sysadmin_dep),
    session: Session = Depends(get_session),
) -> list[dict[str, Any]]:
    """Mengambil seluruh antrean tiket lupa password lintas semua role."""
    stmt = select(PasswordResetRequest)
    if status_filter:
        stmt = stmt.where(PasswordResetRequest.status == status_filter)
    rows = session.exec(stmt.order_by(PasswordResetRequest.id.desc())).all()
    unit_map, user_map = _load_maps(session)
    return [serialize_password_reset(r, user_map=user_map, unit_map=unit_map) for r in rows]


@router.patch("/admin/password-resets/{ticket_id}")
def admin_handle_password_reset(
    ticket_id: int,
    payload: PasswordResetActionRequest,
    request: Request,
    current_user: User = Depends(_sysadmin_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Memproses tiket lupa password untuk level pengguna mana pun."""
    ticket = session.get(PasswordResetRequest, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Tiket lupa password tidak ditemukan.")
    target_user = session.get(User, ticket.user_id)
    if target_user is None:
        raise HTTPException(status_code=404, detail="Pengguna terkait tiket tidak ditemukan.")
    if ticket.status != "PENDING":
        raise HTTPException(status_code=409, detail="Tiket ini sudah diproses sebelumnya.")

    temp_pwd: str | None = None
    if payload.action == "APPROVE":
        temp_pwd = generate_temporary_password()
        target_user.password_hash = hash_password(temp_pwd)
        target_user.must_change_password = True
        target_user.token_version += 1
        target_user.updated_at = utc_now()
        session.add(target_user)
        ticket.status = "COMPLETED"
    else:
        ticket.status = "REJECTED"

    ticket.handled_by_user_id = current_user.id
    ticket.handled_note = payload.handled_note
    ticket.handled_at = utc_now()
    session.add(ticket)

    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action=f"ADMIN_PASSWORD_RESET_{ticket.status}",
        target_type="password_reset_request",
        target_id=str(ticket.id),
        metadata={"target_username": target_user.username},
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(ticket)
    unit_map, user_map = _load_maps(session)
    resp: dict[str, Any] = {
        "ticket": serialize_password_reset(ticket, user_map=user_map, unit_map=unit_map),
    }
    if temp_pwd is not None:
        resp["temporary_password"] = temp_pwd
    return resp


@router.get("/admin/roles")
def get_role_matrix(
    _current_user: User = Depends(_sysadmin_dep),
    session: Session = Depends(get_session),
) -> list[dict[str, Any]]:
    """Mengembalikan matriks hak akses baku 3 role beserta jumlah pengguna aktif."""
    counts_by_role: dict[str, int] = {r: 0 for r in ROLES}
    rows = session.exec(
        select(User.role, func.count())
        .where(User.is_active == True)  # noqa: E712
        .group_by(User.role)
    ).all()
    for role_name, cnt in rows:
        counts_by_role[str(role_name)] = int(cnt)

    return [
        {**item, "active_user_count": counts_by_role.get(item["role"], 0)}
        for item in ROLE_MATRIX_DEFINITION
    ]


@router.get("/admin/activity-logs")
def list_activity_logs(
    actor_user_id: int | None = Query(default=None, ge=1),
    actor_role: str | None = Query(default=None),
    action: str | None = Query(default=None),
    target_type: str | None = Query(default=None),
    date_from: date | None = Query(default=None),
    date_to: date | None = Query(default=None),
    export_format: Literal["json", "csv"] = Query(default="json", alias="format"),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    _current_user: User = Depends(_sysadmin_dep),
    session: Session = Depends(get_session),
) -> Any:
    """Mengambil jejak aktivitas sistem (append-only) terfilter atau ekspor ke CSV."""
    stmt = select(ActivityLog)
    count_stmt = select(func.count()).select_from(ActivityLog)

    if actor_user_id is not None:
        stmt = stmt.where(ActivityLog.actor_user_id == actor_user_id)
        count_stmt = count_stmt.where(ActivityLog.actor_user_id == actor_user_id)
    if actor_role:
        stmt = stmt.where(ActivityLog.actor_role == actor_role)
        count_stmt = count_stmt.where(ActivityLog.actor_role == actor_role)
    if action:
        stmt = stmt.where(ActivityLog.action == action)
        count_stmt = count_stmt.where(ActivityLog.action == action)
    if target_type:
        stmt = stmt.where(ActivityLog.target_type == target_type)
        count_stmt = count_stmt.where(ActivityLog.target_type == target_type)
    if date_from is not None:
        start_dt = datetime.combine(date_from, dt_time.min, tzinfo=timezone.utc)
        stmt = stmt.where(ActivityLog.created_at >= start_dt)
        count_stmt = count_stmt.where(ActivityLog.created_at >= start_dt)
    if date_to is not None:
        end_dt = datetime.combine(date_to, dt_time.max, tzinfo=timezone.utc)
        stmt = stmt.where(ActivityLog.created_at <= end_dt)
        count_stmt = count_stmt.where(ActivityLog.created_at <= end_dt)

    _, user_map = _load_maps(session)
    if export_format == "csv":
        all_rows = session.exec(stmt.order_by(ActivityLog.id.desc()).limit(5000)).all()
        csv_bytes = export_activity_logs_csv(list(all_rows), user_map=user_map)
        return Response(
            content=csv_bytes,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="log_aktivitas_sistem.csv"'},
        )

    total = int(session.exec(count_stmt).one())
    rows = session.exec(
        stmt.order_by(ActivityLog.id.desc()).offset(offset).limit(limit)
    ).all()
    return {
        "items": [serialize_activity_log(r, user_map=user_map) for r in rows],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get("/admin/system-health")
def get_system_health(
    request: Request,
    _current_user: User = Depends(_sysadmin_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Memeriksa kesehatan teknis database, integritas SHA-256 artefak ML, dan populasi tabel."""
    service = get_service(request)
    audit = service.audit_metrics

    session.connection().execute(text("SELECT 1")).fetchone()

    table_models = (
        ("academic_units", AcademicUnit),
        ("academic_periods", AcademicPeriod),
        ("users", User),
        ("password_reset_requests", PasswordResetRequest),
        ("assessments", Assessment),
        ("assessment_revisions", AssessmentRevision),
        ("correction_requests", CorrectionRequest),
        ("case_followups", CaseFollowup),
        ("site_settings", SiteSetting),
        ("audit_logs", AuditLog),
        ("activity_logs", ActivityLog),
        ("historical_students", HistoricalStudent),
    )
    table_counts = {
        name: int(session.exec(select(func.count()).select_from(model)).one())
        for name, model in table_models
    }

    return {
        "status": "healthy",
        "database_ok": True,
        "database_dialect": session.bind.dialect.name if session.bind else "unknown",
        "python_version": sys.version.split()[0],
        "active_model_name": audit["active_model_name"],
        "gate_status": audit["gate_status"],
        "is_fallback_mode": audit["is_fallback_mode"],
        "artifact_hash": audit["artifact_hash"],
        "artifact_hash_valid": service.predictor.verify_artifact_hash(),
        "using_dev_jwt_secret": is_using_dev_jwt_secret(),
        "table_counts": table_counts,
    }
