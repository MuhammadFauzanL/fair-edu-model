"""Router pengelolaan kasus, unggah massal CSV, antrean staf, dan data master."""

from __future__ import annotations

import json
import uuid
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from sqlalchemy import func
from sqlmodel import Session, select

from backend.database import get_session
from backend.deps import get_service, require_password_changed, require_roles
from backend.models import (
    AcademicPeriod,
    AcademicUnit,
    Assessment,
    AssessmentRevision,
    CorrectionRequest,
    PasswordResetRequest,
    User,
    utc_now,
)
from backend.reports import generate_batch_template_csv, parse_and_validate_batch_csv
from backend.schemas import (
    AssessmentArchiveRequest,
    AssessmentEditRequest,
    AssessmentReassignRequest,
    CorrectionRequestReview,
    PasswordResetActionRequest,
    PeriodCreateRequest,
    PeriodUpdateRequest,
    StaffCreateRequest,
    StaffUpdateRequest,
    UnitCreateRequest,
    UnitUpdateRequest,
)
from backend.security import (
    generate_temporary_password,
    get_client_ip,
    hash_password,
)
from backend.service import (
    FairEduRuntimeService,
    build_assessment_snapshot,
    log_activity,
    serialize_assessment,
    serialize_correction_request,
    serialize_password_reset,
    serialize_period,
    serialize_unit,
    serialize_user,
)
from ml.inference import PayloadValidationError

router = APIRouter(prefix="/api/v1", tags=["Pengelolaan & Data Master"])

_manage_dep = require_roles("manager_admin", "system_admin")


def _load_maps(
    session: Session,
) -> tuple[dict[int, AcademicUnit], dict[int, AcademicPeriod], dict[int, User]]:
    units = {u.id: u for u in session.exec(select(AcademicUnit)).all() if u.id is not None}
    periods = {p.id: p for p in session.exec(select(AcademicPeriod)).all() if p.id is not None}
    users = {u.id: u for u in session.exec(select(User)).all() if u.id is not None}
    return units, periods, users


def _apply_input_reinference(
    session: Session,
    service: FairEduRuntimeService,
    row: Assessment,
    new_features: dict[str, Any],
    *,
    editor: User,
    reason: str,
) -> dict[str, Any]:
    """Menjalankan prediksi ulang otomatis & mencatat revision snapshot sebelum/sesudah."""
    assert row.id is not None and editor.id is not None
    before_snap = build_assessment_snapshot(row)

    result = service.predict(
        new_features,
        top_k_shap=4,
        enforce_schema_bounds=True,
    )
    old_prediction = row.prediction

    row.input_features_json = json.dumps(result["normalized_features"], ensure_ascii=False)
    row.baseline_risk_probability = result["baseline_risk_probability"]
    row.risk_probability = result["risk_probability"]
    row.prediction = result["prediction"]
    row.risk_label = result["risk_label"]
    row.decision_threshold = result["decision_threshold"]
    row.base_value = result["base_value"]
    row.shap_values_json = json.dumps(result["shap_values"], ensure_ascii=False)
    row.top_factors_json = json.dumps(result["top_factors"], ensure_ascii=False)
    row.active_model_name = result["active_model_name"]
    row.gate_status = result["gate_status"]
    row.is_fallback_mode = result["is_fallback_mode"]
    row.requires_manual_verification = result["requires_manual_verification"]
    row.automatic_recommendation = result["automatic_recommendation"]
    row.artifact_hash = result["artifact_hash"]

    if old_prediction != row.prediction:
        row.human_decision = "MENUNGGU_PENINJAUAN"
        row.decision_note = None
        row.workflow_status = "MENUNGGU_PENINJAUAN"

    row.revision_count += 1
    row.updated_by_user_id = editor.id
    row.updated_at = utc_now()

    after_snap = build_assessment_snapshot(row)
    session.add(row)
    session.add(
        AssessmentRevision(
            assessment_id=row.id,
            revision_number=row.revision_count,
            edited_by_user_id=editor.id,
            edit_type="INPUT_CORRECTION",
            reason=reason,
            before_snapshot_json=json.dumps(before_snap, ensure_ascii=False),
            after_snapshot_json=json.dumps(after_snap, ensure_ascii=False),
        )
    )
    return result


@router.put("/manage/assessments/{case_code}")
def edit_assessment_inputs(
    case_code: str,
    payload: AssessmentEditRequest,
    request: Request,
    current_user: User = Depends(_manage_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Mengedit 10 fitur input Semester 1 (memicu re-inferensi ML otomatis & pencatatan revisi)."""
    row = session.exec(select(Assessment).where(Assessment.case_code == case_code)).first()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Kasus '{case_code}' tidak ditemukan.")

    service = get_service(request)
    try:
        result = _apply_input_reinference(
            session,
            service,
            row,
            payload.features,
            editor=current_user,
            reason=payload.reason,
        )
    except PayloadValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors) from exc

    if payload.correction_request_id is not None:
        ticket = session.get(CorrectionRequest, payload.correction_request_id)
        if ticket is not None and ticket.assessment_id == row.id and ticket.status == "PENDING":
            ticket.status = "APPROVED"
            ticket.reviewed_by_user_id = current_user.id
            ticket.review_note = payload.reason
            ticket.reviewed_at = utc_now()
            session.add(ticket)

    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="ASSESSMENT_REVISED",
        target_type="assessment",
        target_id=case_code,
        metadata={
            "revision_number": row.revision_count,
            "new_risk_probability": result["risk_probability"],
            "new_prediction": result["prediction"],
            "reason": payload.reason,
        },
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(row)
    unit_map, period_map, user_map = _load_maps(session)
    return serialize_assessment(row, unit_map=unit_map, period_map=period_map, user_map=user_map)


@router.patch("/manage/assessments/{case_code}/assign")
def reassign_assessment(
    case_code: str,
    payload: AssessmentReassignRequest,
    request: Request,
    current_user: User = Depends(_manage_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Mengalihkan kepemilikan kasus ke dosen wali lain dengan jejak revisi."""
    row = session.exec(select(Assessment).where(Assessment.case_code == case_code)).first()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Kasus '{case_code}' tidak ditemukan.")
    target_user = session.get(User, payload.assigned_to_user_id)
    if target_user is None or not target_user.is_active:
        raise HTTPException(
            status_code=422,
            detail="Pengguna tujuan pengalihan tidak ditemukan atau tidak aktif.",
        )

    assert row.id is not None and current_user.id is not None
    before_snap = build_assessment_snapshot(row)
    old_owner = row.assigned_to_user_id
    row.assigned_to_user_id = payload.assigned_to_user_id
    row.updated_by_user_id = current_user.id
    row.revision_count += 1
    row.updated_at = utc_now()
    after_snap = build_assessment_snapshot(row)

    session.add(row)
    session.add(
        AssessmentRevision(
            assessment_id=row.id,
            revision_number=row.revision_count,
            edited_by_user_id=current_user.id,
            edit_type="REASSIGNMENT",
            reason=payload.reason,
            before_snapshot_json=json.dumps(before_snap, ensure_ascii=False),
            after_snapshot_json=json.dumps(after_snap, ensure_ascii=False),
        )
    )
    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="ASSESSMENT_REASSIGNED",
        target_type="assessment",
        target_id=case_code,
        metadata={
            "from_user_id": old_owner,
            "to_user_id": payload.assigned_to_user_id,
            "reason": payload.reason,
        },
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(row)
    unit_map, period_map, user_map = _load_maps(session)
    return serialize_assessment(row, unit_map=unit_map, period_map=period_map, user_map=user_map)


@router.patch("/manage/assessments/{case_code}/archive")
def archive_or_restore_assessment(
    case_code: str,
    payload: AssessmentArchiveRequest,
    request: Request,
    current_user: User = Depends(_manage_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Mengarsipkan atau memulihkan kasus (soft-delete tanpa penghapusan permanen)."""
    row = session.exec(select(Assessment).where(Assessment.case_code == case_code)).first()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Kasus '{case_code}' tidak ditemukan.")

    assert row.id is not None and current_user.id is not None
    before_snap = build_assessment_snapshot(row)
    row.is_archived = payload.is_archived
    row.archived_reason = payload.reason if payload.is_archived else None
    row.updated_by_user_id = current_user.id
    row.revision_count += 1
    row.updated_at = utc_now()
    after_snap = build_assessment_snapshot(row)

    session.add(row)
    session.add(
        AssessmentRevision(
            assessment_id=row.id,
            revision_number=row.revision_count,
            edited_by_user_id=current_user.id,
            edit_type="ARCHIVE_TOGGLE",
            reason=payload.reason,
            before_snapshot_json=json.dumps(before_snap, ensure_ascii=False),
            after_snapshot_json=json.dumps(after_snap, ensure_ascii=False),
        )
    )
    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="ASSESSMENT_ARCHIVED" if payload.is_archived else "ASSESSMENT_RESTORED",
        target_type="assessment",
        target_id=case_code,
        metadata={"is_archived": payload.is_archived, "reason": payload.reason},
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(row)
    unit_map, period_map, user_map = _load_maps(session)
    return serialize_assessment(row, unit_map=unit_map, period_map=period_map, user_map=user_map)


@router.get("/manage/assessments/batch-template")
def download_batch_template(
    request: Request,
    _current_user: User = Depends(_manage_dep),
) -> Response:
    """Mengunduh template CSV berisi tepat 10 fitur Semester 1 dan kolom case_code opsional."""
    service = get_service(request)
    csv_text = generate_batch_template_csv(service.schema)
    return Response(
        content=csv_text.encode("utf-8-sig"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="template_penilaian_massal.csv"'},
    )


@router.post("/manage/assessments/batch-csv", status_code=status.HTTP_201_CREATED)
async def upload_batch_csv(
    request: Request,
    file: UploadFile = File(...),
    unit_id: int | None = Form(default=None),
    period_id: int | None = Form(default=None),
    assigned_to_user_id: int | None = Form(default=None),
    current_user: User = Depends(_manage_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Mengunggah berkas CSV penilaian massal anonim, menolak kolom PII/Gender."""
    service = get_service(request)
    raw_bytes = await file.read()
    try:
        parsed_rows = parse_and_validate_batch_csv(raw_bytes, service.schema)
    except PayloadValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors) from exc

    assert current_user.id is not None
    if unit_id is not None:
        unit = session.get(AcademicUnit, unit_id)
        if unit is None or not unit.is_active:
            raise HTTPException(status_code=422, detail="Unit/Prodi tidak ditemukan atau nonaktif.")
        target_unit_id = unit_id
    elif current_user.unit_id is not None:
        target_unit_id = current_user.unit_id
    else:
        first_unit = session.exec(
            select(AcademicUnit).where(AcademicUnit.is_active == True).order_by(AcademicUnit.id.asc())  # noqa: E712
        ).first()
        if first_unit is None or first_unit.id is None:
            raise HTTPException(status_code=422, detail="Belum ada Unit/Prodi aktif.")
        target_unit_id = first_unit.id

    if period_id is not None:
        period = session.get(AcademicPeriod, period_id)
        if period is None:
            raise HTTPException(status_code=422, detail="Periode akademik tidak ditemukan.")
        target_period_id = period_id
    else:
        active_period = session.exec(
            select(AcademicPeriod).where(AcademicPeriod.is_active == True)  # noqa: E712
        ).first()
        if active_period is None or active_period.id is None:
            raise HTTPException(status_code=422, detail="Belum ada Periode Akademik aktif.")
        target_period_id = active_period.id

    if assigned_to_user_id is not None:
        assignee = session.get(User, assigned_to_user_id)
        if assignee is None or not assignee.is_active:
            raise HTTPException(status_code=422, detail="Dosen wali tujuan tidak ditemukan atau nonaktif.")
        target_assignee_id = assigned_to_user_id
    else:
        target_assignee_id = current_user.id

    generated_codes: list[str] = []
    seen_in_file: set[str] = set()
    for item in parsed_rows:
        code = item["case_code"] or f"BATCH-{uuid.uuid4().hex[:10].upper()}"
        if code in seen_in_file:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Duplikasi case_code '{code}' di dalam berkas CSV.",
            )
        seen_in_file.add(code)
        generated_codes.append(code)

    existing_codes = session.exec(
        select(Assessment.case_code).where(Assessment.case_code.in_(generated_codes))
    ).all()
    if existing_codes:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Kode kasus sudah terdaftar di database: {', '.join(existing_codes[:5])}.",
        )

    created_rows: list[Assessment] = []
    high_risk_count = 0
    for code, item in zip(generated_codes, parsed_rows, strict=True):
        res = service.predict(item["features"], top_k_shap=4, enforce_schema_bounds=True)
        if res["prediction"] == 1:
            high_risk_count += 1
        created_rows.append(
            Assessment(
                case_code=code,
                unit_id=target_unit_id,
                period_id=target_period_id,
                created_by_user_id=current_user.id,
                assigned_to_user_id=target_assignee_id,
                updated_by_user_id=current_user.id,
                input_features_json=json.dumps(res["normalized_features"], ensure_ascii=False),
                baseline_risk_probability=res["baseline_risk_probability"],
                prediction=res["prediction"],
                risk_label=res["risk_label"],
                risk_probability=res["risk_probability"],
                decision_threshold=res["decision_threshold"],
                base_value=res["base_value"],
                shap_values_json=json.dumps(res["shap_values"], ensure_ascii=False),
                top_factors_json=json.dumps(res["top_factors"], ensure_ascii=False),
                active_model_name=res["active_model_name"],
                gate_status=res["gate_status"],
                is_fallback_mode=res["is_fallback_mode"],
                requires_manual_verification=res["requires_manual_verification"],
                automatic_recommendation=res["automatic_recommendation"],
                artifact_hash=res["artifact_hash"],
            )
        )

    session.add_all(created_rows)
    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="BATCH_ASSESSMENT_UPLOADED",
        target_type="assessment_batch",
        target_id=file.filename or "upload.csv",
        metadata={
            "created_count": len(created_rows),
            "high_risk_count": high_risk_count,
            "unit_id": target_unit_id,
            "period_id": target_period_id,
        },
        ip_address=get_client_ip(request),
    )
    session.commit()
    return {
        "created_count": len(created_rows),
        "high_risk_count": high_risk_count,
        "case_codes": generated_codes,
    }


@router.patch("/manage/correction-requests/{ticket_id}")
def review_correction_request(
    ticket_id: int,
    payload: CorrectionRequestReview,
    request: Request,
    current_user: User = Depends(_manage_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Menyetujui (dengan re-inferensi otomatis) atau menolak tiket koreksi data kasus."""
    ticket = session.get(CorrectionRequest, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Tiket koreksi tidak ditemukan.")
    if ticket.status != "PENDING":
        raise HTTPException(status_code=409, detail="Tiket koreksi ini sudah diproses sebelumnya.")

    assessment = session.get(Assessment, ticket.assessment_id)
    if assessment is None:
        raise HTTPException(status_code=404, detail="Kasus terkait tiket tidak ditemukan.")

    if payload.status == "APPROVED" and payload.apply_changes:
        service = get_service(request)
        current_feats = json.loads(assessment.input_features_json)
        proposed_changes = json.loads(ticket.requested_changes_json)
        merged_feats = {**current_feats, **proposed_changes}
        try:
            _apply_input_reinference(
                session,
                service,
                assessment,
                merged_feats,
                editor=current_user,
                reason=f"Tiket koreksi #{ticket.id}: {payload.review_note}",
            )
        except PayloadValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail=exc.errors,
            ) from exc

    ticket.status = payload.status
    ticket.reviewed_by_user_id = current_user.id
    ticket.review_note = payload.review_note
    ticket.reviewed_at = utc_now()
    session.add(ticket)

    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action=f"CORRECTION_REQUEST_{payload.status}",
        target_type="correction_request",
        target_id=str(ticket.id),
        metadata={"case_code": assessment.case_code, "review_note": payload.review_note},
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(ticket)
    _, _, user_map = _load_maps(session)
    assert assessment.id is not None
    return serialize_correction_request(
        ticket,
        assessment_map={assessment.id: assessment},
        user_map=user_map,
    )


@router.get("/manage/staff")
def list_staff_users(
    current_user: User = Depends(_manage_dep),
    session: Session = Depends(get_session),
) -> list[dict[str, Any]]:
    """Mengambil daftar akun khusus role staff untuk dikelola manager_admin."""
    del current_user
    unit_map, _, _ = _load_maps(session)
    rows = session.exec(
        select(User).where(User.role == "staff").order_by(User.id.asc())
    ).all()
    return [serialize_user(r, unit_map=unit_map) for r in rows]


@router.post("/manage/staff", status_code=status.HTTP_201_CREATED)
def create_staff_user(
    payload: StaffCreateRequest,
    request: Request,
    current_user: User = Depends(_manage_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Membuat akun baru khusus role staff (dilarang membuat role manager_admin/system_admin)."""
    existing = session.exec(select(User).where(User.username == payload.username)).first()
    if existing is not None:
        raise HTTPException(status_code=409, detail="Username sudah digunakan.")
    unit = session.get(AcademicUnit, payload.unit_id)
    if unit is None or not unit.is_active:
        raise HTTPException(status_code=422, detail="Unit/Prodi tidak ditemukan atau nonaktif.")

    temp_pwd = payload.temporary_password or generate_temporary_password()
    user = User(
        username=payload.username,
        full_name=payload.full_name,
        password_hash=hash_password(temp_pwd),
        role="staff",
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
        action="STAFF_CREATED",
        target_type="user",
        target_id=user.username,
        metadata={"unit_id": payload.unit_id},
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(user)
    unit_map, _, _ = _load_maps(session)
    return {
        "user": serialize_user(user, unit_map=unit_map),
        "temporary_password": temp_pwd,
    }


def _get_staff_target_or_403(session: Session, user_id: int) -> User:
    target = session.get(User, user_id)
    if target is None:
        raise HTTPException(status_code=404, detail="Pengguna tidak ditemukan.")
    if target.role != "staff":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin pengelola hanya berwenang mengelola akun dengan role staff.",
        )
    return target


@router.patch("/manage/staff/{user_id}")
def update_staff_user(
    user_id: int,
    payload: StaffUpdateRequest,
    request: Request,
    current_user: User = Depends(_manage_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Memperbarui nama, unit, atau status aktif akun staff (role tetap terkunci staff)."""
    target = _get_staff_target_or_403(session, user_id)
    if payload.full_name is not None:
        target.full_name = payload.full_name
    if payload.unit_id is not None:
        unit = session.get(AcademicUnit, payload.unit_id)
        if unit is None:
            raise HTTPException(status_code=422, detail="Unit/Prodi tidak ditemukan.")
        target.unit_id = payload.unit_id
    if payload.is_active is not None:
        target.is_active = payload.is_active
        if not payload.is_active:
            target.token_version += 1
    target.updated_at = utc_now()
    session.add(target)

    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="STAFF_UPDATED",
        target_type="user",
        target_id=target.username,
        metadata=payload.model_dump(exclude_none=True),
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(target)
    unit_map, _, _ = _load_maps(session)
    return serialize_user(target, unit_map=unit_map)


@router.post("/manage/staff/{user_id}/reset-password")
def reset_staff_password(
    user_id: int,
    request: Request,
    current_user: User = Depends(_manage_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Menerbitkan kata sandi sementara 1x pakai untuk akun role staff dan memutus sesi lama."""
    target = _get_staff_target_or_403(session, user_id)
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
        action="STAFF_PASSWORD_RESET",
        target_type="user",
        target_id=target.username,
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(target)
    unit_map, _, _ = _load_maps(session)
    return {
        "user": serialize_user(target, unit_map=unit_map),
        "temporary_password": temp_pwd,
    }


@router.get("/manage/password-resets")
def list_staff_password_resets(
    status_filter: str | None = Query(default=None, alias="status"),
    _current_user: User = Depends(_manage_dep),
    session: Session = Depends(get_session),
) -> list[dict[str, Any]]:
    """Mengambil antrean tiket lupa password khusus akun role staff."""
    stmt = (
        select(PasswordResetRequest)
        .join(User, PasswordResetRequest.user_id == User.id)
        .where(User.role == "staff")
    )
    if status_filter:
        stmt = stmt.where(PasswordResetRequest.status == status_filter)
    rows = session.exec(stmt.order_by(PasswordResetRequest.id.desc())).all()
    unit_map, _, user_map = _load_maps(session)
    return [serialize_password_reset(r, user_map=user_map, unit_map=unit_map) for r in rows]


@router.patch("/manage/password-resets/{ticket_id}")
def handle_staff_password_reset(
    ticket_id: int,
    payload: PasswordResetActionRequest,
    request: Request,
    current_user: User = Depends(_manage_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Menyetujui atau menolak tiket lupa password khusus role staff."""
    ticket = session.get(PasswordResetRequest, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Tiket lupa password tidak ditemukan.")
    target_user = _get_staff_target_or_403(session, ticket.user_id)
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
        action=f"PASSWORD_RESET_{ticket.status}",
        target_type="password_reset_request",
        target_id=str(ticket.id),
        metadata={"target_username": target_user.username},
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(ticket)
    unit_map, _, user_map = _load_maps(session)
    resp: dict[str, Any] = {
        "ticket": serialize_password_reset(ticket, user_map=user_map, unit_map=unit_map),
    }
    if temp_pwd is not None:
        resp["temporary_password"] = temp_pwd
    return resp


# --- Data Master: Program Studi / Unit & Periode Akademik ---


@router.get("/master/units")
def list_units(
    active_only: bool = Query(default=False),
    _current_user: User = Depends(require_password_changed),
    session: Session = Depends(get_session),
) -> list[dict[str, Any]]:
    """Mengambil daftar Program Studi / Unit Akademik."""
    stmt = select(AcademicUnit)
    if active_only:
        stmt = stmt.where(AcademicUnit.is_active == True)  # noqa: E712
    rows = session.exec(stmt.order_by(AcademicUnit.code.asc())).all()
    return [serialize_unit(u) for u in rows]


@router.post("/master/units", status_code=status.HTTP_201_CREATED)
def create_unit(
    payload: UnitCreateRequest,
    request: Request,
    current_user: User = Depends(_manage_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Menambahkan Program Studi / Unit Akademik baru."""
    existing = session.exec(select(AcademicUnit).where(AcademicUnit.code == payload.code)).first()
    if existing is not None:
        raise HTTPException(status_code=409, detail=f"Kode unit '{payload.code}' sudah ada.")
    unit = AcademicUnit(
        code=payload.code,
        name=payload.name,
        faculty=payload.faculty,
        is_active=payload.is_active,
    )
    session.add(unit)
    session.flush()
    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="MASTER_UNIT_CREATED",
        target_type="academic_unit",
        target_id=unit.code,
        metadata={"name": unit.name},
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(unit)
    return serialize_unit(unit)


@router.patch("/master/units/{unit_id}")
def update_unit(
    unit_id: int,
    payload: UnitUpdateRequest,
    request: Request,
    current_user: User = Depends(_manage_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Memperbarui Program Studi / Unit Akademik (tanpa hard-delete)."""
    unit = session.get(AcademicUnit, unit_id)
    if unit is None:
        raise HTTPException(status_code=404, detail="Program Studi / Unit tidak ditemukan.")
    if payload.name is not None:
        unit.name = payload.name
    if payload.faculty is not None:
        unit.faculty = payload.faculty
    if payload.is_active is not None:
        unit.is_active = payload.is_active
    unit.updated_at = utc_now()
    session.add(unit)
    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="MASTER_UNIT_UPDATED",
        target_type="academic_unit",
        target_id=unit.code,
        metadata=payload.model_dump(exclude_none=True),
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(unit)
    return serialize_unit(unit)


@router.get("/master/periods")
def list_periods(
    _current_user: User = Depends(require_password_changed),
    session: Session = Depends(get_session),
) -> list[dict[str, Any]]:
    """Mengambil daftar Periode Akademik."""
    rows = session.exec(select(AcademicPeriod).order_by(AcademicPeriod.id.desc())).all()
    return [serialize_period(p) for p in rows]


def _deactivate_other_periods(session: Session, exclude_id: int | None = None) -> None:
    others = session.exec(
        select(AcademicPeriod).where(AcademicPeriod.is_active == True)  # noqa: E712
    ).all()
    for p in others:
        if exclude_id is None or p.id != exclude_id:
            p.is_active = False
            p.updated_at = utc_now()
            session.add(p)


@router.post("/master/periods", status_code=status.HTTP_201_CREATED)
def create_period(
    payload: PeriodCreateRequest,
    request: Request,
    current_user: User = Depends(_manage_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Menambahkan Periode Akademik baru (menjaga tepat satu periode aktif bila is_active=True)."""
    existing = session.exec(
        select(AcademicPeriod).where(AcademicPeriod.code == payload.code)
    ).first()
    if existing is not None:
        raise HTTPException(status_code=409, detail=f"Kode periode '{payload.code}' sudah ada.")

    if payload.is_active:
        _deactivate_other_periods(session)

    period = AcademicPeriod(
        code=payload.code,
        name=payload.name,
        start_date=payload.start_date,
        end_date=payload.end_date,
        is_active=payload.is_active,
    )
    session.add(period)
    session.flush()
    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="MASTER_PERIOD_CREATED",
        target_type="academic_period",
        target_id=period.code,
        metadata={"is_active": period.is_active},
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(period)
    return serialize_period(period)


@router.patch("/master/periods/{period_id}")
def update_period(
    period_id: int,
    payload: PeriodUpdateRequest,
    request: Request,
    current_user: User = Depends(_manage_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Memperbarui Periode Akademik dengan jaminan minimal dan maksimal satu periode aktif."""
    period = session.get(AcademicPeriod, period_id)
    if period is None:
        raise HTTPException(status_code=404, detail="Periode akademik tidak ditemukan.")

    new_start = payload.start_date if payload.start_date is not None else period.start_date
    new_end = payload.end_date if payload.end_date is not None else period.end_date
    if new_start and new_end and new_end < new_start:
        raise HTTPException(
            status_code=422,
            detail="Tanggal selesai periode tidak boleh mendahului tanggal mulai.",
        )

    if payload.is_active is True:
        _deactivate_other_periods(session, exclude_id=period.id)
    elif payload.is_active is False and period.is_active:
        other_active = session.exec(
            select(func.count())
            .select_from(AcademicPeriod)
            .where(AcademicPeriod.is_active == True, AcademicPeriod.id != period.id)  # noqa: E712
        ).one()
        if int(other_active) == 0:
            raise HTTPException(
                status_code=400,
                detail="Harus ada minimal satu periode akademik aktif. Aktifkan periode lain terlebih dahulu.",
            )

    if payload.name is not None:
        period.name = payload.name
    if payload.start_date is not None:
        period.start_date = payload.start_date
    if payload.end_date is not None:
        period.end_date = payload.end_date
    if payload.is_active is not None:
        period.is_active = payload.is_active
    period.updated_at = utc_now()
    session.add(period)

    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="MASTER_PERIOD_UPDATED",
        target_type="academic_period",
        target_id=period.code,
        metadata=payload.model_dump(exclude_none=True, mode="json"),
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(period)
    return serialize_period(period)
