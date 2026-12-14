"""Router operasional utama: skema fitur, ringkasan adaptif, asesmen, simulator, tindak lanjut, dan ajuan koreksi."""

from __future__ import annotations

import json
import uuid
from datetime import date, timedelta
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, select

from backend.config import HUMAN_DECISIONS, WORKFLOW_STATUSES
from backend.database import get_session
from backend.deps import assert_assessment_access, get_service, require_password_changed
from backend.models import (
    AcademicPeriod,
    AcademicUnit,
    Assessment,
    AssessmentRevision,
    CaseFollowup,
    CorrectionRequest,
    PasswordResetRequest,
    User,
    utc_now,
)
from backend.schemas import (
    AssessRequest,
    CorrectionRequestCreate,
    DecisionUpdateRequest,
    FollowupCreateRequest,
    SimulateRequest,
)
from backend.security import get_client_ip
from backend.service import (
    FairEduRuntimeService,
    build_assessment_snapshot,
    log_activity,
    serialize_assessment,
    serialize_correction_request,
    serialize_followup,
    serialize_revision,
)
from ml.inference import PayloadValidationError, validate_and_normalize_payload

router = APIRouter(prefix="/api/v1", tags=["Operasional & Pendampingan"])


def _load_lookup_maps(
    session: Session,
) -> tuple[dict[int, AcademicUnit], dict[int, AcademicPeriod], dict[int, User]]:
    units = {u.id: u for u in session.exec(select(AcademicUnit)).all() if u.id is not None}
    periods = {p.id: p for p in session.exec(select(AcademicPeriod)).all() if p.id is not None}
    users = {u.id: u for u in session.exec(select(User)).all() if u.id is not None}
    return units, periods, users


def _resolve_target_unit_period_assignee(
    session: Session,
    current_user: User,
    unit_id: int | None,
    period_id: int | None,
    assigned_to_user_id: int | None,
) -> tuple[int, int, int]:
    """Menentukan unit_id, period_id, dan pemilik kasus secara aman sesuai role."""
    if current_user.id is None:
        raise HTTPException(status_code=401, detail="Pengguna tidak valid.")

    if current_user.role == "staff":
        if assigned_to_user_id is not None and assigned_to_user_id != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Dosen wali tidak dapat menugaskan kasus ke pengguna lain.",
            )
        resolved_assignee = current_user.id
    else:
        if assigned_to_user_id is not None:
            assignee = session.get(User, assigned_to_user_id)
            if assignee is None or not assignee.is_active:
                raise HTTPException(
                    status_code=422,
                    detail="Dosen wali tujuan tidak ditemukan atau tidak aktif.",
                )
            resolved_assignee = assigned_to_user_id
        else:
            resolved_assignee = current_user.id

    if unit_id is not None:
        unit = session.get(AcademicUnit, unit_id)
        if unit is None or not unit.is_active:
            raise HTTPException(
                status_code=422,
                detail="Program Studi / Unit tujuan tidak ditemukan atau tidak aktif.",
            )
        resolved_unit = unit_id
    elif current_user.unit_id is not None:
        resolved_unit = current_user.unit_id
    else:
        first_unit = session.exec(
            select(AcademicUnit).where(AcademicUnit.is_active == True).order_by(AcademicUnit.id.asc())  # noqa: E712
        ).first()
        if first_unit is None or first_unit.id is None:
            raise HTTPException(
                status_code=422,
                detail="Belum ada Program Studi / Unit aktif di sistem.",
            )
        resolved_unit = first_unit.id

    if period_id is not None:
        period = session.get(AcademicPeriod, period_id)
        if period is None:
            raise HTTPException(
                status_code=422,
                detail="Periode akademik tidak ditemukan.",
            )
        resolved_period = period_id
    else:
        active_period = session.exec(
            select(AcademicPeriod).where(AcademicPeriod.is_active == True)  # noqa: E712
        ).first()
        if active_period is None or active_period.id is None:
            raise HTTPException(
                status_code=422,
                detail="Belum ada Periode Akademik aktif di sistem.",
            )
        resolved_period = active_period.id

    return resolved_unit, resolved_period, resolved_assignee


@router.get("/schema")
def get_schema(
    request: Request,
    _current_user: User = Depends(require_password_changed),
) -> dict[str, Any]:
    """Mengembalikan skema 10 fitur Semester 1 terkunci dari feature_schema.json."""
    service = get_service(request)
    audit = service.audit_metrics
    return {
        "features": service.schema,
        "cross_column_constraints": audit.get("cross_column_constraints", []),
        "is_fallback_mode": bool(audit.get("is_fallback_mode", True)),
        "requires_manual_verification": bool(audit.get("is_fallback_mode", True)),
    }


@router.get("/dashboard/summary")
def get_dashboard_summary(
    request: Request,
    current_user: User = Depends(require_password_changed),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Mengembalikan ringkasan dashboard operasional yang terisolasi dan adaptif per role."""
    service = get_service(request)
    is_fallback = bool(service.audit_metrics.get("is_fallback_mode", True))
    unit_map, period_map, user_map = _load_lookup_maps(session)

    if current_user.role == "staff":
        own_cases = session.exec(
            select(Assessment)
            .where(
                Assessment.assigned_to_user_id == current_user.id,
                Assessment.is_archived == False,  # noqa: E712
            )
            .order_by(Assessment.id.desc())
        ).all()
        case_ids = [c.id for c in own_cases if c.id is not None]
        case_code_by_id = {c.id: c.case_code for c in own_cases if c.id is not None}

        upcoming_followups: list[dict[str, Any]] = []
        due_cutoff = date.today() + timedelta(days=7)
        due_count = 0
        if case_ids:
            followups = session.exec(
                select(CaseFollowup)
                .where(
                    CaseFollowup.assessment_id.in_(case_ids),
                    CaseFollowup.next_review_date != None,  # noqa: E711
                )
                .order_by(CaseFollowup.next_review_date.asc())
            ).all()
            for f in followups:
                if f.next_review_date and f.next_review_date <= due_cutoff:
                    due_count += 1
                upcoming_followups.append(
                    {
                        "id": f.id,
                        "case_code": case_code_by_id.get(f.assessment_id),
                        "action_type": f.action_type,
                        "note": f.note,
                        "next_review_date": f.next_review_date.isoformat() if f.next_review_date else None,
                    }
                )

        decision_counts = {k: 0 for k in HUMAN_DECISIONS}
        workflow_counts = {k: 0 for k in WORKFLOW_STATUSES}
        for c in own_cases:
            decision_counts[c.human_decision] = decision_counts.get(c.human_decision, 0) + 1
            workflow_counts[c.workflow_status] = workflow_counts.get(c.workflow_status, 0) + 1

        return {
            "role": "staff",
            "is_fallback_mode": is_fallback,
            "requires_manual_verification": is_fallback,
            "kpis": {
                "total_cases": len(own_cases),
                "high_risk_cases": sum(1 for c in own_cases if c.prediction == 1),
                "pending_decisions": sum(1 for c in own_cases if c.human_decision == "MENUNGGU_PENINJAUAN"),
                "due_followups": due_count,
            },
            "decision_breakdown": decision_counts,
            "workflow_breakdown": workflow_counts,
            "recent_cases": [
                serialize_assessment(c, unit_map=unit_map, period_map=period_map, user_map=user_map)
                for c in own_cases[:5]
            ],
            "upcoming_followups": upcoming_followups[:10],
        }

    # manager_admin & system_admin
    all_cases = session.exec(select(Assessment).order_by(Assessment.id.desc())).all()
    active_cases = [c for c in all_cases if not c.is_archived]
    archived_cases = [c for c in all_cases if c.is_archived]

    decision_counts = {k: 0 for k in HUMAN_DECISIONS}
    workflow_counts = {k: 0 for k in WORKFLOW_STATUSES}
    for c in active_cases:
        decision_counts[c.human_decision] = decision_counts.get(c.human_decision, 0) + 1
        workflow_counts[c.workflow_status] = workflow_counts.get(c.workflow_status, 0) + 1

    workload_map: dict[int, dict[str, Any]] = {}
    for uid, usr in user_map.items():
        if usr.role == "staff" and usr.is_active:
            unit = unit_map.get(usr.unit_id) if usr.unit_id is not None else None
            workload_map[uid] = {
                "user_id": uid,
                "username": usr.username,
                "full_name": usr.full_name,
                "unit_name": unit.name if unit else None,
                "active_cases": 0,
                "high_risk_cases": 0,
                "pending_decisions": 0,
            }
    for c in active_cases:
        if c.assigned_to_user_id not in workload_map:
            owner = user_map.get(c.assigned_to_user_id)
            unit = unit_map.get(c.unit_id)
            workload_map[c.assigned_to_user_id] = {
                "user_id": c.assigned_to_user_id,
                "username": owner.username if owner else "-",
                "full_name": owner.full_name if owner else "Staf",
                "unit_name": unit.name if unit else None,
                "active_cases": 0,
                "high_risk_cases": 0,
                "pending_decisions": 0,
            }
        entry = workload_map[c.assigned_to_user_id]
        entry["active_cases"] += 1
        if c.prediction == 1:
            entry["high_risk_cases"] += 1
        if c.human_decision == "MENUNGGU_PENINJAUAN":
            entry["pending_decisions"] += 1

    pending_corrections = int(
        session.exec(
            select(func.count())
            .select_from(CorrectionRequest)
            .where(CorrectionRequest.status == "PENDING")
        ).one()
    )

    pending_resets_rows = session.exec(
        select(PasswordResetRequest).where(PasswordResetRequest.status == "PENDING")
    ).all()
    if current_user.role == "manager_admin":
        pending_resets = sum(
            1
            for r in pending_resets_rows
            if (u := user_map.get(r.user_id)) is not None and u.role == "staff"
        )
    else:
        pending_resets = len(pending_resets_rows)

    return {
        "role": current_user.role,
        "is_fallback_mode": is_fallback,
        "requires_manual_verification": is_fallback,
        "kpis": {
            "total_cases": len(active_cases),
            "high_risk_cases": sum(1 for c in active_cases if c.prediction == 1),
            "pending_decisions": sum(1 for c in active_cases if c.human_decision == "MENUNGGU_PENINJAUAN"),
            "archived_cases": len(archived_cases),
            "pending_correction_requests": pending_corrections,
            "pending_password_resets": pending_resets,
        },
        "decision_breakdown": decision_counts,
        "workflow_breakdown": workflow_counts,
        "staff_workload": list(workload_map.values()),
        "recent_cases": [
            serialize_assessment(c, unit_map=unit_map, period_map=period_map, user_map=user_map)
            for c in active_cases[:5]
        ],
    }


@router.post("/assess", status_code=status.HTTP_201_CREATED)
def assess_student(
    payload: AssessRequest,
    request: Request,
    current_user: User = Depends(require_password_changed),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Menjalankan prediksi risiko dropout tervalidasi, TreeSHAP lokal, dan menyimpan kasus anonim."""
    service = get_service(request)
    assert current_user.id is not None
    unit_id, period_id, assigned_to_id = _resolve_target_unit_period_assignee(
        session,
        current_user,
        payload.unit_id,
        payload.period_id,
        payload.assigned_to_user_id,
    )

    case_code = payload.case_code or f"CASE-{uuid.uuid4().hex[:10].upper()}"
    existing = session.exec(select(Assessment).where(Assessment.case_code == case_code)).first()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Kode kasus '{case_code}' sudah terdaftar.",
        )

    try:
        result = service.predict(
            payload.features,
            top_k_shap=payload.top_k_shap,
            enforce_schema_bounds=True,
        )
    except PayloadValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors) from exc

    row = Assessment(
        case_code=case_code,
        unit_id=unit_id,
        period_id=period_id,
        created_by_user_id=current_user.id,
        assigned_to_user_id=assigned_to_id,
        updated_by_user_id=current_user.id,
        input_features_json=json.dumps(result["normalized_features"], ensure_ascii=False),
        baseline_risk_probability=result["baseline_risk_probability"],
        prediction=result["prediction"],
        risk_label=result["risk_label"],
        risk_probability=result["risk_probability"],
        decision_threshold=result["decision_threshold"],
        base_value=result["base_value"],
        shap_values_json=json.dumps(result["shap_values"], ensure_ascii=False),
        top_factors_json=json.dumps(result["top_factors"], ensure_ascii=False),
        active_model_name=result["active_model_name"],
        gate_status=result["gate_status"],
        is_fallback_mode=result["is_fallback_mode"],
        requires_manual_verification=result["requires_manual_verification"],
        automatic_recommendation=result["automatic_recommendation"],
        artifact_hash=result["artifact_hash"],
    )
    session.add(row)
    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="ASSESSMENT_CREATED",
        target_type="assessment",
        target_id=case_code,
        metadata={
            "unit_id": unit_id,
            "period_id": period_id,
            "assigned_to_user_id": assigned_to_id,
            "risk_probability": result["risk_probability"],
            "prediction": result["prediction"],
        },
        ip_address=get_client_ip(request),
    )
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Kode kasus '{case_code}' sudah terdaftar.",
        ) from exc

    session.refresh(row)
    unit_map, period_map, user_map = _load_lookup_maps(session)
    return serialize_assessment(row, unit_map=unit_map, period_map=period_map, user_map=user_map)


@router.post("/assess/simulate")
def simulate_assessment(
    payload: SimulateRequest,
    request: Request,
    _current_user: User = Depends(require_password_changed),
) -> dict[str, Any]:
    """Menjalankan simulasi intervensi What-If tanpa menyimpan perubahan ke database."""
    service = get_service(request)
    try:
        result = service.predict(
            payload.features,
            top_k_shap=payload.top_k_shap,
            enforce_schema_bounds=True,
        )
    except PayloadValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors) from exc

    return {
        "features": result["normalized_features"],
        "risk_probability": result["risk_probability"],
        "baseline_risk_probability": result["baseline_risk_probability"],
        "prediction": result["prediction"],
        "risk_label": result["risk_label"],
        "decision_threshold": result["decision_threshold"],
        "is_fallback_mode": result["is_fallback_mode"],
        "requires_manual_verification": result["requires_manual_verification"],
        "automatic_recommendation": result["automatic_recommendation"],
        "base_value": result["base_value"],
        "shap_values": result["shap_values"],
        "top_factors": result["top_factors"],
    }


@router.get("/assessments")
def list_assessments(
    search: str | None = Query(default=None),
    decision: str | None = Query(default=None),
    workflow_status: str | None = Query(default=None),
    prediction: int | None = Query(default=None, ge=0, le=1),
    unit_id: int | None = Query(default=None, ge=1),
    period_id: int | None = Query(default=None, ge=1),
    assigned_to_user_id: int | None = Query(default=None, ge=1),
    include_archived: bool = Query(default=False),
    archived_only: bool = Query(default=False),
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(require_password_changed),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Mengambil daftar kasus anonim terpaginasi dengan isolasi baris otomatis untuk role staff."""
    stmt = select(Assessment)
    count_stmt = select(func.count()).select_from(Assessment)

    if current_user.role == "staff":
        stmt = stmt.where(
            Assessment.assigned_to_user_id == current_user.id,
            Assessment.is_archived == False,  # noqa: E712
        )
        count_stmt = count_stmt.where(
            Assessment.assigned_to_user_id == current_user.id,
            Assessment.is_archived == False,  # noqa: E712
        )
    else:
        if assigned_to_user_id is not None:
            stmt = stmt.where(Assessment.assigned_to_user_id == assigned_to_user_id)
            count_stmt = count_stmt.where(Assessment.assigned_to_user_id == assigned_to_user_id)
        if archived_only:
            stmt = stmt.where(Assessment.is_archived == True)  # noqa: E712
            count_stmt = count_stmt.where(Assessment.is_archived == True)  # noqa: E712
        elif not include_archived:
            stmt = stmt.where(Assessment.is_archived == False)  # noqa: E712
            count_stmt = count_stmt.where(Assessment.is_archived == False)  # noqa: E712

    if search and search.strip():
        pattern = f"%{search.strip()}%"
        stmt = stmt.where(Assessment.case_code.ilike(pattern))  # type: ignore[attr-defined]
        count_stmt = count_stmt.where(Assessment.case_code.ilike(pattern))  # type: ignore[attr-defined]
    if decision:
        stmt = stmt.where(Assessment.human_decision == decision)
        count_stmt = count_stmt.where(Assessment.human_decision == decision)
    if workflow_status:
        stmt = stmt.where(Assessment.workflow_status == workflow_status)
        count_stmt = count_stmt.where(Assessment.workflow_status == workflow_status)
    if prediction is not None:
        stmt = stmt.where(Assessment.prediction == prediction)
        count_stmt = count_stmt.where(Assessment.prediction == prediction)
    if unit_id is not None:
        stmt = stmt.where(Assessment.unit_id == unit_id)
        count_stmt = count_stmt.where(Assessment.unit_id == unit_id)
    if period_id is not None:
        stmt = stmt.where(Assessment.period_id == period_id)
        count_stmt = count_stmt.where(Assessment.period_id == period_id)

    total = int(session.exec(count_stmt).one())
    rows = session.exec(
        stmt.order_by(Assessment.id.desc()).offset(offset).limit(limit)
    ).all()
    unit_map, period_map, user_map = _load_lookup_maps(session)
    return {
        "items": [
            serialize_assessment(r, unit_map=unit_map, period_map=period_map, user_map=user_map)
            for r in rows
        ],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


def _get_case_or_404(session: Session, case_code: str) -> Assessment:
    row = session.exec(select(Assessment).where(Assessment.case_code == case_code)).first()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Kasus '{case_code}' tidak ditemukan.")
    return row


@router.get("/assessments/{case_code}")
def get_assessment_detail(
    case_code: str,
    current_user: User = Depends(require_password_changed),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Mengambil detail kasus anonim berdasarkan case_code dengan pemeriksaan kepemilikan."""
    row = _get_case_or_404(session, case_code)
    assert_assessment_access(current_user, row)
    unit_map, period_map, user_map = _load_lookup_maps(session)
    return serialize_assessment(row, unit_map=unit_map, period_map=period_map, user_map=user_map)


@router.patch("/assessments/{case_code}/decision")
def update_human_decision(
    case_code: str,
    payload: DecisionUpdateRequest,
    request: Request,
    current_user: User = Depends(require_password_changed),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Menetapkan keputusan pendampingan manusia (HITL) atau override oleh admin pengelola."""
    row = _get_case_or_404(session, case_code)
    assert_assessment_access(current_user, row)
    assert row.id is not None and current_user.id is not None

    before_snap = build_assessment_snapshot(row)
    old_decision = row.human_decision
    is_admin_override = (
        current_user.role in {"manager_admin", "system_admin"}
        and old_decision != "MENUNGGU_PENINJAUAN"
        and old_decision != payload.decision
    )

    row.human_decision = payload.decision
    row.decision_note = payload.note
    if payload.workflow_status is not None:
        row.workflow_status = payload.workflow_status
    elif row.workflow_status == "MENUNGGU_PENINJAUAN":
        row.workflow_status = (
            "SELESAI" if payload.decision == "TIDAK_PERLU_PENDAMPINGAN" else "DALAM_PENDAMPINGAN"
        )
    row.updated_by_user_id = current_user.id
    row.updated_at = utc_now()

    if is_admin_override:
        row.revision_count += 1
        after_snap = build_assessment_snapshot(row)
        session.add(
            AssessmentRevision(
                assessment_id=row.id,
                revision_number=row.revision_count,
                edited_by_user_id=current_user.id,
                edit_type="DECISION_OVERRIDE",
                reason=payload.note,
                before_snapshot_json=json.dumps(before_snap, ensure_ascii=False),
                after_snapshot_json=json.dumps(after_snap, ensure_ascii=False),
            )
        )

    session.add(row)
    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="DECISION_OVERRIDDEN" if is_admin_override else "HUMAN_DECISION_UPDATED",
        target_type="assessment",
        target_id=case_code,
        metadata={
            "old_decision": old_decision,
            "new_decision": payload.decision,
            "workflow_status": row.workflow_status,
        },
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(row)
    unit_map, period_map, user_map = _load_lookup_maps(session)
    return serialize_assessment(row, unit_map=unit_map, period_map=period_map, user_map=user_map)


@router.get("/assessments/{case_code}/followups")
def list_followups(
    case_code: str,
    current_user: User = Depends(require_password_changed),
    session: Session = Depends(get_session),
) -> list[dict[str, Any]]:
    """Mengambil timeline catatan tindak lanjut kasus."""
    row = _get_case_or_404(session, case_code)
    assert_assessment_access(current_user, row)
    followups = session.exec(
        select(CaseFollowup)
        .where(CaseFollowup.assessment_id == row.id)
        .order_by(CaseFollowup.id.desc())
    ).all()
    _, _, user_map = _load_lookup_maps(session)
    return [serialize_followup(f, user_map=user_map) for f in followups]


@router.post("/assessments/{case_code}/followups", status_code=status.HTTP_201_CREATED)
def create_followup(
    case_code: str,
    payload: FollowupCreateRequest,
    request: Request,
    current_user: User = Depends(require_password_changed),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Menambahkan catatan tindak lanjut pendampingan baru pada kasus."""
    row = _get_case_or_404(session, case_code)
    assert_assessment_access(current_user, row)
    assert row.id is not None and current_user.id is not None

    followup = CaseFollowup(
        assessment_id=row.id,
        author_user_id=current_user.id,
        action_type=payload.action_type,
        note=payload.note,
        next_review_date=payload.next_review_date,
    )
    session.add(followup)
    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="FOLLOWUP_CREATED",
        target_type="assessment",
        target_id=case_code,
        metadata={
            "action_type": payload.action_type,
            "next_review_date": payload.next_review_date.isoformat() if payload.next_review_date else None,
        },
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(followup)
    _, _, user_map = _load_lookup_maps(session)
    return serialize_followup(followup, user_map=user_map)


@router.get("/assessments/{case_code}/revisions")
def list_revisions(
    case_code: str,
    current_user: User = Depends(require_password_changed),
    session: Session = Depends(get_session),
) -> list[dict[str, Any]]:
    """Mengambil riwayat revisi input, override keputusan, pengalihan, atau pengarsipan kasus."""
    row = _get_case_or_404(session, case_code)
    assert_assessment_access(current_user, row)
    revs = session.exec(
        select(AssessmentRevision)
        .where(AssessmentRevision.assessment_id == row.id)
        .order_by(AssessmentRevision.revision_number.desc())
    ).all()
    _, _, user_map = _load_lookup_maps(session)
    return [serialize_revision(r, user_map=user_map) for r in revs]


@router.get("/correction-requests")
def list_correction_requests(
    status_filter: str | None = Query(default=None, alias="status"),
    current_user: User = Depends(require_password_changed),
    session: Session = Depends(get_session),
) -> list[dict[str, Any]]:
    """Mengambil daftar tiket permintaan koreksi data kasus (scoped untuk staff)."""
    stmt = select(CorrectionRequest)
    if current_user.role == "staff":
        stmt = stmt.where(CorrectionRequest.requested_by_user_id == current_user.id)
    if status_filter:
        stmt = stmt.where(CorrectionRequest.status == status_filter)
    rows = session.exec(stmt.order_by(CorrectionRequest.id.desc())).all()

    assessments = {
        a.id: a for a in session.exec(select(Assessment)).all() if a.id is not None
    }
    _, _, user_map = _load_lookup_maps(session)
    return [
        serialize_correction_request(r, assessment_map=assessments, user_map=user_map)
        for r in rows
    ]


@router.post("/correction-requests", status_code=status.HTTP_201_CREATED)
def create_correction_request(
    payload: CorrectionRequestCreate,
    request: Request,
    current_user: User = Depends(require_password_changed),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Mengajukan tiket koreksi data input kasus oleh dosen wali kepada admin pengelola."""
    row = _get_case_or_404(session, payload.case_code)
    assert_assessment_access(current_user, row)
    assert row.id is not None and current_user.id is not None

    service: FairEduRuntimeService = get_service(request)
    known_cols = {item["column_name"] for item in service.schema}
    unknown = [k for k in payload.requested_changes if k not in known_cols]
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=[
                {
                    "field": k,
                    "code": "UNKNOWN_FIELD",
                    "message": f"Kolom '{k}' tidak ada pada skema 10 fitur Semester 1.",
                }
                for k in unknown
            ],
        )

    merged_features = json.loads(row.input_features_json)
    merged_features.update(payload.requested_changes)
    try:
        normalized_merged = validate_and_normalize_payload(
            merged_features,
            service.schema,
            enforce_schema_bounds=True,
        )
    except PayloadValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors) from exc

    clean_changes = {col: normalized_merged[col] for col in payload.requested_changes}
    req_row = CorrectionRequest(
        assessment_id=row.id,
        requested_by_user_id=current_user.id,
        requested_changes_json=json.dumps(clean_changes, ensure_ascii=False),
        reason=payload.reason,
        status="PENDING",
    )
    session.add(req_row)
    session.flush()
    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="CORRECTION_REQUEST_CREATED",
        target_type="correction_request",
        target_id=str(req_row.id),
        metadata={"case_code": row.case_code, "changed_fields": list(clean_changes.keys())},
        ip_address=get_client_ip(request),
    )
    session.commit()
    session.refresh(req_row)
    _, _, user_map = _load_lookup_maps(session)
    return serialize_correction_request(
        req_row,
        assessment_map={row.id: row},
        user_map=user_map,
    )
