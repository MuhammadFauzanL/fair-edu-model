"""Router evaluasi & pemerataan model, riwayat audit (append-only), dan ekspor laporan."""

from __future__ import annotations

import json
from typing import Any, Literal

from fastapi import APIRouter, Depends, Query, Request, Response
from sqlmodel import Session, select

from backend.database import get_session
from backend.deps import get_service, require_roles
from backend.models import (
    AcademicPeriod,
    AcademicUnit,
    Assessment,
    AuditLog,
    User,
)
from backend.reports import (
    export_assessments_csv,
    export_assessments_pdf,
    export_audit_csv,
    export_audit_pdf,
)
from backend.security import get_client_ip
from backend.seed_db import get_historical_seed_stats
from backend.service import (
    log_activity,
    serialize_audit_log,
)

router = APIRouter(prefix="/api/v1", tags=["Evaluasi & Laporan"])

_audit_dep = require_roles("manager_admin", "system_admin")


@router.get("/audit/summary")
def audit_summary(
    request: Request,
    _current_user: User = Depends(_audit_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Mengembalikan ringkasan metrik evaluasi model, perbandingan 3 metode, dan statistik historis."""
    service = get_service(request)
    summary = dict(service.audit_metrics)
    summary["artifact_hash_valid"] = service.predictor.verify_artifact_hash()
    summary["historical_seed_stats"] = get_historical_seed_stats(session)
    return summary


@router.get("/audit/compare")
def audit_compare(
    request: Request,
    _current_user: User = Depends(_audit_dep),
) -> dict[str, Any]:
    """Mengembalikan perbandingan 3 metode mitigasi, seleksi validasi, dan sampel perubahan prediksi."""
    service = get_service(request)
    audit = service.audit_metrics
    return {
        "active_model_name": audit["active_model_name"],
        "primary_candidate_name": audit["primary_candidate_name"],
        "is_fallback_mode": audit["is_fallback_mode"],
        "gate_status": audit["gate_status"],
        "artifact_hash": audit["artifact_hash"],
        "model_comparison": audit["model_comparison"],
        "validation_selection": audit["gate_details"]["validation_selection"],
        "comparison_samples": service.comparison_samples,
        "empty_state_explanation": service.get_empty_state_explanation(),
    }


@router.post("/audit/evaluate")
def audit_evaluate(
    request: Request,
    current_user: User = Depends(_audit_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Mencatat peninjauan evaluasi model ke audit_logs secara idempoten berbasis artifact_hash."""
    service = get_service(request)
    audit = service.audit_metrics
    current_hash = str(audit["artifact_hash"])

    existing = session.exec(
        select(AuditLog).where(AuditLog.artifact_hash == current_hash)
    ).first()

    if existing is None:
        summary_payload = {
            "accuracy": audit.get("accuracy"),
            "precision_dropout": audit.get("precision_dropout"),
            "recall_dropout": audit.get("recall_dropout"),
            "eo_tpr_diff": audit.get("eo_tpr_diff"),
            "dp_diff": audit.get("dp_diff"),
            "disparate_impact": audit.get("disparate_impact"),
            "note": (
                f"Peninjauan evaluasi tercatat untuk model aktif '{audit['active_model_name']}'."
            ),
        }
        log = AuditLog(
            artifact_hash=current_hash,
            active_model_name=str(audit["active_model_name"]),
            gate_status=str(audit["gate_status"]),
            is_fallback_mode=bool(audit["is_fallback_mode"]),
            evaluated_by_user_id=current_user.id,
            summary_json=json.dumps(summary_payload, ensure_ascii=False),
        )
        session.add(log)
        session.flush()
        log_activity(
            session,
            actor_user_id=current_user.id,
            actor_role=current_user.role,
            action="AUDIT_EVALUATED",
            target_type="audit_log",
            target_id=str(log.id),
            metadata={"artifact_hash": current_hash, "already_recorded": False},
            ip_address=get_client_ip(request),
        )
        session.commit()
        session.refresh(log)
        already_recorded = False
        target_log = log
    else:
        already_recorded = True
        target_log = existing

    user_map = {u.id: u for u in session.exec(select(User)).all() if u.id is not None}
    return {
        "evaluation_type": "stored_artifact_audit",
        "already_recorded": already_recorded,
        "message": (
            "Peninjauan evaluasi untuk versi model saat ini sudah tercatat sebelumnya."
            if already_recorded
            else "Peninjauan evaluasi baru berhasil dicatat."
        ),
        "artifact_hash": current_hash,
        "active_model_name": audit["active_model_name"],
        "gate_status": audit["gate_status"],
        "is_fallback_mode": audit["is_fallback_mode"],
        "audit_log": serialize_audit_log(target_log, user_map=user_map),
    }


@router.get("/audit/logs")
def list_audit_logs(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    _current_user: User = Depends(_audit_dep),
    session: Session = Depends(get_session),
) -> list[dict[str, Any]]:
    """Mengambil riwayat catatan peninjauan evaluasi model (append-only)."""
    rows = session.exec(
        select(AuditLog).order_by(AuditLog.id.desc()).offset(offset).limit(limit)
    ).all()
    user_map = {u.id: u for u in session.exec(select(User)).all() if u.id is not None}
    return [serialize_audit_log(row, user_map=user_map) for row in rows]


@router.get("/audit/historical-stats")
def get_historical_stats(
    _current_user: User = Depends(_audit_dep),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Mengembalikan statistik populasi data historis 3.630 mahasiswa UCI 697."""
    return get_historical_seed_stats(session)


@router.get("/reports/export")
def export_report(
    request: Request,
    report_type: Literal["assessments", "audit"] = Query(..., alias="type"),
    export_format: Literal["csv", "pdf"] = Query(default="csv", alias="format"),
    unit_id: int | None = Query(default=None, ge=1),
    period_id: int | None = Query(default=None, ge=1),
    current_user: User = Depends(_audit_dep),
    session: Session = Depends(get_session),
) -> Response:
    """Mengekspor rekap pendampingan anonim atau ringkasan evaluasi model ke CSV atau PDF."""
    service = get_service(request)

    if report_type == "assessments":
        stmt = select(Assessment).where(Assessment.is_archived == False)  # noqa: E712
        if unit_id is not None:
            stmt = stmt.where(Assessment.unit_id == unit_id)
        if period_id is not None:
            stmt = stmt.where(Assessment.period_id == period_id)
        rows = session.exec(stmt.order_by(Assessment.id.desc())).all()
        unit_map = {u.id: u for u in session.exec(select(AcademicUnit)).all() if u.id is not None}
        period_map = {
            p.id: p for p in session.exec(select(AcademicPeriod)).all() if p.id is not None
        }
        user_map = {u.id: u for u in session.exec(select(User)).all() if u.id is not None}

        if export_format == "csv":
            data = export_assessments_csv(
                list(rows),
                unit_map=unit_map,
                period_map=period_map,
                user_map=user_map,
            )
            media_type = "text/csv; charset=utf-8"
            filename = "rekap_pendampingan_mahasiswa.csv"
        else:
            data = export_assessments_pdf(
                list(rows),
                unit_map=unit_map,
                period_map=period_map,
                user_map=user_map,
            )
            media_type = "application/pdf"
            filename = "rekap_pendampingan_mahasiswa.pdf"
    else:
        if export_format == "csv":
            data = export_audit_csv(service.audit_metrics)
            media_type = "text/csv; charset=utf-8"
            filename = "ringkasan_evaluasi_model.csv"
        else:
            data = export_audit_pdf(service.audit_metrics)
            media_type = "application/pdf"
            filename = "ringkasan_evaluasi_model.pdf"

    log_activity(
        session,
        actor_user_id=current_user.id,
        actor_role=current_user.role,
        action="REPORT_EXPORTED",
        target_type="report",
        target_id=f"{report_type}.{export_format}",
        metadata={"unit_id": unit_id, "period_id": period_id},
        ip_address=get_client_ip(request),
    )
    session.commit()

    return Response(
        content=data,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
