"""Aplikasi utama FastAPI dan kontrak 10 endpoint REST FairEdu Auditor."""

from __future__ import annotations

import json
import logging
import sys
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, select

from backend.database import engine, get_session, init_db
from backend.models import Assessment, AuditLog, HistoricalStudent, utc_now
from backend.schemas import AssessRequest, DecisionUpdateRequest
from backend.seed_db import get_historical_seed_stats, seed_historical_students
from backend.service import (
    EMPTY_STATE_EXPLANATION,
    FairEduRuntimeService,
    serialize_assessment,
    serialize_audit_log,
)
from ml.inference import PayloadValidationError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fairedu.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Menginisialisasi SQLite, seeding historis, dan memuat model ML saat startup."""
    init_db(engine)
    with Session(engine) as session:
        inserted = seed_historical_students(session)
        if inserted > 0:
            logger.info("Seeding otomatis historical_students selesai (%d baris).", inserted)
    app.state.service = FairEduRuntimeService()
    logger.info(
        "FairEduRuntimeService siap. model=%s gate_status=%s hash=%s",
        app.state.service.audit_metrics.get("active_model_name"),
        app.state.service.audit_metrics.get("gate_status"),
        app.state.service.audit_metrics.get("artifact_hash"),
    )
    yield


app = FastAPI(
    title="FairEdu Auditor API",
    description=(
        "REST API audit dan mitigasi bias algoritma prediksi risiko putus studi "
        "berbasis prinsip Maqashid Syariah dan pengawasan manusia (Human-in-the-Loop)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _get_service(request: Request) -> FairEduRuntimeService:
    """Mengambil instance FairEduRuntimeService dari state aplikasi."""
    return request.app.state.service


@app.get("/health", tags=["Sistem"])
def health(
    request: Request,
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Memeriksa kesehatan layanan, status integritas SHA-256, dan jumlah data seed."""
    service = _get_service(request)
    audit = service.audit_metrics
    historical_count = int(
        session.exec(select(func.count()).select_from(HistoricalStudent)).one()
    )
    return {
        "status": "healthy",
        "service": "FairEdu Auditor",
        "active_model_name": audit["active_model_name"],
        "gate_status": audit["gate_status"],
        "is_fallback_mode": audit["is_fallback_mode"],
        "artifact_hash": audit["artifact_hash"],
        "artifact_hash_valid": service.predictor.verify_artifact_hash(),
        "historical_students_count": historical_count,
        "python_version": sys.version.split()[0],
    }


@app.get("/api/v1/schema", tags=["Skema & Model"])
def get_schema(request: Request) -> dict[str, Any]:
    """Mengembalikan skema 10 fitur Semester 1 terkunci dari feature_schema.json."""
    service = _get_service(request)
    audit = service.audit_metrics
    return {
        "features": service.schema,
        "cross_column_constraints": audit.get("cross_column_constraints", []),
        "temporal_validity_note": audit.get("temporal_validity_note", ""),
        "proxy_disclaimer": audit.get("proxy_disclaimer", ""),
        "artifact_hash": audit["artifact_hash"],
    }


@app.post("/api/v1/assess", status_code=201, tags=["Asesmen Risiko"])
def assess_student(
    payload: AssessRequest,
    request: Request,
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Menjalankan prediksi risiko dropout tervalidasi, SHAP lokal, dan menyimpan kasus."""
    service = _get_service(request)
    case_code = payload.case_code or f"CASE-{uuid.uuid4().hex[:10].upper()}"

    existing = session.exec(
        select(Assessment).where(Assessment.case_code == case_code)
    ).first()
    if existing is not None:
        raise HTTPException(
            status_code=409,
            detail=f"Kode kasus '{case_code}' sudah terdaftar.",
        )

    try:
        result = service.predict(payload.features, top_k_shap=payload.top_k_shap)
    except PayloadValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors) from exc
    except Exception as exc:
        logger.exception("Gagal memproses inferensi untuk kasus %s", case_code)
        raise HTTPException(
            status_code=500,
            detail="Terjadi kesalahan internal saat memproses inferensi model.",
        ) from exc

    row = Assessment(
        case_code=case_code,
        features_json=json.dumps(result["normalized_features"], ensure_ascii=False),
        baseline_risk_probability=result["baseline_risk_probability"],
        risk_probability=result["risk_probability"],
        prediction=result["prediction"],
        risk_label=result["risk_label"],
        decision_threshold=result["decision_threshold"],
        active_model_name=result["active_model_name"],
        gate_status=result["gate_status"],
        is_fallback_mode=result["is_fallback_mode"],
        requires_manual_verification=result["requires_manual_verification"],
        automatic_recommendation=result["automatic_recommendation"],
        artifact_hash=result["artifact_hash"],
        base_value=result["base_value"],
        shap_values_json=json.dumps(result["shap_values"], ensure_ascii=False),
        top_factors_json=json.dumps(result["top_factors"], ensure_ascii=False),
    )
    session.add(row)
    session.add(
        AuditLog(
            action="ASSESSMENT_CREATED",
            artifact_hash=result["artifact_hash"],
            case_code=case_code,
            gate_status=result["gate_status"],
            is_fallback_mode=result["is_fallback_mode"],
            description=(
                f"Asesmen risiko dibuat untuk {case_code} "
                f"(probabilitas={result['risk_probability']:.4f}, "
                f"model={result['active_model_name']}, "
                f"fallback={result['is_fallback_mode']})."
            ),
        )
    )
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(
            status_code=409,
            detail=f"Kode kasus '{case_code}' sudah terdaftar.",
        ) from exc

    session.refresh(row)
    return serialize_assessment(row)


@app.get("/api/v1/assessments", tags=["Asesmen Risiko"])
def list_assessments(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    decision: str | None = Query(default=None),
    session: Session = Depends(get_session),
) -> list[dict[str, Any]]:
    """Mengambil daftar riwayat asesmen anonim terbaru."""
    stmt = select(Assessment)
    if decision:
        stmt = stmt.where(Assessment.human_decision == decision)
    stmt = stmt.order_by(Assessment.id.desc()).offset(offset).limit(limit)
    rows = session.exec(stmt).all()
    return [serialize_assessment(row) for row in rows]


@app.get("/api/v1/assessments/{case_code}", tags=["Asesmen Risiko"])
def get_assessment_detail(
    case_code: str,
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Mengambil detail lengkap satu asesmen berdasarkan kode kasus."""
    row = session.exec(
        select(Assessment).where(Assessment.case_code == case_code)
    ).first()
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Kasus '{case_code}' tidak ditemukan.",
        )
    return serialize_assessment(row)


@app.patch("/api/v1/assessments/{case_code}/decision", tags=["Asesmen Risiko"])
def update_human_decision(
    case_code: str,
    payload: DecisionUpdateRequest,
    request: Request,
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Memperbarui keputusan verifikasi manual oleh operator/dosen wali (HITL)."""
    row = session.exec(
        select(Assessment).where(Assessment.case_code == case_code)
    ).first()
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Kasus '{case_code}' tidak ditemukan.",
        )

    service = _get_service(request)
    old_decision = row.human_decision
    row.human_decision = payload.decision
    row.decision_note = payload.note
    row.updated_at = utc_now()

    session.add(row)
    session.add(
        AuditLog(
            action="HUMAN_DECISION_UPDATED",
            artifact_hash=service.audit_metrics["artifact_hash"],
            case_code=case_code,
            gate_status=row.gate_status,
            is_fallback_mode=row.is_fallback_mode,
            description=(
                f"Keputusan manusia diperbarui dari {old_decision} ke {payload.decision}. "
                f"Catatan: {payload.note[:120]}"
            ),
        )
    )
    session.commit()
    session.refresh(row)
    return serialize_assessment(row)


@app.get("/api/v1/audit/summary", tags=["Audit & Keadilan"])
def audit_summary(
    request: Request,
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Mengembalikan ringkasan lengkap audit etika, metrik Test Set, CI 95%, dan statistik DB."""
    service = _get_service(request)
    summary = dict(service.audit_metrics)
    summary["artifact_hash_valid"] = service.predictor.verify_artifact_hash()
    summary["historical_seed_stats"] = get_historical_seed_stats(session)
    return summary


@app.get("/api/v1/audit/compare", tags=["Audit & Keadilan"])
def audit_compare(request: Request) -> dict[str, Any]:
    """Mengembalikan perbandingan 3 model, seleksi Validation, dan sampel flip Test Set."""
    service = _get_service(request)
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
        "empty_state_explanation": service.get_empty_state_explanation() or EMPTY_STATE_EXPLANATION,
    }


@app.post("/api/v1/audit/evaluate", tags=["Audit & Keadilan"])
def audit_evaluate(
    request: Request,
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Mencatat peninjauan audit gerbang etika secara idempoten berbasis artifact_hash."""
    service = _get_service(request)
    audit = service.audit_metrics
    current_hash = str(audit["artifact_hash"])

    existing = session.exec(
        select(AuditLog).where(
            AuditLog.action == "AUDIT_EVALUATED",
            AuditLog.artifact_hash == current_hash,
        )
    ).first()

    if existing is None:
        log = AuditLog(
            action="AUDIT_EVALUATED",
            artifact_hash=current_hash,
            case_code=None,
            gate_status=str(audit["gate_status"]),
            is_fallback_mode=bool(audit["is_fallback_mode"]),
            description=(
                f"Peninjauan Gerbang Etika tercatat untuk model '{audit['active_model_name']}' "
                f"(status={audit['gate_status']}, fallback={audit['is_fallback_mode']})."
            ),
        )
        session.add(log)
        session.commit()
        session.refresh(log)
        already_recorded = False
        recorded_log = serialize_audit_log(log)
    else:
        already_recorded = True
        recorded_log = serialize_audit_log(existing)

    return {
        "evaluation_type": "stored_artifact_audit",
        "already_recorded": already_recorded,
        "message": (
            "Peninjauan audit untuk artifact_hash ini sudah tercatat sebelumnya (idempoten)."
            if already_recorded
            else "Peninjauan audit baru berhasil dicatat ke audit_logs."
        ),
        "artifact_hash": current_hash,
        "active_model_name": audit["active_model_name"],
        "gate_status": audit["gate_status"],
        "is_fallback_mode": audit["is_fallback_mode"],
        "audit_log": recorded_log,
    }


@app.get("/api/v1/audit/logs", tags=["Audit & Keadilan"])
def list_audit_logs(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_session),
) -> list[dict[str, Any]]:
    """Mengambil riwayat jejak audit terbaru dari database."""
    rows = session.exec(
        select(AuditLog).order_by(AuditLog.id.desc()).offset(offset).limit(limit)
    ).all()
    return [serialize_audit_log(row) for row in rows]
