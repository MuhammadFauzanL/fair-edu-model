"""Aplikasi utama FastAPI FairEdu Auditor v2.0 dengan RBAC 3 tingkat dan PostgreSQL/SQLite."""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlmodel import Session

from backend.config import get_cors_origins, is_using_dev_jwt_secret
from backend.database import engine, get_session, init_db
from backend.deps import get_service
from backend.routers import admin, audit, auth, management, operational
from backend.seed_db import seed_all
from backend.service import FairEduRuntimeService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fairedu.api")
_init_lock = threading.Lock()


def ensure_runtime_initialized(target_app: FastAPI) -> FairEduRuntimeService:
    """Menginisialisasi database dan ML runtime singleton secara idempoten (aman untuk serverless)."""
    current_engine_id = id(engine)
    existing = getattr(target_app.state, "service", None)
    if existing is not None and getattr(target_app.state, "initialized_engine_id", None) == current_engine_id:
        return existing

    with _init_lock:
        current_engine_id = id(engine)
        existing = getattr(target_app.state, "service", None)
        if existing is not None and getattr(target_app.state, "initialized_engine_id", None) == current_engine_id:
            return existing

        if is_using_dev_jwt_secret():
            logger.warning(
                "JWT_SECRET_KEY menggunakan nilai fallback pengembangan. Setel JWT_SECRET_KEY di produksi."
            )

        init_db(engine)
        runtime_service = existing or FairEduRuntimeService()
        target_app.state.service = runtime_service
        target_app.state.predictor = runtime_service.predictor

        with Session(engine) as session:
            if engine.dialect.name == "postgresql":
                row = session.connection().execute(
                    text(
                        "SELECT "
                        "(SELECT count(*) FROM academic_units), "
                        "(SELECT count(*) FROM historical_students), "
                        "(SELECT count(*) FROM users), "
                        "(SELECT count(*) FROM site_settings)"
                    )
                ).fetchone()
                if row and row[0] >= 12 and row[1] >= 3630 and row[2] >= 4 and row[3] >= 1:
                    logger.info("Database sudah terisi penuh; melewati seeding cold-start.")
                else:
                    session.connection().execute(text("SELECT pg_advisory_xact_lock(74202602)"))
                    seed_result = seed_all(session, predictor=runtime_service.predictor)
                    logger.info(
                        "Inisialisasi database selesai (historis_baru=%s, inti=%s).",
                        seed_result["historical_inserted"],
                        seed_result["core_inserted"],
                    )
            else:
                seed_result = seed_all(session, predictor=runtime_service.predictor)
                logger.info(
                    "Inisialisasi database selesai (historis_baru=%s, inti=%s).",
                    seed_result["historical_inserted"],
                    seed_result["core_inserted"],
                )

        target_app.state.initialized_engine_id = current_engine_id
        logger.info(
            "FairEduRuntimeService siap. model=%s gate_status=%s hash=%s",
            runtime_service.audit_metrics.get("active_model_name"),
            runtime_service.audit_metrics.get("gate_status"),
            runtime_service.audit_metrics.get("artifact_hash"),
        )
        return runtime_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Menginisialisasi database, trigger append-only, model ML singleton, dan data bawaan."""
    ensure_runtime_initialized(app)
    yield


app = FastAPI(
    title="FairEdu Auditor API",
    description=(
        "REST API operasional pendampingan mahasiswa Semester 1 dan evaluasi pemerataan model AI "
        "dengan pengendalian akses berbasis peran (RBAC 3 tingkat)."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)

app.include_router(auth.router)
app.include_router(operational.router)
app.include_router(management.router)
app.include_router(audit.router)
app.include_router(admin.router)


@app.get("/", tags=["Sistem"])
def root() -> dict[str, str]:
    """Endpoint ringkas informasi layanan API FairEdu Auditor."""
    return {
        "service": "FairEdu Auditor API",
        "version": "2.0.0",
        "status": "ok",
        "health": "/health",
        "docs": "/docs",
    }


@app.get("/health", tags=["Sistem"])
def health(
    request: Request,
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Memeriksa ketersediaan layanan API secara ringkas (publik tanpa rincian teknis sensitif)."""
    service = get_service(request)
    session.connection().execute(text("SELECT 1")).fetchone()
    audit_meta = service.audit_metrics
    return {
        "status": "healthy",
        "service": "FairEdu Auditor",
        "database_ok": True,
        "artifact_hash_valid": service.predictor.verify_artifact_hash(),
        "is_fallback_mode": bool(audit_meta["is_fallback_mode"]),
        "active_model_name": str(audit_meta["active_model_name"]),
    }
