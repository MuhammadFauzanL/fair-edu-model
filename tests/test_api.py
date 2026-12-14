"""Pengujian integrasi backend FastAPI, SQLModel seeding, dan endpoint REST."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

import backend.database as backend_database
import backend.main as backend_main
from backend.seed_db import get_historical_seed_stats, seed_historical_students
from ml.config import AUDIT_METRICS_PATH, FEATURE_SCHEMA_PATH


def _default_features() -> dict[str, int | float]:
    """Mengambil contoh 10 fitur valid dari artifacts/feature_schema.json."""
    schema = json.loads(Path(FEATURE_SCHEMA_PATH).read_text(encoding="utf-8"))
    return {item["column_name"]: item["default_value"] for item in schema}


@pytest.fixture()
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Menyediakan TestClient FastAPI yang terisolasi pada SQLite sementara."""
    db_file = tmp_path / "test_fairedu.db"
    test_engine = backend_database.create_db_engine(f"sqlite:///{db_file}")
    monkeypatch.setattr(backend_database, "engine", test_engine)
    monkeypatch.setattr(backend_main, "engine", test_engine)

    with TestClient(backend_main.app) as client:
        yield client, test_engine

    test_engine.dispose()


def test_seed_historical_students_idempotent(tmp_path: Path) -> None:
    """Seeding CSV ke SQLite harus menghasilkan tepat 3.630 baris dan idempoten."""
    db_file = tmp_path / "seed_test.db"
    eng = backend_database.create_db_engine(f"sqlite:///{db_file}")
    backend_database.init_db(eng)

    with Session(eng) as session:
        first_insert = seed_historical_students(session)
        second_insert = seed_historical_students(session)
        stats = get_historical_seed_stats(session)

    eng.dispose()
    assert first_insert == 3630
    assert second_insert == 0
    assert stats["total_rows"] == 3630
    assert stats["split_counts"] == {"train": 2541, "val": 544, "test": 545}


def test_health_and_schema_match_locked_contract(api_client) -> None:
    """Endpoint /health dan /api/v1/schema harus cocok dengan artefak ML terkunci."""
    client, _ = api_client
    audit = json.loads(Path(AUDIT_METRICS_PATH).read_text(encoding="utf-8"))
    schema = json.loads(Path(FEATURE_SCHEMA_PATH).read_text(encoding="utf-8"))

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    h = health_resp.json()
    assert h["status"] == "healthy"
    assert h["active_model_name"] == audit["active_model_name"]
    assert h["gate_status"] == audit["gate_status"]
    assert h["is_fallback_mode"] is audit["is_fallback_mode"]
    assert h["artifact_hash"] == audit["artifact_hash"]
    assert h["artifact_hash_valid"] is True
    assert h["historical_students_count"] == 3630

    schema_resp = client.get("/api/v1/schema")
    assert schema_resp.status_code == 200
    s = schema_resp.json()
    assert len(s["features"]) == 10
    assert s["features"] == schema


def test_assess_flow_hitl_and_persistence(api_client) -> None:
    """Alur lengkap POST /assess -> GET /assessments -> PATCH /decision -> audit_logs."""
    client, _ = api_client
    payload = {
        "case_code": "TEST-MHS-001",
        "features": _default_features(),
        "top_k_shap": 4,
    }

    audit = json.loads(Path(AUDIT_METRICS_PATH).read_text(encoding="utf-8"))
    create_resp = client.post("/api/v1/assess", json=payload)
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert created["case_code"] == "TEST-MHS-001"
    assert created["is_fallback_mode"] is audit["is_fallback_mode"]
    assert created["requires_manual_verification"] is audit["is_fallback_mode"]
    if audit["is_fallback_mode"]:
        assert created["automatic_recommendation"] is None
    assert len(created["top_factors"]) == 4
    assert created["human_decision"] == "MENUNGGU_PENINJAUAN"

    # Duplikat case_code harus ditolak dengan HTTP 409
    dup_resp = client.post("/api/v1/assess", json=payload)
    assert dup_resp.status_code == 409

    # GET list & detail harus memuat kasus tersebut
    list_resp = client.get("/api/v1/assessments")
    assert list_resp.status_code == 200
    assert any(item["case_code"] == "TEST-MHS-001" for item in list_resp.json())

    detail_resp = client.get("/api/v1/assessments/TEST-MHS-001")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["risk_probability"] == created["risk_probability"]

    # Update keputusan manusia (HITL)
    patch_resp = client.patch(
        "/api/v1/assessments/TEST-MHS-001/decision",
        json={
            "decision": "PERLU_PENDAMPINGAN",
            "note": "Mahasiswa dijadwalkan konseling akademik minggu depan.",
        },
    )
    assert patch_resp.status_code == 200
    patched = patch_resp.json()
    assert patched["human_decision"] == "PERLU_PENDAMPINGAN"
    assert "konseling akademik" in patched["decision_note"]

    # Auto-generated case_code ketika case_code dikosongkan
    auto_resp = client.post(
        "/api/v1/assess",
        json={"case_code": "   ", "features": _default_features()},
    )
    assert auto_resp.status_code == 201
    assert auto_resp.json()["case_code"].startswith("CASE-")

    # Cek log audit merekam pembuatan & pembaruan keputusan
    logs_resp = client.get("/api/v1/audit/logs")
    assert logs_resp.status_code == 200
    actions = {entry["action"] for entry in logs_resp.json()}
    assert "ASSESSMENT_CREATED" in actions
    assert "HUMAN_DECISION_UPDATED" in actions


@pytest.mark.parametrize(
    ("mutator", "expected_code"),
    [
        (lambda feats: feats.update({"Gender": 1}), "FORBIDDEN_SENSITIVE_FIELD"),
        (lambda feats: feats.update({"nim": "123456"}), "FORBIDDEN_SENSITIVE_FIELD"),
        (
            lambda feats: feats.update(
                {
                    "Curricular units 1st sem (enrolled)": 4,
                    "Curricular units 1st sem (approved)": 6,
                }
            ),
            "CROSS_COLUMN_VIOLATION",
        ),
        (lambda feats: feats.update({"Tuition fees up to date": True}), "INVALID_TYPE_BOOL"),
        (lambda feats: feats.update({"Age at enrollment": 999}), "OUT_OF_RANGE"),
    ],
)
def test_assess_rejects_invalid_and_sensitive_payloads(
    api_client,
    mutator,
    expected_code: str,
) -> None:
    """Endpoint POST /assess wajib mengembalikan HTTP 422 terstruktur untuk input terlarang."""
    client, _ = api_client
    feats: dict[str, Any] = _default_features()
    mutator(feats)

    resp = client.post("/api/v1/assess", json={"features": feats})
    assert resp.status_code == 422
    codes = {err["code"] for err in resp.json()["detail"]}
    assert expected_code in codes


def test_validation_edges_case_code_and_decision(api_client) -> None:
    """Kode kasus berspasi, catatan kosong, dan kasus tidak ditemukan harus ditolak bersih."""
    client, _ = api_client

    bad_code = client.post(
        "/api/v1/assess",
        json={"case_code": "BAD CODE!", "features": _default_features()},
    )
    assert bad_code.status_code == 422

    blank_note = client.post(
        "/api/v1/assess",
        json={"case_code": "MHS-OK-1", "features": _default_features()},
    )
    assert blank_note.status_code == 201

    bad_patch = client.patch(
        "/api/v1/assessments/MHS-OK-1/decision",
        json={"decision": "PERLU_EVALUASI_LANJUT", "note": "   "},
    )
    assert bad_patch.status_code == 422

    not_found = client.patch(
        "/api/v1/assessments/TIDAK-ADA/decision",
        json={"decision": "PERLU_EVALUASI_LANJUT", "note": "Catatan valid"},
    )
    assert not_found.status_code == 404


def test_audit_summary_compare_and_evaluate_idempotency(api_client) -> None:
    """Endpoint audit/summary, audit/compare, dan idempotensi POST /audit/evaluate harus akurat."""
    client, _ = api_client

    summary_resp = client.get("/api/v1/audit/summary")
    assert summary_resp.status_code == 200
    summary = summary_resp.json()
    assert summary["artifact_hash_valid"] is True
    assert summary["historical_seed_stats"]["total_rows"] == 3630
    assert set(summary["model_comparison"].keys()) == {"baseline", "reweighing", "gridsearch"}
    assert set(summary["multi_dimensional_audit"].keys()) == {"gender", "age_group", "displaced"}

    compare_resp = client.get("/api/v1/audit/compare")
    assert compare_resp.status_code == 200
    cmp_data = compare_resp.json()
    assert cmp_data["comparison_samples"] == []
    assert "Mode Cadangan (Fallback) Aktif" in cmp_data["empty_state_explanation"]

    # Panggilan pertama mencatat AUDIT_EVALUATED baru
    eval_1 = client.post("/api/v1/audit/evaluate")
    assert eval_1.status_code == 200
    assert eval_1.json()["already_recorded"] is False

    # Panggilan kedua dengan artifact_hash sama wajib idempoten
    eval_2 = client.post("/api/v1/audit/evaluate")
    assert eval_2.status_code == 200
    assert eval_2.json()["already_recorded"] is True

    logs = client.get("/api/v1/audit/logs").json()
    eval_logs = [entry for entry in logs if entry["action"] == "AUDIT_EVALUATED"]
    assert len(eval_logs) == 1
