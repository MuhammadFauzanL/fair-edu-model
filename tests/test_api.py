"""Pengujian integrasi menyeluruh Backend FairEdu Auditor v2.0 (RBAC 3 role, audit trail, dan ML)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import DatabaseError
from sqlmodel import Session

import backend.database as backend_database
import backend.main as backend_main
import backend.seed_db as backend_seed_db
from backend.security import forgot_rate_limiter, login_rate_limiter
from backend.seed_db import get_historical_seed_stats, seed_historical_students
from ml.config import AUDIT_METRICS_PATH, FEATURE_SCHEMA_PATH


def _default_features() -> dict[str, int | float]:
    """Mengambil contoh 10 fitur valid dari artifacts/feature_schema.json."""
    schema = json.loads(Path(FEATURE_SCHEMA_PATH).read_text(encoding="utf-8"))
    return {item["column_name"]: item["default_value"] for item in schema}


def _auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _login_token(client: TestClient, username: str, password: str) -> str:
    resp = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200, resp.text
    return str(resp.json()["access_token"])


@pytest.fixture()
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Menyediakan TestClient FastAPI v2.0 terisolasi pada SQLite sementara per pengujian."""
    login_rate_limiter.reset()
    forgot_rate_limiter.reset()
    monkeypatch.setenv("FAIREDU_RATE_LIMIT_LOGIN_MAX", "10")
    monkeypatch.setenv("FAIREDU_RATE_LIMIT_FORGOT_MAX", "5")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-for-pytest-suite-32bytes!")

    db_file = tmp_path / "test_fairedu_v2.db"
    test_engine = backend_database.create_db_engine(f"sqlite:///{db_file}")
    monkeypatch.setattr(backend_database, "engine", test_engine)
    monkeypatch.setattr(backend_main, "engine", test_engine)
    monkeypatch.setattr(backend_seed_db, "engine", test_engine)

    with TestClient(backend_main.app) as client:
        yield client, test_engine

    test_engine.dispose()


def test_seed_idempotency_and_core_data(tmp_path: Path, api_client) -> None:
    """Seeding historis 3.630 baris dan data inti demo v2.0 harus idempoten."""
    client, _ = api_client
    db_file = tmp_path / "seed_isolated.db"
    eng = backend_database.create_db_engine(f"sqlite:///{db_file}")
    backend_database.init_db(eng)

    with Session(eng) as session:
        first_hist = seed_historical_students(session)
        second_hist = seed_historical_students(session)
        stats = get_historical_seed_stats(session)
        core_first = backend_seed_db.seed_core_data(session, predictor=backend_main.app.state.predictor)
        core_second = backend_seed_db.seed_core_data(session, predictor=backend_main.app.state.predictor)

    eng.dispose()
    assert first_hist == 3630
    assert second_hist == 0
    assert stats["total_rows"] == 3630
    assert stats["split_counts"] == {"train": 2541, "val": 544, "test": 545}
    assert core_first == {"units": 12, "periods": 1, "users": 4, "assessments": 2, "settings": 1}
    assert core_second == {"units": 0, "periods": 0, "users": 0, "assessments": 0, "settings": 0}
    assert client.get("/health").status_code == 200


def test_public_endpoints_and_unauthenticated_rejection(api_client) -> None:
    """Endpoint publik bebas auth & tidak membocorkan hash penuh; endpoint terproteksi menolak 401."""
    client, _ = api_client

    h = client.get("/health")
    assert h.status_code == 200
    h_json = h.json()
    assert h_json["status"] == "healthy"
    assert h_json["database_ok"] is True
    assert h_json["artifact_hash_valid"] is True
    assert "artifact_hash" not in h_json
    assert "python_version" not in h_json

    b = client.get("/api/v1/settings/branding")
    assert b.status_code == 200
    assert b.json()["app_name"] == "FairEdu Auditor"
    assert b.json()["logo_data_uri"].startswith("data:image/svg+xml;base64,")

    assert client.get("/api/v1/dashboard/summary").status_code == 401
    assert client.get("/api/v1/assessments").status_code == 401


def test_auth_login_rate_limit_logout_and_password_change(
    api_client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Menguji login gagal identik, rate limit, logout, change-password invalidasi JWT, dan must_change_password."""
    client, _ = api_client
    monkeypatch.setenv("FAIREDU_RATE_LIMIT_LOGIN_MAX", "4")

    r_unknown = client.post(
        "/api/v1/auth/login",
        json={"username": "tidak_ada", "password": "Password123"},
    )
    r_wrong = client.post(
        "/api/v1/auth/login",
        json={"username": "dosen_andi", "password": "SalahPassword123"},
    )
    assert r_unknown.status_code == 401
    assert r_wrong.status_code == 401
    assert r_unknown.json()["detail"] == r_wrong.json()["detail"]

    # 4 percobaan diizinkan, ke-5 terkena rate limit 429
    for _ in range(3):
        client.post(
            "/api/v1/auth/login",
            json={"username": "dosen_andi", "password": "SalahPassword123"},
        )
    r_limited = client.post(
        "/api/v1/auth/login",
        json={"username": "dosen_andi", "password": "Dosen123!"},
    )
    assert r_limited.status_code == 429

    # Login valid dengan akun lain (dosen_budi) lalu logout memutus JWT
    token_budi = _login_token(client, "dosen_budi", "Dosen123!")
    assert client.get("/api/v1/profile/me", headers=_auth_header(token_budi)).status_code == 200
    assert client.post("/api/v1/auth/logout", headers=_auth_header(token_budi)).status_code == 200
    assert client.get("/api/v1/profile/me", headers=_auth_header(token_budi)).status_code == 401

    # Admin membuat user staf baru -> wajib ganti sandi pada login pertama
    token_mgr = _login_token(client, "kaprodi_if", "Kaprodi123!")
    units = client.get("/api/v1/master/units", headers=_auth_header(token_mgr)).json()
    unit_if_id = next(u["id"] for u in units if u["code"] == "IF")

    new_staff = client.post(
        "/api/v1/manage/staff",
        headers=_auth_header(token_mgr),
        json={
            "username": "dosen_citra",
            "full_name": "Citra Dewi, M.T.",
            "unit_id": unit_if_id,
        },
    )
    assert new_staff.status_code == 201
    temp_pwd = new_staff.json()["temporary_password"]

    login_citra = client.post(
        "/api/v1/auth/login",
        json={"username": "dosen_citra", "password": temp_pwd},
    )
    assert login_citra.status_code == 200
    assert login_citra.json()["must_change_password"] is True
    token_citra_old = login_citra.json()["access_token"]

    # Diblokir di endpoint bisnis sebelum ganti sandi
    blocked = client.get("/api/v1/dashboard/summary", headers=_auth_header(token_citra_old))
    assert blocked.status_code == 403
    assert blocked.json()["detail"]["code"] == "MUST_CHANGE_PASSWORD"

    # Diizinkan ganti sandi -> token lama invalid, token baru aktif
    changed = client.post(
        "/api/v1/profile/change-password",
        headers=_auth_header(token_citra_old),
        json={"old_password": temp_pwd, "new_password": "CitraBaru2026!"},
    )
    assert changed.status_code == 200
    assert changed.json()["must_change_password"] is False
    token_citra_new = changed.json()["access_token"]

    assert client.get("/api/v1/profile/me", headers=_auth_header(token_citra_old)).status_code == 401
    assert client.get("/api/v1/dashboard/summary", headers=_auth_header(token_citra_new)).status_code == 200
    assert (
        client.patch(
            "/api/v1/profile/me",
            headers=_auth_header(token_citra_new),
            json={"full_name": "Dr. Citra Dewi"},
        ).status_code
        == 200
    )


def test_forgot_password_anti_enumeration_and_manager_reset(api_client) -> None:
    """Lupa password tidak membocorkan username dan dapat diproses oleh admin berwenang."""
    client, _ = api_client
    token_andi = _login_token(client, "dosen_andi", "Dosen123!")

    r_missing = client.post("/api/v1/auth/forgot-password", json={"username": "akun_fiktif"})
    r_real = client.post(
        "/api/v1/auth/forgot-password",
        json={"username": "dosen_andi", "note": "Lupa setelah cuti"},
    )
    assert r_missing.status_code == 200
    assert r_real.status_code == 200
    assert r_missing.json() == r_real.json()

    token_mgr = _login_token(client, "kaprodi_if", "Kaprodi123!")
    tickets = client.get(
        "/api/v1/manage/password-resets",
        headers=_auth_header(token_mgr),
    )
    assert tickets.status_code == 200
    assert len(tickets.json()) == 1
    ticket_id = tickets.json()[0]["id"]

    approved = client.patch(
        f"/api/v1/manage/password-resets/{ticket_id}",
        headers=_auth_header(token_mgr),
        json={"action": "APPROVE", "handled_note": "Sudah diverifikasi lewat telepon internal."},
    )
    assert approved.status_code == 200
    temp_pwd = approved.json()["temporary_password"]

    # Token lama dosen_andi langsung invalid
    assert client.get("/api/v1/profile/me", headers=_auth_header(token_andi)).status_code == 401

    # Login memakai sandi sementara berhasil dan memicu must_change_password
    relogin = client.post(
        "/api/v1/auth/login",
        json={"username": "dosen_andi", "password": temp_pwd},
    )
    assert relogin.status_code == 200
    assert relogin.json()["must_change_password"] is True


def test_rbac_data_isolation_and_anti_self_lockout(api_client) -> None:
    """Menguji isolasi data antar-staf, batasan manager_admin, anti self-lockout, dan revoke sessions."""
    client, _ = api_client
    token_andi = _login_token(client, "dosen_andi", "Dosen123!")
    token_budi = _login_token(client, "dosen_budi", "Dosen123!")
    token_mgr = _login_token(client, "kaprodi_if", "Kaprodi123!")
    token_sys = _login_token(client, "sysadmin", "SysAdmin123!")

    # Staff hanya melihat kasus miliknya & dashboard bebas metrik fairness/hash
    list_andi = client.get("/api/v1/assessments", headers=_auth_header(token_andi)).json()
    assert [c["case_code"] for c in list_andi["items"]] == ["DEMO-IF-001"]

    dash_andi = client.get("/api/v1/dashboard/summary", headers=_auth_header(token_andi)).json()
    for forbidden_key in ("dp_diff", "eo_tpr_diff", "artifact_hash", "gate_status"):
        assert forbidden_key not in dash_andi

    # Staff A dilarang membaca/mengubah kasus milik Staff B (403)
    assert (
        client.get("/api/v1/assessments/DEMO-SI-001", headers=_auth_header(token_andi)).status_code
        == 403
    )
    assert (
        client.patch(
            "/api/v1/assessments/DEMO-SI-001/decision",
            headers=_auth_header(token_andi),
            json={"decision": "PERLU_PENDAMPINGAN", "note": "Coba akses silang"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/v1/correction-requests",
            headers=_auth_header(token_andi),
            json={
                "case_code": "DEMO-SI-001",
                "requested_changes": {"Age at enrollment": 21},
                "reason": "Coba koreksi milik orang lain",
            },
        ).status_code
        == 403
    )

    # Staff diblokir dari area pengelola, audit, dan admin
    for path in (
        "/api/v1/audit/summary",
        "/api/v1/manage/staff",
        "/api/v1/admin/users",
        "/api/v1/reports/export?type=audit&format=csv",
    ):
        assert client.get(path, headers=_auth_header(token_andi)).status_code == 403

    # manager_admin diblokir dari /admin/* dan tidak bisa mengedit manager_admin/system_admin
    assert client.get("/api/v1/admin/users", headers=_auth_header(token_mgr)).status_code == 403
    all_users = client.get("/api/v1/admin/users", headers=_auth_header(token_sys)).json()
    sys_id = next(u["id"] for u in all_users if u["username"] == "sysadmin")
    mgr_id = next(u["id"] for u in all_users if u["username"] == "kaprodi_if")
    budi_id = next(u["id"] for u in all_users if u["username"] == "dosen_budi")

    assert (
        client.patch(
            f"/api/v1/manage/staff/{sys_id}",
            headers=_auth_header(token_mgr),
            json={"full_name": "Diretas"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/v1/manage/staff/{mgr_id}/reset-password",
            headers=_auth_header(token_mgr),
        ).status_code
        == 403
    )

    # Anti self-lockout: satu-satunya system_admin tidak bisa nonaktifkan/turunkan dirinya sendiri
    lockout_active = client.patch(
        f"/api/v1/admin/users/{sys_id}",
        headers=_auth_header(token_sys),
        json={"is_active": False},
    )
    lockout_role = client.patch(
        f"/api/v1/admin/users/{sys_id}",
        headers=_auth_header(token_sys),
        json={"role": "staff"},
    )
    assert lockout_active.status_code == 400
    assert lockout_role.status_code == 400

    # Paksa logout (revoke-sessions) oleh system_admin langsung memutus sesi budi
    assert (
        client.post(
            f"/api/v1/admin/users/{budi_id}/revoke-sessions",
            headers=_auth_header(token_sys),
        ).status_code
        == 200
    )
    assert client.get("/api/v1/profile/me", headers=_auth_header(token_budi)).status_code == 401


def test_assess_simulate_validation_followups_and_correction_workflow(api_client) -> None:
    """Menguji asesmen, simulasi tanpa DB, validasi 422, tindak lanjut, dan alur koreksi."""
    client, _ = api_client
    token_andi = _login_token(client, "dosen_andi", "Dosen123!")
    token_mgr = _login_token(client, "kaprodi_if", "Kaprodi123!")

    # Simulasi tidak menyimpan ke DB
    before_count = client.get("/api/v1/assessments", headers=_auth_header(token_andi)).json()["total"]
    sim_resp = client.post(
        "/api/v1/assess/simulate",
        headers=_auth_header(token_andi),
        json={"features": _default_features(), "top_k_shap": 4},
    )
    assert sim_resp.status_code == 200
    assert len(sim_resp.json()["top_factors"]) == 4
    after_count = client.get("/api/v1/assessments", headers=_auth_header(token_andi)).json()["total"]
    assert after_count == before_count

    # Tolak field PII/Gender dan pelanggaran aturan skema dengan HTTP 422
    bad_gender = _default_features()
    bad_gender["Gender"] = 1
    assert (
        client.post(
            "/api/v1/assess",
            headers=_auth_header(token_andi),
            json={"features": bad_gender},
        ).status_code
        == 422
    )

    bad_cross = _default_features()
    bad_cross["Curricular units 1st sem (enrolled)"] = 3
    bad_cross["Curricular units 1st sem (approved)"] = 5
    assert (
        client.post(
            "/api/v1/assess",
            headers=_auth_header(token_andi),
            json={"features": bad_cross},
        ).status_code
        == 422
    )

    # Buat kasus baru + keputusan HITL + followup
    created = client.post(
        "/api/v1/assess",
        headers=_auth_header(token_andi),
        json={"case_code": "MHS-TEST-99", "features": _default_features()},
    )
    assert created.status_code == 201
    assert created.json()["human_decision"] == "MENUNGGU_PENINJAUAN"

    dec = client.patch(
        "/api/v1/assessments/MHS-TEST-99/decision",
        headers=_auth_header(token_andi),
        json={
            "decision": "PERLU_PENDAMPINGAN",
            "note": "Dijadwalkan pertemuan perwalian pertama.",
        },
    )
    assert dec.status_code == 200
    assert dec.json()["workflow_status"] == "DALAM_PENDAMPINGAN"

    fu = client.post(
        "/api/v1/assessments/MHS-TEST-99/followups",
        headers=_auth_header(token_andi),
        json={
            "action_type": "KONSELING_AKADEMIK",
            "note": "Sesi diskusi rencana studi selesai.",
            "next_review_date": "2026-12-30",
        },
    )
    assert fu.status_code == 201
    assert len(client.get("/api/v1/assessments/MHS-TEST-99/followups", headers=_auth_header(token_andi)).json()) == 1

    # Staff mengajukan tiket koreksi -> manager_admin menyetujui & memicu re-inferensi
    corr = client.post(
        "/api/v1/correction-requests",
        headers=_auth_header(token_andi),
        json={
            "case_code": "MHS-TEST-99",
            "requested_changes": {"Tuition fees up to date": 0, "Debtor": 1},
            "reason": "Salah input status pembayaran pada formulir awal.",
        },
    )
    assert corr.status_code == 201
    ticket_id = corr.json()["id"]

    reviewed = client.patch(
        f"/api/v1/manage/correction-requests/{ticket_id}",
        headers=_auth_header(token_mgr),
        json={"status": "APPROVED", "review_note": "Disetujui sesuai data akademik."},
    )
    assert reviewed.status_code == 200
    assert reviewed.json()["status"] == "APPROVED"

    revs = client.get("/api/v1/assessments/MHS-TEST-99/revisions", headers=_auth_header(token_andi)).json()
    assert len(revs) == 1
    assert revs[0]["edit_type"] == "INPUT_CORRECTION"


def test_anti_manipulation_edit_reinference_reassign_and_archive(api_client) -> None:
    """Menguji edit kasus anti-manipulasi, re-inferensi otomatis, reassignment, dan soft-archive."""
    client, _ = api_client
    token_mgr = _login_token(client, "kaprodi_if", "Kaprodi123!")
    token_andi = _login_token(client, "dosen_andi", "Dosen123!")

    # Dilarang mengubah skor atau prediksi secara manual (extra="forbid" -> 422)
    tampered = client.put(
        "/api/v1/manage/assessments/DEMO-IF-001",
        headers=_auth_header(token_mgr),
        json={
            "features": _default_features(),
            "reason": "Coba ubah probabilitas manual",
            "risk_probability": 0.01,
        },
    )
    assert tampered.status_code == 422

    # Reason kosong ditolak 422
    no_reason = client.put(
        "/api/v1/manage/assessments/DEMO-IF-001",
        headers=_auth_header(token_mgr),
        json={"features": _default_features(), "reason": "   "},
    )
    assert no_reason.status_code == 422

    # Set keputusan awal agar bisa membuktikan reset otomatis saat prediksi berubah
    client.patch(
        "/api/v1/assessments/DEMO-IF-001/decision",
        headers=_auth_header(token_mgr),
        json={"decision": "PERLU_PENDAMPINGAN", "note": "Tinjauan awal"},
    )

    # Edit input dari profil berisiko tinggi (DEMO-IF-001) ke profil akademik sangat baik
    improved_features = {
        "Curricular units 1st sem (approved)": 6,
        "Curricular units 1st sem (grade)": 15.5,
        "Curricular units 1st sem (enrolled)": 6,
        "Curricular units 1st sem (evaluations)": 7,
        "Tuition fees up to date": 1,
        "Scholarship holder": 1,
        "Debtor": 0,
        "Admission grade": 150.0,
        "Previous qualification (grade)": 148.0,
        "Age at enrollment": 19,
    }
    edited = client.put(
        "/api/v1/manage/assessments/DEMO-IF-001",
        headers=_auth_header(token_mgr),
        json={"features": improved_features, "reason": "Koreksi transkrip resmi Semester 1"},
    )
    assert edited.status_code == 200
    ed_json = edited.json()
    assert ed_json["prediction"] == 0
    assert ed_json["risk_probability"] < 0.5
    assert ed_json["human_decision"] == "MENUNGGU_PENINJAUAN"
    assert ed_json["revision_count"] >= 1

    revs = client.get("/api/v1/assessments/DEMO-IF-001/revisions", headers=_auth_header(token_mgr)).json()
    assert revs[0]["edit_type"] == "INPUT_CORRECTION"
    assert revs[0]["before_snapshot"]["prediction"] == 1
    assert revs[0]["after_snapshot"]["prediction"] == 0

    # Reassign DEMO-IF-001 ke dosen_budi -> dosen_andi tidak boleh lagi mengaksesnya
    staff_list = client.get("/api/v1/manage/staff", headers=_auth_header(token_mgr)).json()
    budi_id = next(u["id"] for u in staff_list if u["username"] == "dosen_budi")
    reassigned = client.patch(
        "/api/v1/manage/assessments/DEMO-IF-001/assign",
        headers=_auth_header(token_mgr),
        json={"assigned_to_user_id": budi_id, "reason": "Dosen wali sebelumnya cuti"},
    )
    assert reassigned.status_code == 200
    assert (
        client.get("/api/v1/assessments/DEMO-IF-001", headers=_auth_header(token_andi)).status_code
        == 403
    )

    # Soft-archive kasus dan pulihkan kembali
    archived = client.patch(
        "/api/v1/manage/assessments/DEMO-IF-001/archive",
        headers=_auth_header(token_mgr),
        json={"is_archived": True, "reason": "Duplikasi pencatatan uji"},
    )
    assert archived.status_code == 200
    assert archived.json()["is_archived"] is True


def test_append_only_triggers_block_update_and_delete(api_client) -> None:
    """Trigger SQL wajib menggagalkan UPDATE dan DELETE langsung di audit_logs dan activity_logs."""
    client, test_engine = api_client
    token_mgr = _login_token(client, "kaprodi_if", "Kaprodi123!")
    assert client.post("/api/v1/audit/evaluate", headers=_auth_header(token_mgr)).status_code == 200

    statements = [
        "UPDATE audit_logs SET gate_status = 'DIMANIPULASI'",
        "DELETE FROM audit_logs",
        "UPDATE activity_logs SET action = 'DIMANIPULASI'",
        "DELETE FROM activity_logs",
    ]
    for sql in statements:
        with pytest.raises(DatabaseError):
            with test_engine.begin() as conn:
                conn.execute(text(sql))


def test_batch_csv_template_and_pii_rejection(api_client) -> None:
    """Unggah CSV massal wajib menolak kolom Gender/NIM dan menerima CSV 10 fitur yang valid."""
    client, _ = api_client
    token_mgr = _login_token(client, "kaprodi_if", "Kaprodi123!")

    tmpl = client.get("/api/v1/manage/assessments/batch-template", headers=_auth_header(token_mgr))
    assert tmpl.status_code == 200
    assert "Curricular units 1st sem (approved)" in tmpl.text

    # Tolak CSV berisi kolom Gender & NIM
    bad_csv = (
        "case_code,Gender,NIM,Curricular units 1st sem (approved),Curricular units 1st sem (grade),"
        "Curricular units 1st sem (enrolled),Curricular units 1st sem (evaluations),"
        "Tuition fees up to date,Scholarship holder,Debtor,Admission grade,"
        "Previous qualification (grade),Age at enrollment\n"
        "BAD-1,1,123456,5,12.0,6,8,1,0,0,125.0,130.0,20\n"
    ).encode("utf-8")
    rejected = client.post(
        "/api/v1/manage/assessments/batch-csv",
        headers=_auth_header(token_mgr),
        files={"file": ("bad.csv", bad_csv, "text/csv")},
    )
    assert rejected.status_code == 422
    codes = {err["code"] for err in rejected.json()["detail"]}
    assert "FORBIDDEN_SENSITIVE_FIELD" in codes

    # Terima CSV 2 baris valid
    good_csv = (
        "case_code,Curricular units 1st sem (approved),Curricular units 1st sem (grade),"
        "Curricular units 1st sem (enrolled),Curricular units 1st sem (evaluations),"
        "Tuition fees up to date,Scholarship holder,Debtor,Admission grade,"
        "Previous qualification (grade),Age at enrollment\n"
        "BATCH-OK-1,5,12.5,6,8,1,0,0,126.0,133.0,20\n"
        "BATCH-OK-2,1,8.0,6,5,0,0,1,115.0,118.0,25\n"
    ).encode("utf-8")
    accepted = client.post(
        "/api/v1/manage/assessments/batch-csv",
        headers=_auth_header(token_mgr),
        files={"file": ("good.csv", good_csv, "text/csv")},
    )
    assert accepted.status_code == 201
    assert accepted.json()["created_count"] == 2
    assert accepted.json()["case_codes"] == ["BATCH-OK-1", "BATCH-OK-2"]


def test_audit_master_and_reports_export(api_client) -> None:
    """Menguji endpoint audit, idempotensi evaluasi, master data, serta ekspor CSV & PDF."""
    client, _ = api_client
    token_mgr = _login_token(client, "kaprodi_if", "Kaprodi123!")

    summary = client.get("/api/v1/audit/summary", headers=_auth_header(token_mgr))
    assert summary.status_code == 200
    assert summary.json()["artifact_hash_valid"] is True
    assert set(summary.json()["model_comparison"].keys()) == {"baseline", "reweighing", "gridsearch"}

    cmp_resp = client.get("/api/v1/audit/compare", headers=_auth_header(token_mgr))
    assert cmp_resp.status_code == 200
    assert cmp_resp.json()["comparison_samples"] == []
    assert "comparison_samples.json" not in cmp_resp.json()["empty_state_explanation"]

    hist_stats = client.get("/api/v1/audit/historical-stats", headers=_auth_header(token_mgr))
    assert hist_stats.status_code == 200
    assert hist_stats.json()["total_rows"] == 3630

    ev1 = client.post("/api/v1/audit/evaluate", headers=_auth_header(token_mgr))
    ev2 = client.post("/api/v1/audit/evaluate", headers=_auth_header(token_mgr))
    assert ev1.status_code == 200 and ev1.json()["already_recorded"] is False
    assert ev2.status_code == 200 and ev2.json()["already_recorded"] is True
    assert len(client.get("/api/v1/audit/logs", headers=_auth_header(token_mgr)).json()) == 1

    # Master Unit & Periode
    new_unit = client.post(
        "/api/v1/master/units",
        headers=_auth_header(token_mgr),
        json={"code": "TI", "name": "Teknologi Informasi", "faculty": "Ilmu Komputer"},
    )
    assert new_unit.status_code == 201
    new_period = client.post(
        "/api/v1/master/periods",
        headers=_auth_header(token_mgr),
        json={"code": "2026-2", "name": "Genap 2026/2027", "is_active": True},
    )
    assert new_period.status_code == 201
    periods = client.get("/api/v1/master/periods", headers=_auth_header(token_mgr)).json()
    assert sum(1 for p in periods if p["is_active"]) == 1

    # Ekspor CSV & PDF (tanpa PII/Gender)
    for rtype in ("assessments", "audit"):
        csv_resp = client.get(
            f"/api/v1/reports/export?type={rtype}&format=csv",
            headers=_auth_header(token_mgr),
        )
        assert csv_resp.status_code == 200
        assert "NIM" not in csv_resp.text and "Gender" not in csv_resp.text

        pdf_resp = client.get(
            f"/api/v1/reports/export?type={rtype}&format=pdf",
            headers=_auth_header(token_mgr),
        )
        assert pdf_resp.status_code == 200
        assert pdf_resp.content.startswith(b"%PDF-")


def test_admin_branding_roles_activity_logs_and_system_health(api_client) -> None:
    """Menguji branding logo persisten, validasi XSS/ukuran logo, matriks role, activity logs, dan system-health."""
    client, _ = api_client
    token_sys = _login_token(client, "sysadmin", "SysAdmin123!")
    audit_expected = json.loads(Path(AUDIT_METRICS_PATH).read_text(encoding="utf-8"))

    safe_svg = base64.b64encode(
        b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><rect width="10" height="10"/></svg>'
    ).decode("ascii")
    upd = client.put(
        "/api/v1/admin/settings/branding",
        headers=_auth_header(token_sys),
        json={
            "app_name": "FairEdu Kampus Merdeka",
            "institution_name": "Universitas Islam Nusantara",
            "login_tagline": "Pendampingan akademik dini yang adil dan amanah.",
            "primary_color": "#16A34A",
            "logo_data_uri": f"data:image/svg+xml;base64,{safe_svg}",
        },
    )
    assert upd.status_code == 200
    assert client.get("/api/v1/settings/branding").json()["app_name"] == "FairEdu Kampus Merdeka"

    # Tolak SVG berbahaya (<script>) & logo > 500 KB
    xss_svg = base64.b64encode(b"<svg><script>alert(1)</script></svg>").decode("ascii")
    assert (
        client.put(
            "/api/v1/admin/settings/branding",
            headers=_auth_header(token_sys),
            json={
                "app_name": "FairEdu",
                "institution_name": "Kampus",
                "login_tagline": "Tagline valid",
                "primary_color": "#15803D",
                "logo_data_uri": f"data:image/svg+xml;base64,{xss_svg}",
            },
        ).status_code
        == 422
    )
    oversized = base64.b64encode(b"x" * (500 * 1024 + 10)).decode("ascii")
    assert (
        client.put(
            "/api/v1/admin/settings/branding",
            headers=_auth_header(token_sys),
            json={
                "app_name": "FairEdu",
                "institution_name": "Kampus",
                "login_tagline": "Tagline valid",
                "primary_color": "#15803D",
                "logo_data_uri": f"data:image/png;base64,{oversized}",
            },
        ).status_code
        == 422
    )

    roles = client.get("/api/v1/admin/roles", headers=_auth_header(token_sys))
    assert roles.status_code == 200
    assert {r["role"] for r in roles.json()} == {"staff", "manager_admin", "system_admin"}

    logs_json = client.get(
        "/api/v1/admin/activity-logs?action=BRANDING_UPDATED",
        headers=_auth_header(token_sys),
    )
    assert logs_json.status_code == 200
    assert logs_json.json()["total"] >= 1

    logs_csv = client.get(
        "/api/v1/admin/activity-logs?format=csv",
        headers=_auth_header(token_sys),
    )
    assert logs_csv.status_code == 200
    assert "BRANDING_UPDATED" in logs_csv.text

    health = client.get("/api/v1/admin/system-health", headers=_auth_header(token_sys))
    assert health.status_code == 200
    h = health.json()
    assert h["artifact_hash"] == audit_expected["artifact_hash"]
    assert h["artifact_hash_valid"] is True
    assert h["table_counts"]["historical_students"] == 3630
    assert h["table_counts"]["users"] == 4
