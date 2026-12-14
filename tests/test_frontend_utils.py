"""Pengujian utilitas pemformatan, kebersihan label UI, dan kompilasi sintaks halaman Streamlit."""

from __future__ import annotations

import json
import py_compile
import re
from pathlib import Path

from frontend import utils
from ml.config import FEATURE_SCHEMA_PATH, PROJECT_ROOT


def test_frontend_files_compile_cleanly() -> None:
    """Seluruh modul Python frontend Streamlit harus lolos py_compile tanpa syntax error."""
    targets = [
        PROJECT_ROOT / "frontend" / "__init__.py",
        PROJECT_ROOT / "frontend" / "utils.py",
        PROJECT_ROOT / "frontend" / "app.py",
        PROJECT_ROOT / "frontend" / "audit_app.py",
        PROJECT_ROOT / "frontend" / "cloud_app.py",
        PROJECT_ROOT / "frontend" / "embedded_api.py",
        PROJECT_ROOT / "frontend" / "pages" / "1_Penilaian_Kasus.py",
        PROJECT_ROOT / "frontend" / "pages" / "2_Dasbor_Audit_Etika.py",
        PROJECT_ROOT / "frontend" / "pages" / "3_Simulasi_Komparasi.py",
    ]
    for path in targets:
        assert path.exists(), f"Berkas frontend hilang: {path}"
        py_compile.compile(str(path), doraise=True)


def test_format_ci_and_clamp_prob() -> None:
    """Helper format_ci dan clamp_prob harus memformat bersih dan menjaga batas [0, 1]."""
    assert utils.format_ci(0.024583, 0.232337) == "[0.0246, 0.2323]"
    assert utils.format_ci(0.77113, 0.874388, as_pct=True) == "[77.11%, 87.44%]"
    assert utils.format_ci(None, 0.5) == "Tidak tersedia"

    assert utils.clamp_prob(-0.2) == 0.0
    assert utils.clamp_prob(0.75) == 0.75
    assert utils.clamp_prob(1.4) == 1.0


def test_format_feature_value_and_api_error() -> None:
    """Helper format_feature_value dan format_api_error menangani kategori dan error 422."""
    schema = json.loads(Path(FEATURE_SCHEMA_PATH).read_text(encoding="utf-8"))
    schema_by_name = {item["column_name"]: item for item in schema}

    assert utils.format_feature_value("Tuition fees up to date", 1, schema_by_name) == "1 (Ya / Tepat Waktu)"
    assert utils.format_feature_value("Debtor", 0, schema_by_name) == "0 (Tidak)"
    assert utils.format_feature_value("Curricular units 1st sem (approved)", 5, schema_by_name) == "5"
    assert utils.format_feature_value("Curricular units 1st sem (grade)", 12.5, schema_by_name) == "12.5"

    ml_err = utils.format_api_error(
        [{"field": "Gender", "code": "FORBIDDEN_SENSITIVE_FIELD", "message": "Dilarang."}]
    )
    assert "FORBIDDEN_SENSITIVE_FIELD" in ml_err
    assert "Gender" in ml_err

    pydantic_err = utils.format_api_error(
        [{"loc": ["body", "note"], "msg": "Field required"}]
    )
    assert "body.note" in pydantic_err


def test_format_model_label_and_operational_helpers() -> None:
    """Label model, kategori risiko, timestamp, dan baris log harus ramah pengguna."""
    assert utils.format_model_label("baseline") == "Model Standar (Baseline)"
    assert utils.format_model_label("reweighing_reg_a2.0") == "Pembobotan Data (Reweighing)"
    assert utils.format_model_label("gridsearch_9") == "Optimasi Terkendala (GridSearch)"

    assert utils.format_risk_category(1) == "Prioritas Pendampingan"
    assert utils.format_risk_category(0) == "Risiko Rendah"
    assert utils.format_timestamp("2026-12-14T17:19:46+00:00") == "15 Des 2026, 00:19 WIB"
    assert utils.format_timestamp("2026-12-14T17:19:46") == "15 Des 2026, 00:19 WIB"

    formatted_log = utils.format_audit_log_row(
        {
            "id": 1,
            "action": "AUDIT_EVALUATED",
            "artifact_hash": "d1ffa5599a584c819a773b1ac840d7e648ee356e6910e9f017fc78129dce876e",
            "case_code": None,
            "is_fallback_mode": True,
            "description": "Peninjauan Gerbang Etika tercatat untuk model 'baseline' (status=TIDAK_LOLOS_GERBANG, fallback=True).",
            "created_at": "2026-12-14T17:19:46+00:00",
        }
    )
    assert formatted_log["Model Aktif"] == "Model Standar (Baseline)"
    assert formatted_log["Status Evaluasi"] == "Tinjauan Manual Wajib"
    assert formatted_log["Referensi"] == "D1FFA559"
    assert "TIDAK_LOLOS_GERBANG" not in formatted_log["Ringkasan"]
    assert "fallback=True" not in formatted_log["Ringkasan"]


def test_frontend_ui_free_of_developer_and_cosmetic_jargon() -> None:
    """Berkas UI frontend tidak boleh lagi mengandung jargon developer atau stiker gate kosmetik."""
    forbidden_patterns = [
        r"Swagger",
        r"/docs",
        r"Gate 1",
        r"Gate 2",
        r"Gate 3",
        r"Gate 4",
        r"Al-'Adl",
        r"Hifz al-Mal",
        r"La Dharar",
        r"SHA-256 Penuh",
        r"28 Kandidat Validation",
        r"comparison_samples\.json",
        r"is_fallback_mode\s*=",
        r"TIDAK_LOLOS_GERBANG",
        r"reweighing_reg_a2\.0",
        r"Segarkan Cache",
    ]
    combined = re.compile("|".join(forbidden_patterns))
    frontend_files = list((PROJECT_ROOT / "frontend").rglob("*.py"))
    assert frontend_files, "Tidak ada berkas Python di frontend/."
    for path in frontend_files:
        text = path.read_text(encoding="utf-8")
        match = combined.search(text)
        assert match is None, f"Ditemukan teks terlarang {match.group(0)!r} pada {path}"


def test_brand_logo_assets_exist() -> None:
    """Berkas logo SVG dan PNG aplikasi harus tersedia dan terhubung ke helper."""
    assert utils.LOGO_SVG_PATH.exists()
    assert utils.LOGO_PNG_PATH.exists()
    assert utils.get_page_icon() == str(utils.LOGO_PNG_PATH)
