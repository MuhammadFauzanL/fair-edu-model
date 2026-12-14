"""Utilitas validasi CSV massal anonim serta ekspor laporan CSV & PDF."""

from __future__ import annotations

import csv
import io
from typing import Any

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from backend.config import MAX_BATCH_CSV_ROWS
from backend.models import AcademicPeriod, AcademicUnit, ActivityLog, Assessment, User
from ml.inference import (
    FORBIDDEN_SENSITIVE_KEYS,
    PayloadValidationError,
    validate_and_normalize_payload,
)

EXTRA_FORBIDDEN_CSV_HEADERS: frozenset[str] = FORBIDDEN_SENSITIVE_KEYS | frozenset(
    {
        "nama mahasiswa",
        "student id",
        "student_id",
        "phone number",
        "phone_number",
        "no. hp",
        "no hp",
        "nomor induk",
        "nim_mahasiswa",
    }
)


def _pdf_safe_text(text: Any) -> str:
    """Menormalisasi teks agar aman untuk font Latin-1 bawaan FPDF tanpa error encoding."""
    cleaned = str(text or "")
    for src, dst in (
        ("—", "-"),
        ("–", "-"),
        ("≥", ">="),
        ("≤", "<="),
        ("’", "'"),
        ("‘", "'"),
        ("“", '"'),
        ("”", '"'),
    ):
        cleaned = cleaned.replace(src, dst)
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def generate_batch_template_csv(schema: list[dict[str, Any]]) -> str:
    """Membuat template CSV berisi header case_code + 10 fitur Semester 1 dan 1 baris contoh."""
    output = io.StringIO()
    headers = ["case_code", *[item["column_name"] for item in schema]]
    writer = csv.DictWriter(output, fieldnames=headers)
    writer.writeheader()
    sample_row: dict[str, Any] = {"case_code": "MHS-BATCH-001"}
    for item in schema:
        sample_row[item["column_name"]] = item["default_value"]
    writer.writerow(sample_row)
    return output.getvalue()


def _parse_csv_cell(raw: str | None, dtype: str) -> Any:
    if raw is None:
        return None
    stripped = raw.strip()
    if stripped == "":
        return None
    lowered = stripped.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if dtype in {"int", "category"}:
        try:
            return int(stripped)
        except ValueError:
            try:
                fval = float(stripped)
                return fval
            except ValueError:
                return stripped
    try:
        return float(stripped)
    except ValueError:
        return stripped


def parse_and_validate_batch_csv(
    raw_bytes: bytes,
    schema: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Memvalidasi berkas CSV massal anonim secara ketat dan mengembalikan daftar baris ternormalisasi."""
    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise PayloadValidationError(
            [
                {
                    "field": "__file__",
                    "code": "INVALID_ENCODING",
                    "message": "Berkas CSV wajib menggunakan encoding UTF-8.",
                }
            ]
        ) from exc

    reader = csv.DictReader(io.StringIO(decoded))
    if not reader.fieldnames:
        raise PayloadValidationError(
            [
                {
                    "field": "__file__",
                    "code": "EMPTY_CSV",
                    "message": "Berkas CSV kosong atau tidak memiliki baris header.",
                }
            ]
        )

    cleaned_headers = [h.strip() for h in reader.fieldnames if h is not None]
    expected_cols = [item["column_name"] for item in schema]
    schema_by_name = {item["column_name"]: item for item in schema}
    errors: list[dict[str, Any]] = []

    for col in cleaned_headers:
        if col.lower() in EXTRA_FORBIDDEN_CSV_HEADERS:
            errors.append(
                {
                    "field": col,
                    "code": "FORBIDDEN_SENSITIVE_FIELD",
                    "message": f"Kolom sensitif/PII '{col}' dilarang berada dalam unggahan CSV anonim.",
                }
            )

    allowed_cols = set(expected_cols) | {"case_code"}
    for col in cleaned_headers:
        if col.lower() not in EXTRA_FORBIDDEN_CSV_HEADERS and col not in allowed_cols:
            errors.append(
                {
                    "field": col,
                    "code": "UNKNOWN_COLUMN",
                    "message": f"Kolom '{col}' tidak dikenal dalam skema 10 fitur Semester 1.",
                }
            )

    missing_cols = [col for col in expected_cols if col not in cleaned_headers]
    for col in missing_cols:
        errors.append(
            {
                "field": col,
                "code": "MISSING_COLUMN",
                "message": f"Kolom wajib '{col}' tidak ditemukan pada header CSV.",
            }
        )

    if errors:
        raise PayloadValidationError(errors)

    rows_raw = list(reader)
    if not rows_raw:
        raise PayloadValidationError(
            [
                {
                    "field": "__file__",
                    "code": "NO_DATA_ROWS",
                    "message": "Berkas CSV tidak berisi baris data mahasiswa.",
                }
            ]
        )
    if len(rows_raw) > MAX_BATCH_CSV_ROWS:
        raise PayloadValidationError(
            [
                {
                    "field": "__file__",
                    "code": "MAX_ROWS_EXCEEDED",
                    "message": f"Maksimal {MAX_BATCH_CSV_ROWS} baris mahasiswa per unggahan massal.",
                }
            ]
        )

    parsed_rows: list[dict[str, Any]] = []
    for idx, raw_row in enumerate(rows_raw, start=2):
        row_clean = {k.strip(): v for k, v in raw_row.items() if k is not None}
        raw_case_code = (row_clean.get("case_code") or "").strip() or None
        feature_payload = {
            col: _parse_csv_cell(row_clean.get(col), schema_by_name[col]["dtype"])
            for col in expected_cols
        }
        try:
            normalized = validate_and_normalize_payload(
                feature_payload,
                schema,
                enforce_schema_bounds=True,
            )
            parsed_rows.append(
                {
                    "row_number": idx,
                    "case_code": raw_case_code,
                    "features": normalized,
                }
            )
        except PayloadValidationError as exc:
            for err in exc.errors:
                errors.append(
                    {
                        "field": f"baris {idx}: {err['field']}",
                        "code": err["code"],
                        "message": err["message"],
                    }
                )

    if errors:
        raise PayloadValidationError(errors[:25])
    return parsed_rows


def export_assessments_csv(
    rows: list[Assessment],
    *,
    unit_map: dict[int, AcademicUnit],
    period_map: dict[int, AcademicPeriod],
    user_map: dict[int, User],
) -> bytes:
    """Mengekspor rekap pendampingan anonim ke CSV (tanpa PII dan tanpa atribut Gender)."""
    buf = io.StringIO()
    fieldnames = [
        "case_code",
        "unit_code",
        "unit_name",
        "period_name",
        "assigned_to",
        "risk_probability",
        "risk_label",
        "human_decision",
        "workflow_status",
        "revision_count",
        "is_archived",
        "created_at",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        unit = unit_map.get(row.unit_id)
        period = period_map.get(row.period_id)
        assignee = user_map.get(row.assigned_to_user_id)
        writer.writerow(
            {
                "case_code": row.case_code,
                "unit_code": unit.code if unit else "",
                "unit_name": unit.name if unit else "",
                "period_name": period.name if period else "",
                "assigned_to": assignee.full_name if assignee else "",
                "risk_probability": f"{row.risk_probability:.4f}",
                "risk_label": row.risk_label,
                "human_decision": row.human_decision,
                "workflow_status": row.workflow_status,
                "revision_count": row.revision_count,
                "is_archived": "Ya" if row.is_archived else "Tidak",
                "created_at": row.created_at.isoformat(),
            }
        )
    return buf.getvalue().encode("utf-8-sig")


def export_assessments_pdf(
    rows: list[Assessment],
    *,
    unit_map: dict[int, AcademicUnit],
    period_map: dict[int, AcademicPeriod],
    user_map: dict[int, User],
    title_subtitle: str = "Rekapitulasi Kasus Pendampingan Mahasiswa (Anonim)",
) -> bytes:
    """Mengekspor rekap pendampingan anonim menjadi laporan PDF siap cetak."""
    pdf = FPDF(orientation="L", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 9, _pdf_safe_text("FairEdu Auditor - Laporan Pendampingan Mahasiswa"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, _pdf_safe_text(title_subtitle), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    high_risk = sum(1 for r in rows if r.prediction == 1)
    pending = sum(1 for r in rows if r.human_decision == "MENUNGGU_PENINJAUAN")
    pdf.cell(
        0,
        6,
        _pdf_safe_text(
            f"Total Kasus: {len(rows)} | Prioritas Risiko Tinggi: {high_risk} | Menunggu Keputusan: {pending}"
        ),
        new_x=XPos.LMARGIN, new_y=YPos.NEXT,
    )
    pdf.ln(3)

    headers = [
        ("Kode Kasus", 36),
        ("Unit/Prodi", 48),
        ("Periode", 34),
        ("Dosen Wali", 44),
        ("Risiko", 22),
        ("Keputusan", 48),
        ("Status Alur", 38),
    ]
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(236, 253, 243)
    for label, width in headers:
        pdf.cell(width, 8, _pdf_safe_text(label), border=1, fill=True)
    pdf.ln()

    pdf.set_font("Helvetica", "", 8)
    for row in rows[:250]:
        unit = unit_map.get(row.unit_id)
        period = period_map.get(row.period_id)
        assignee = user_map.get(row.assigned_to_user_id)
        vals = [
            (row.case_code, 36),
            (unit.name[:24] if unit else "-", 48),
            (period.code if period else "-", 34),
            ((assignee.full_name[:22] if assignee else "-"), 44),
            (f"{row.risk_probability * 100:.1f}%", 22),
            (row.human_decision, 48),
            (row.workflow_status, 38),
        ]
        for text_val, width in vals:
            pdf.cell(width, 7, _pdf_safe_text(text_val), border=1)
        pdf.ln()

    return bytes(pdf.output())


def export_audit_csv(audit_metrics: dict[str, Any]) -> bytes:
    """Mengekspor ringkasan perbandingan 3 model dan pemerataan antar-gender ke CSV."""
    buf = io.StringIO()
    fieldnames = [
        "skenario",
        "model_id",
        "accuracy",
        "precision_dropout",
        "recall_dropout",
        "f1_score",
        "caseload_pct",
        "eo_tpr_diff",
        "dp_diff",
        "disparate_impact",
        "max_tpr_drop",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    comparison = audit_metrics.get("model_comparison", {})
    for key in ("baseline", "reweighing", "gridsearch"):
        item = comparison.get(key)
        if not item:
            continue
        writer.writerow(
            {
                "skenario": key,
                "model_id": item.get("model_id", key),
                "accuracy": f"{float(item.get('accuracy', 0.0)):.4f}",
                "precision_dropout": f"{float(item.get('precision_dropout', 0.0)):.4f}",
                "recall_dropout": f"{float(item.get('recall_dropout', 0.0)):.4f}",
                "f1_score": f"{float(item.get('f1_score', 0.0)):.4f}",
                "caseload_pct": f"{float(item.get('caseload_pct', 0.0)):.4f}",
                "eo_tpr_diff": f"{float(item.get('eo_tpr_diff', 0.0)):.4f}",
                "dp_diff": f"{float(item.get('dp_diff', 0.0)):.4f}",
                "disparate_impact": f"{float(item.get('disparate_impact', 0.0)):.4f}",
                "max_tpr_drop": f"{float(item.get('max_tpr_drop', 0.0)):.4f}",
            }
        )
    return buf.getvalue().encode("utf-8-sig")


def export_audit_pdf(audit_metrics: dict[str, Any]) -> bytes:
    """Mengekspor ringkasan evaluasi model & pemerataan ke PDF siap rapat program studi."""
    pdf = FPDF(orientation="L", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 9, _pdf_safe_text("FairEdu Auditor - Laporan Evaluasi & Pemerataan Model"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    mode_label = (
        "Tinjauan Manual Wajib" if audit_metrics.get("is_fallback_mode") else "Pendukung Keputusan Aktif"
    )
    pdf.cell(
        0,
        6,
        _pdf_safe_text(
            f"Model Aktif: {audit_metrics.get('active_model_name')} | Mode Layanan: {mode_label}"
        ),
        new_x=XPos.LMARGIN, new_y=YPos.NEXT,
    )
    pdf.cell(
        0,
        6,
        _pdf_safe_text(
            f"KPI Aktif -> Akurasi: {float(audit_metrics.get('accuracy', 0))*100:.2f}% | "
            f"Recall: {float(audit_metrics.get('recall_dropout', 0))*100:.2f}% | "
            f"Precision: {float(audit_metrics.get('precision_dropout', 0))*100:.2f}% | "
            f"Selisih Deteksi Gender: {float(audit_metrics.get('eo_tpr_diff', 0)):.4f}"
        ),
        new_x=XPos.LMARGIN, new_y=YPos.NEXT,
    )
    pdf.ln(3)

    cols = [
        ("Skenario", 34),
        ("Akurasi", 26),
        ("Precision", 26),
        ("Recall", 26),
        ("F1-Score", 26),
        ("EO TPR Diff", 30),
        ("DP Diff", 28),
        ("Disparate Impact", 34),
        ("Max TPR Drop", 32),
    ]
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(236, 253, 243)
    for label, width in cols:
        pdf.cell(width, 8, _pdf_safe_text(label), border=1, fill=True)
    pdf.ln()

    pdf.set_font("Helvetica", "", 9)
    comparison = audit_metrics.get("model_comparison", {})
    for key in ("baseline", "reweighing", "gridsearch"):
        item = comparison.get(key)
        if not item:
            continue
        vals = [
            (key, 34),
            (f"{float(item.get('accuracy', 0))*100:.2f}%", 26),
            (f"{float(item.get('precision_dropout', 0))*100:.2f}%", 26),
            (f"{float(item.get('recall_dropout', 0))*100:.2f}%", 26),
            (f"{float(item.get('f1_score', 0))*100:.2f}%", 26),
            (f"{float(item.get('eo_tpr_diff', 0)):.4f}", 30),
            (f"{float(item.get('dp_diff', 0)):.4f}", 28),
            (f"{float(item.get('disparate_impact', 0)):.4f}", 34),
            (f"{float(item.get('max_tpr_drop', 0)):.4f}", 32),
        ]
        for text_val, width in vals:
            pdf.cell(width, 7, _pdf_safe_text(text_val), border=1)
        pdf.ln()

    return bytes(pdf.output())


def export_activity_logs_csv(
    rows: list[ActivityLog],
    *,
    user_map: dict[int, User],
) -> bytes:
    """Mengekspor jejak aktivitas sistem (append-only) ke format CSV."""
    buf = io.StringIO()
    fieldnames = [
        "id",
        "created_at",
        "actor_username",
        "actor_name",
        "actor_role",
        "action",
        "target_type",
        "target_id",
        "ip_address",
        "metadata_json",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        actor = user_map.get(row.actor_user_id) if row.actor_user_id is not None else None
        writer.writerow(
            {
                "id": row.id,
                "created_at": row.created_at.isoformat(),
                "actor_username": actor.username if actor else "",
                "actor_name": actor.full_name if actor else "",
                "actor_role": row.actor_role,
                "action": row.action,
                "target_type": row.target_type or "",
                "target_id": row.target_id or "",
                "ip_address": row.ip_address or "",
                "metadata_json": row.metadata_json,
            }
        )
    return buf.getvalue().encode("utf-8-sig")
