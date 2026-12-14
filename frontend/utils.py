"""Utilitas bersama, klien API, pemformatan metrik, dan komponen portal akademik."""

from __future__ import annotations

import html
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_BASE_URL: str = os.getenv("FAIREDU_API_URL", "http://127.0.0.1:8000").rstrip("/")
WIB_TZ: timezone = timezone(timedelta(hours=7))
ASSETS_DIR: Path = Path(__file__).resolve().parent / "assets"
LOGO_SVG_PATH: Path = ASSETS_DIR / "logo.svg"
LOGO_PNG_PATH: Path = ASSETS_DIR / "logo.png"

PLOTLY_FONT: dict[str, str] = {"family": "Poppins, sans-serif", "color": "#1E293B"}

MONTH_ID_SHORT: dict[int, str] = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "Mei",
    6: "Jun",
    7: "Jul",
    8: "Agu",
    9: "Sep",
    10: "Okt",
    11: "Nov",
    12: "Des",
}

SHORT_LABELS: dict[str, str] = {
    "Curricular units 1st sem (enrolled)": "Mata Kuliah Diambil (Sem 1)",
    "Curricular units 1st sem (approved)": "Mata Kuliah Lulus (Sem 1)",
    "Curricular units 1st sem (grade)": "Rata-rata Nilai Sem 1 (0–20)",
    "Curricular units 1st sem (evaluations)": "Jumlah Evaluasi / Ujian (Sem 1)",
    "Tuition fees up to date": "Pembayaran Biaya Kuliah Tepat Waktu",
    "Scholarship holder": "Penerima Beasiswa",
    "Debtor": "Status Tunggakan",
    "Admission grade": "Nilai Ujian Masuk (0–200)",
    "Previous qualification (grade)": "Nilai Pendidikan Sebelumnya (0–200)",
    "Age at enrollment": "Usia Saat Pendaftaran (Tahun)",
}

MODEL_LABELS: dict[str, str] = {
    "baseline": "Model Standar (Baseline)",
    "reweighing": "Pembobotan Data (Reweighing)",
    "reweighing_std": "Pembobotan Data Standar",
    "gridsearch": "Optimasi Terkendala (GridSearch)",
}

MODEL_COLORS: dict[str, str] = {
    "Model Standar (Baseline)": "#94A3B8",
    "Pembobotan Data (Reweighing)": "#34D399",
    "Optimasi Terkendala (GridSearch)": "#15803D",
}

DECISION_LABELS: dict[str, str] = {
    "MENUNGGU_PENINJAUAN": "Menunggu Peninjauan",
    "PERLU_PENDAMPINGAN": "Perlu Pendampingan",
    "PERLU_EVALUASI_LANJUT": "Perlu Evaluasi Lanjut",
    "TIDAK_PERLU_PENDAMPINGAN": "Tidak Perlu Pendampingan",
}

DIRECTION_LABELS: dict[str, str] = {
    "meningkatkan_risiko": "Mendorong Risiko Lebih Tinggi",
    "menurunkan_risiko": "Membantu Menurunkan Risiko",
    "netral": "Netral",
}


def format_model_label(name: str) -> str:
    """Memformat ID model internal menjadi label operasional ramah pembaca."""
    if name in MODEL_LABELS:
        return MODEL_LABELS[name]
    if name.startswith("reweighing_reg_a"):
        return "Pembobotan Data (Reweighing)"
    if name.startswith("gridsearch_"):
        return "Optimasi Terkendala (GridSearch)"
    return name.replace("_", " ").title()


def format_risk_category(prediction: int) -> str:
    """Mengubah prediksi biner menjadi kategori operasional ramah dosen wali."""
    return "Prioritas Pendampingan" if int(prediction) == 1 else "Risiko Rendah"


def format_timestamp(iso_str: str | None) -> str:
    """Mengubah string ISO-8601 UTC menjadi Waktu Jakarta (WIB / UTC+7) yang ramah baca."""
    if not iso_str:
        return "-"
    cleaned = str(iso_str).strip()
    try:
        dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
    except ValueError:
        return cleaned[:16].replace("T", " ")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt_wib = dt.astimezone(WIB_TZ)
    month_label = MONTH_ID_SHORT.get(dt_wib.month, str(dt_wib.month))
    return f"{dt_wib.day:02d} {month_label} {dt_wib.year}, {dt_wib.hour:02d}:{dt_wib.minute:02d} WIB"


def _sanitize_audit_description(text: str) -> str:
    """Membersihkan teks catatan evaluasi dari backend agar ramah dibaca user."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return "-"
    for token, label in DECISION_LABELS.items():
        cleaned = cleaned.replace(token, label)
    cleaned = re.sub(r"status=[A-Z_]+,\s*", "", cleaned)
    cleaned = cleaned.replace("fallback=True", "mode tinjauan manual wajib")
    cleaned = cleaned.replace("fallback=False", "mode pendukung keputusan aktif")
    cleaned = re.sub(r"Peninjauan Gerbang Etika", "Pencatatan evaluasi model", cleaned)
    return cleaned


def format_audit_log_row(
    row: dict[str, Any],
    *,
    active_model_name: str = "baseline",
) -> dict[str, str]:
    """Mengubah satu baris log evaluasi backend menjadi baris tabel ramah pengguna."""
    action_labels = {
        "ASSESSMENT_CREATED": "Penilaian Mahasiswa",
        "HUMAN_DECISION_UPDATED": "Keputusan Dosen Wali",
        "AUDIT_EVALUATED": "Pencatatan Evaluasi Model",
    }
    raw_action = str(row.get("action", ""))
    is_fb = row.get("is_fallback_mode")
    if is_fb is True:
        eval_status = "Tinjauan Manual Wajib"
    elif is_fb is False:
        eval_status = "Pendukung Keputusan Aktif"
    else:
        eval_status = "-"

    raw_hash = str(row.get("artifact_hash") or "").strip()
    ref_code = raw_hash[:8].upper() if raw_hash else "-"

    return {
        "Waktu": format_timestamp(row.get("created_at")),
        "Aktivitas": action_labels.get(raw_action, raw_action.replace("_", " ").title()),
        "Model Aktif": format_model_label(active_model_name),
        "Status Evaluasi": eval_status,
        "Kode Kasus": str(row.get("case_code") or "-"),
        "Ringkasan": _sanitize_audit_description(str(row.get("description") or "-")),
        "Referensi": ref_code,
    }


def clamp_prob(value: float) -> float:
    """Membatasi nilai probabilitas agar selalu aman di rentang [0.0, 1.0]."""
    return max(0.0, min(1.0, float(value)))


def format_ci(
    low: float | None,
    high: float | None,
    *,
    as_pct: bool = False,
) -> str:
    """Memformat interval kepercayaan 95% menjadi string rapi (bukan float mentah)."""
    if low is None or high is None:
        return "Tidak tersedia"
    if as_pct:
        return f"[{float(low) * 100:.2f}%, {float(high) * 100:.2f}%]"
    return f"[{float(low):.4f}, {float(high):.4f}]"


def format_feature_value(
    column_name: str,
    value: Any,
    schema_by_name: dict[str, dict[str, Any]],
) -> str:
    """Memformat nilai fitur input secara ramah baca (termasuk opsi kategorikal)."""
    spec = schema_by_name.get(column_name, {})
    dtype = spec.get("dtype")
    if dtype == "category":
        try:
            int_val = int(value)
        except (TypeError, ValueError):
            return str(value)
        for opt in spec.get("options") or []:
            if int(opt["value"]) == int_val:
                return f"{int_val} ({opt['label']})"
        return str(int_val)
    if dtype == "int":
        try:
            return str(int(value))
        except (TypeError, ValueError):
            return str(value)
    try:
        num = float(value)
        if num.is_integer():
            return f"{num:.1f}"
        return f"{num:.4f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return str(value)


def format_api_error(detail: Any) -> str:
    """Mengubah objek error API (termasuk PayloadValidationError 422) menjadi pesan jelas."""
    if isinstance(detail, list):
        lines: list[str] = []
        for item in detail:
            if isinstance(item, dict):
                if {"field", "code", "message"}.issubset(item.keys()):
                    lines.append(f"- **{item['field']}** (`{item['code']}`): {item['message']}")
                elif {"loc", "msg"}.issubset(item.keys()):
                    loc = ".".join(str(part) for part in item["loc"])
                    lines.append(f"- **{loc}**: {item['msg']}")
                else:
                    lines.append(f"- {item}")
            else:
                lines.append(f"- {item}")
        return "\n".join(lines)
    return str(detail)


def get_api_base_url() -> str:
    """Mengambil base URL FastAPI (eksternal atau embedded server untuk Streamlit Cloud)."""
    from frontend.embedded_api import resolve_api_base_url

    return resolve_api_base_url(API_BASE_URL)


def api_request(method: str, path: str, **kwargs: Any) -> tuple[Any | None, str | None]:
    """Mengirim permintaan HTTP ke FastAPI dan mengembalikan tuple (data, pesan_error)."""
    try:
        base_url = get_api_base_url()
    except Exception:
        return None, "Layanan penilaian sedang disiapkan atau tidak dapat dihubungi. Silakan muat ulang halaman."
    url = f"{base_url}{path}"
    kwargs.setdefault("timeout", 30)
    try:
        response = requests.request(method, url, **kwargs)
        response.raise_for_status()
        return response.json(), None
    except requests.HTTPError as exc:
        detail: Any = str(exc)
        if exc.response is not None:
            try:
                body = exc.response.json()
                detail = body.get("detail", detail)
            except ValueError:
                detail = exc.response.text or detail
        return None, format_api_error(detail)
    except (requests.RequestException, ValueError):
        return None, "Layanan penilaian sedang tidak dapat dihubungi. Silakan coba beberapa saat lagi."


@st.cache_data(ttl=60, show_spinner=False)
def fetch_health() -> tuple[dict[str, Any] | None, str | None]:
    """Mengambil status kesehatan layanan FastAPI (di-cache 60 detik)."""
    return api_request("GET", "/health")


@st.cache_data(ttl=60, show_spinner=False)
def fetch_schema() -> tuple[dict[str, Any] | None, str | None]:
    """Mengambil skema 10 fitur Semester 1 (di-cache 60 detik)."""
    return api_request("GET", "/api/v1/schema")


@st.cache_data(ttl=60, show_spinner=False)
def fetch_audit_summary() -> tuple[dict[str, Any] | None, str | None]:
    """Mengambil ringkasan audit dan performa evaluasi (di-cache 60 detik)."""
    return api_request("GET", "/api/v1/audit/summary")


@st.cache_data(ttl=60, show_spinner=False)
def fetch_audit_compare() -> tuple[dict[str, Any] | None, str | None]:
    """Mengambil perbandingan 3 model dan profil dampak (di-cache 60 detik)."""
    return api_request("GET", "/api/v1/audit/compare")


def post_assessment(payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Mengirim payload asesmen kasus baru ke backend FastAPI."""
    return api_request("POST", "/api/v1/assess", json=payload)


def fetch_assessments(decision: str | None = None) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Mengambil daftar riwayat asesmen langsung dari backend tanpa cache."""
    params: dict[str, Any] = {"limit": 200}
    if decision and decision != "SEMUA":
        params["decision"] = decision
    return api_request("GET", "/api/v1/assessments", params=params)


def patch_decision(
    case_code: str,
    decision: str,
    note: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Memperbarui keputusan dosen wali pada suatu kode kasus."""
    return api_request(
        "PATCH",
        f"/api/v1/assessments/{case_code}/decision",
        json={"decision": decision, "note": note},
    )


def post_audit_evaluate() -> tuple[dict[str, Any] | None, str | None]:
    """Mencatat evaluasi model ke log secara idempoten."""
    return api_request("POST", "/api/v1/audit/evaluate")


def fetch_audit_logs() -> tuple[list[dict[str, Any]] | None, str | None]:
    """Mengambil riwayat evaluasi sistem langsung dari backend tanpa cache."""
    return api_request("GET", "/api/v1/audit/logs", params={"limit": 200})


def inject_styles() -> None:
    """Menyuntikkan CSS bersih gaya portal operasional modern dengan tipografi Poppins."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

        html,
        body,
        [data-testid="stAppViewContainer"],
        [data-testid="stSidebar"],
        .stMarkdown,
        button,
        input,
        select,
        textarea,
        h1,
        h2,
        h3,
        h4,
        p,
        label {
            font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        [data-testid="stHeader"] {
            background-color: #FFFFFF;
            border-bottom: 1px solid #E5E7EB;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.25rem;
            max-width: 1260px;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E5E7EB;
        }
        [data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {
            border-radius: 8px;
            padding: 7px 12px;
            margin-bottom: 3px;
            color: #475569;
            border: 1px solid transparent;
            transition: background-color 0.15s ease, color 0.15s ease;
        }
        [data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover {
            background-color: #F8FAFC;
            color: #1E293B;
        }
        [data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"] {
            background-color: #ECFDF3;
            color: #15803D;
            font-weight: 600;
            border: 1px solid #BBF7D0;
            border-left: 3px solid #15803D;
        }
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.84rem;
            color: #64748B;
            font-weight: 500;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border-color: #E5E7EB;
            border-radius: 12px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        [data-baseweb="tab-list"] {
            border-bottom: 1px solid #E5E7EB;
            gap: 18px;
        }
        [data-baseweb="tab"] {
            color: #64748B;
            font-weight: 500;
            padding-left: 2px;
            padding-right: 2px;
        }
        [data-baseweb="tab"][aria-selected="true"] {
            color: #15803D;
            font-weight: 600;
        }
        button[kind="primary"] {
            background-color: #15803D;
            border-color: #15803D;
            color: #FFFFFF;
            border-radius: 8px;
            font-weight: 500;
        }
        button[kind="primary"]:hover {
            background-color: #166534;
            border-color: #166534;
        }
        button[kind="secondary"],
        [data-testid="stPopover"] > div > button {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            color: #334155;
            border-radius: 8px;
            font-weight: 500;
        }
        button[kind="secondary"]:hover,
        [data-testid="stPopover"] > div > button:hover {
            background-color: #F8FAFC;
            border-color: #CBD5E1;
            color: #1E293B;
        }
        [data-testid="stAlert"] {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 10px;
            color: #1E293B;
        }
        .page-header {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            padding-bottom: 14px;
            margin-bottom: 18px;
            border-bottom: 1px solid #E5E7EB;
        }
        .page-title {
            margin: 0;
            font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
            font-size: 1.68rem;
            font-weight: 700;
            color: #1E293B;
            line-height: 1.25;
        }
        .page-subtitle {
            margin: 4px 0 0 0;
            font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
            font-size: 0.92rem;
            color: #64748B;
        }
        .pill-pass {
            display: inline-flex;
            align-items: center;
            font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
            background: #ECFDF3;
            color: #15803D;
            border: 1px solid #BBF7D0;
            padding: 6px 13px;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.81rem;
            white-space: nowrap;
        }
        .pill-warn {
            display: inline-flex;
            align-items: center;
            font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
            background: #F8FAFC;
            color: #334155;
            border: 1px solid #E2E8F0;
            border-left: 3px solid #15803D;
            padding: 6px 13px;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.81rem;
            white-space: nowrap;
        }
        .sidebar-brand-row {
            display: flex;
            flex-direction: column;
            align-items: flex-start;
            gap: 8px;
        }
        .sidebar-logo-wrap {
            flex-shrink: 0;
            width: 44px;
            height: 44px;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .sidebar-logo-wrap svg {
            width: 44px;
            height: 44px;
            display: block;
        }
        .sidebar-brand {
            font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
            font-size: 1.15rem;
            font-weight: 700;
            color: #15803D;
            margin: 0 0 2px 0;
            line-height: 1.2;
        }
        .sidebar-brand-sub {
            font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
            font-size: 0.78rem;
            color: #64748B;
            margin: 0;
            line-height: 1.35;
        }
        .sidebar-group-label {
            font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
            font-size: 0.71rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748B;
            margin: 12px 0 6px 0;
        }
        .status-box-warn {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 3px solid #15803D;
            border-radius: 10px;
            padding: 11px 13px;
            margin: 10px 0 12px 0;
            font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        .status-box-ok {
            background: #ECFDF3;
            border: 1px solid #BBF7D0;
            border-radius: 10px;
            padding: 11px 13px;
            margin: 10px 0 12px 0;
            font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        .status-box-title {
            font-size: 0.82rem;
            font-weight: 600;
            color: #1E293B;
            margin: 0 0 4px 0;
        }
        .status-box-desc {
            font-size: 0.76rem;
            color: #64748B;
            margin: 0;
            line-height: 1.45;
        }
        .form-section-title {
            font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
            font-size: 0.94rem;
            font-weight: 600;
            color: #1E293B;
            margin: 10px 0 8px 0;
            padding-bottom: 4px;
            border-bottom: 1px solid #E5E7EB;
        }
        .risk-badge-high {
            display: inline-block;
            background: #FEF2F2;
            color: #B91C1C;
            border: 1px solid #FECACA;
            border-radius: 999px;
            padding: 4px 12px;
            font-size: 0.82rem;
            font-weight: 600;
        }
        .risk-badge-low {
            display: inline-block;
            background: #ECFDF3;
            color: #15803D;
            border: 1px solid #BBF7D0;
            border-radius: 999px;
            padding: 4px 12px;
            font-size: 0.82rem;
            font-weight: 600;
        }
        .risk-bar-track {
            width: 100%;
            height: 10px;
            background: #E5E7EB;
            border-radius: 999px;
            overflow: hidden;
            margin: 10px 0 14px 0;
        }
        .risk-bar-fill {
            height: 100%;
            border-radius: 999px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def is_decision_support_active(summary: dict[str, Any]) -> bool:
    """Menentukan apakah mode pendukung keputusan aktif penuh tanpa tinjauan manual wajib."""
    return (not bool(summary.get("is_fallback_mode", True))) and (
        str(summary.get("gate_status", "")) == "MEMENUHI_AMBANG"
    )


def require_backend_data() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """Memuat data dasar summary, schema, dan health atau berhenti rapi jika layanan mati."""
    summary, sum_err = fetch_audit_summary()
    schema, sch_err = fetch_schema()
    health, _ = fetch_health()

    if sum_err or sch_err or summary is None or schema is None:
        st.error(sum_err or sch_err or "Gagal memuat data awal dari layanan penilaian.")
        st.info("Pastikan layanan backend FairEdu Auditor sedang berjalan lalu muat ulang halaman ini.")
        if st.button("Sambungkan Ulang"):
            st.cache_data.clear()
            st.rerun()
        st.stop()

    return summary, schema, health


def render_page_header(
    title: str,
    subtitle: str,
    summary: dict[str, Any],
    *,
    mode: str = "operational",
) -> None:
    """Menampilkan header halaman ringkas dan bersih tanpa badge berulang."""
    del summary, mode  # Dipertahankan untuk kompatibilitas panggilan halaman.
    st.markdown(
        f"""
        <div class="page-header">
            <div>
                <h1 class="page-title">{html.escape(title)}</h1>
                <p class="page-subtitle">{html.escape(subtitle)}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_ethics_banner(summary: dict[str, Any]) -> None:
    """Menampilkan banner status operasional satu baris berbahasa awam."""
    if is_decision_support_active(summary):
        st.success(
            "Mode Pendukung Keputusan Aktif — estimasi risiko membantu prioritas pendampingan "
            "dengan keputusan akhir tetap di tangan dosen wali."
        )
    else:
        st.info(
            "Mode Tinjauan Manual Wajib — sistem menampilkan estimasi awal sehingga "
            "keputusan pendampingan sepenuhnya ditetapkan oleh dosen wali."
        )


def get_page_icon() -> str | None:
    """Mengembalikan path PNG logo aplikasi sebagai favicon tab browser jika tersedia."""
    return str(LOGO_PNG_PATH) if LOGO_PNG_PATH.exists() else None


def _load_inline_logo_svg() -> str:
    """Membaca SVG logo hijau FairEdu Auditor berukuran 40x40 untuk header sidebar."""
    if not LOGO_SVG_PATH.exists():
        return ""
    svg_text = LOGO_SVG_PATH.read_text(encoding="utf-8").strip()
    return svg_text


def render_sidebar_status(
    summary: dict[str, Any],
    health: dict[str, Any] | None = None,
    *,
    portal: str = "operational",
) -> None:
    """Menampilkan identitas portal, navigasi sesuai portal standalone, dan informasi ringkas sistem."""
    del summary, health  # Informasi detail tetap tersedia pada popover dan halaman evaluasi.
    logo_svg = _load_inline_logo_svg()
    is_audit_portal = portal == "audit"
    portal_subtitle = (
        "Portal Evaluasi &amp; Audit Model"
        if is_audit_portal
        else "Portal Pendampingan Mahasiswa"
    )

    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-brand-row">
                <div class="sidebar-logo-wrap">{logo_svg}</div>
                <div>
                    <p class="sidebar-brand">FairEdu Auditor</p>
                    <p class="sidebar-brand-sub">{portal_subtitle}</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        if is_audit_portal:
            st.markdown('<p class="sidebar-group-label">Evaluasi Lembaga / Prodi</p>', unsafe_allow_html=True)
            st.page_link("pages/2_Dasbor_Audit_Etika.py", label="Evaluasi & Perbandingan Model")
            st.page_link("pages/3_Simulasi_Komparasi.py", label="Dampak Mitigasi & Riwayat")
        else:
            st.markdown('<p class="sidebar-group-label">Layanan Dosen Wali</p>', unsafe_allow_html=True)
            st.page_link("app.py", label="Beranda")
            st.page_link("pages/1_Penilaian_Kasus.py", label="Penilaian Mahasiswa")

        st.divider()

        with st.popover("Tentang & Batasan Sistem", width="stretch"):
            st.markdown(
                """
                1. **Privasi:** Formulir tidak mencatat Nama, NIM, maupun Jenis Kelamin mahasiswa.
                2. **Batasan data:** Model dilatih pada data pendidikan tinggi publik Portugal (UCI 697) sebagai prototipe sehingga membutuhkan kalibrasi lokal sebelum digunakan penuh di kampus Indonesia.
                3. **Peran manusia:** Hasil sistem bersifat alat bantu peninjauan, bukan keputusan otomatis.
                """
            )


def render_risk_bar(prob: float, prediction: int) -> None:
    """Merender batang indikator persentase risiko dengan warna adaptif."""
    safe_prob = clamp_prob(prob)
    pct_width = round(safe_prob * 100.0, 2)
    fill_color = "#DC2626" if (int(prediction) == 1 or safe_prob >= 0.5) else "#15803D"
    st.markdown(
        f"""
        <div class="risk-bar-track">
            <div class="risk-bar-fill" style="width: {pct_width}%; background: {fill_color};"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_shap_explanation(
    top_factors: list[dict[str, Any]],
    schema_by_name: dict[str, dict[str, Any]],
    *,
    expanded_table: bool = False,
) -> None:
    """Menampilkan grafik horizontal faktor utama penentu skor beserta penjelasan sederhana."""
    if not top_factors:
        st.info("Rincian faktor penentu belum tersedia untuk kasus ini.")
        return

    rows: list[dict[str, Any]] = []
    for item in top_factors:
        col_name = str(item.get("feature", ""))
        label_short = SHORT_LABELS.get(
            col_name,
            str(item.get("label_id") or schema_by_name.get(col_name, {}).get("label_id") or col_name),
        )
        raw_val = item.get("feature_value")
        shap_val = float(item.get("shap_value", 0.0))
        raw_dir = str(item.get("direction", "netral"))
        rows.append(
            {
                "Faktor": label_short,
                "Nilai Input": format_feature_value(col_name, raw_val, schema_by_name),
                "Nilai Pengaruh": shap_val,
                "Besaran Pengaruh": abs(shap_val),
                "Arah Dampak": DIRECTION_LABELS.get(raw_dir, raw_dir),
            }
        )

    df = pd.DataFrame(rows).sort_values("Besaran Pengaruh", ascending=False).reset_index(drop=True)
    ordered_labels = list(reversed(df["Faktor"].tolist()))

    fig = px.bar(
        df,
        x="Nilai Pengaruh",
        y="Faktor",
        color="Arah Dampak",
        orientation="h",
        text=df["Nilai Pengaruh"].map(lambda v: f"{v:+.2f}"),
        hover_data={"Nilai Input": True, "Nilai Pengaruh": ":.4f", "Besaran Pengaruh": False},
        color_discrete_map={
            "Mendorong Risiko Lebih Tinggi": "#DC2626",
            "Membantu Menurunkan Risiko": "#15803D",
            "Netral": "#94A3B8",
        },
    )
    fig.update_layout(
        font=PLOTLY_FONT,
        height=max(240, len(df) * 56),
        yaxis={"categoryorder": "array", "categoryarray": ordered_labels, "title": ""},
        xaxis={"title": "Pengaruh terhadap Tingkat Risiko"},
        legend_title_text="",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 8, "r": 24, "t": 34, "b": 16},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_traces(textposition="outside")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Warna merah mendorong perkiraan risiko lebih tinggi; warna hijau membantu menurunkan risiko. "
        "Angka menunjukkan kontribusi statistik lokal pada profil ini, bukan hubungan sebab-akibat langsung."
    )

    with st.expander("Lihat rincian angka kontribusi (opsional)", expanded=expanded_table):
        st.dataframe(
            df.style.format({"Nilai Pengaruh": "{:+.4f}", "Besaran Pengaruh": "{:.4f}"}),
            width="stretch",
            hide_index=True,
        )
