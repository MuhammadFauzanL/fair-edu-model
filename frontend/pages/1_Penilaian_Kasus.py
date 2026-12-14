"""Halaman 1 — Penilaian Risiko Mahasiswa & Keputusan Dosen Wali."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend import utils

ACADEMIC_COLUMNS: list[str] = [
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (evaluations)",
]

ADMIN_FINANCIAL_COLUMNS: list[str] = [
    "Tuition fees up to date",
    "Scholarship holder",
    "Debtor",
]

BACKGROUND_COLUMNS: list[str] = [
    "Admission grade",
    "Previous qualification (grade)",
    "Age at enrollment",
]

st.set_page_config(
    page_title="Penilaian Mahasiswa — FairEdu Auditor",
    page_icon=utils.get_page_icon(),
    layout="wide",
)

utils.inject_styles()
summary, schema, health = utils.require_backend_data()
utils.render_sidebar_status(summary, health, portal="operational")
utils.render_page_header(
    "Penilaian Risiko Mahasiswa",
    "Masukkan data akademik awal Semester 1 untuk membantu prioritas pendampingan.",
    summary,
    mode="operational",
)

feature_specs: list[dict[str, Any]] = schema.get("features", [])
schema_by_name: dict[str, dict[str, Any]] = {item["column_name"]: item for item in feature_specs}


def _render_feature_widget(col_name: str, feature_values: dict[str, int | float]) -> None:
    """Merender input Streamlit yang sesuai dengan tipe data skema tanpa mengirim PII."""
    spec = schema_by_name.get(col_name)
    if not spec:
        return

    short_label = utils.SHORT_LABELS.get(col_name, str(spec["label_id"]))
    dtype = str(spec["dtype"])
    min_val = spec["min"]
    max_val = spec["max"]
    default_val = spec["default_value"]

    help_parts = [str(spec["label_id"]), f"Rentang nilai: {min_val}–{max_val}"]
    if col_name == "Curricular units 1st sem (approved)":
        help_parts.append("Jumlah mata kuliah lulus tidak boleh melebihi jumlah yang diambil.")
    help_text = " · ".join(help_parts)

    if dtype == "category":
        options = spec.get("options") or []
        opt_labels = [str(opt["label"]) for opt in options]
        opt_map = {str(opt["label"]): int(opt["value"]) for opt in options}
        default_idx = next(
            (i for i, opt in enumerate(options) if int(opt["value"]) == int(default_val)),
            0,
        )
        selected_label = st.selectbox(
            short_label,
            options=opt_labels,
            index=default_idx,
            help=help_text,
            key=f"input_{col_name}",
        )
        # Widget pilihan tetap mengirim nilai integer 0 atau 1 sesuai kontrak backend.
        feature_values[col_name] = int(opt_map[selected_label])
    elif dtype == "int":
        feature_values[col_name] = int(
            st.number_input(
                short_label,
                min_value=int(min_val),
                max_value=int(max_val),
                value=int(default_val),
                step=1,
                help=help_text,
                key=f"input_{col_name}",
            )
        )
    else:
        feature_values[col_name] = float(
            st.number_input(
                short_label,
                min_value=float(min_val),
                max_value=float(max_val),
                value=float(default_val),
                step=0.1,
                format="%.2f",
                help=help_text,
                key=f"input_{col_name}",
            )
        )


tab_new, tab_cases = st.tabs(["Form Penilaian Baru", "Daftar Kasus & Keputusan"])

with tab_new:
    with st.form("assessment_form"):
        feature_values: dict[str, int | float] = {}

        st.markdown(
            '<p class="form-section-title">1. Capaian Akademik Semester 1</p>',
            unsafe_allow_html=True,
        )
        acad_cols = st.columns(2)
        for idx, col_name in enumerate(ACADEMIC_COLUMNS):
            with acad_cols[idx % 2]:
                _render_feature_widget(col_name, feature_values)

        st.markdown(
            '<p class="form-section-title">2. Status Administrasi &amp; Dukungan Finansial</p>',
            unsafe_allow_html=True,
        )
        fin_cols = st.columns(3)
        for idx, col_name in enumerate(ADMIN_FINANCIAL_COLUMNS):
            with fin_cols[idx]:
                _render_feature_widget(col_name, feature_values)

        st.markdown(
            '<p class="form-section-title">3. Latar Belakang Masuk</p>',
            unsafe_allow_html=True,
        )
        bg_cols = st.columns(3)
        for idx, col_name in enumerate(BACKGROUND_COLUMNS):
            with bg_cols[idx]:
                _render_feature_widget(col_name, feature_values)

        # Pastikan kolom tambahan di skema tetap terisi jika urutan skema berubah.
        grouped_set = set(ACADEMIC_COLUMNS + ADMIN_FINANCIAL_COLUMNS + BACKGROUND_COLUMNS)
        for spec in feature_specs:
            col_name = str(spec["column_name"])
            if col_name not in grouped_set:
                _render_feature_widget(col_name, feature_values)

        submitted = st.form_submit_button("Analisis Risiko Mahasiswa", type="primary")

    if submitted:
        st.session_state.pop("last_assessment", None)
        st.session_state.pop("new_case_decision_flash", None)
        approved = int(feature_values["Curricular units 1st sem (approved)"])
        enrolled = int(feature_values["Curricular units 1st sem (enrolled)"])

        if approved > enrolled:
            st.error(
                f"Jumlah mata kuliah lulus ({approved}) tidak boleh lebih besar daripada jumlah mata kuliah diambil ({enrolled})."
            )
        else:
            payload = {
                "case_code": None,
                "features": feature_values,
                "top_k_shap": 4,
            }
            result, err = utils.post_assessment(payload)
            if err:
                st.error(err)
            elif result is not None:
                st.session_state["last_assessment"] = result
                st.success(f"Penilaian untuk kode kasus **{result['case_code']}** berhasil disimpan.")

    flash_inline = st.session_state.pop("new_case_decision_flash", None)
    if flash_inline:
        st.success(flash_inline)

    res = st.session_state.get("last_assessment")
    if res:
        st.write("")
        if bool(res.get("requires_manual_verification")) or bool(summary.get("is_fallback_mode", True)):
            st.info(
                "Hasil di bawah merupakan indikasi awal. Lakukan peninjauan langsung sebelum menentukan tindakan pendampingan."
            )

        left_res, right_res = st.columns([1.05, 1.35])
        active_p = float(res["risk_probability"])
        pred_cls = int(res.get("prediction", 0))
        risk_cat = utils.format_risk_category(pred_cls)
        badge_cls = "risk-badge-high" if pred_cls == 1 else "risk-badge-low"

        with left_res:
            with st.container(border=True):
                st.subheader(f"Tingkat Risiko — {res['case_code']}")
                r_top, r_cat = st.columns([1.1, 1.0])
                r_top.metric("Perkiraan Tingkat Risiko", f"{active_p:.1%}")
                with r_cat:
                    st.caption("Kategori Risiko")
                    st.markdown(f'<span class="{badge_cls}">{risk_cat}</span>', unsafe_allow_html=True)

                utils.render_risk_bar(active_p, pred_cls)

                current_dec_label = utils.DECISION_LABELS.get(
                    res.get("human_decision", "MENUNGGU_PENINJAUAN"),
                    res.get("human_decision", "-"),
                )
                st.markdown(
                    f"**Status Tindak Lanjut:** {current_dec_label}  \n"
                    "**Sifat Hasil:** Alat bantu peninjauan dosen wali (keputusan akhir di tangan manusia)."
                )
                if res.get("decision_note"):
                    st.caption(f"Catatan dosen wali: {res['decision_note']}")

                st.download_button(
                    "Unduh Ringkasan Kasus (JSON)",
                    data=json.dumps(res, indent=2, ensure_ascii=False),
                    file_name=f"{res['case_code']}_penilaian.json",
                    mime="application/json",
                )

            with st.container(border=True):
                st.subheader("Keputusan Dosen Wali")
                decision_options = [
                    "PERLU_PENDAMPINGAN",
                    "PERLU_EVALUASI_LANJUT",
                    "TIDAK_PERLU_PENDAMPINGAN",
                ]
                cur_dec = str(res.get("human_decision", ""))
                default_idx = decision_options.index(cur_dec) if cur_dec in decision_options else 0

                with st.form(key=f"inline_decision_{res['case_code']}"):
                    chosen_decision = st.selectbox(
                        "Pilihan Tindak Lanjut",
                        options=decision_options,
                        index=default_idx,
                        format_func=lambda k: utils.DECISION_LABELS.get(k, k),
                    )
                    chosen_note = st.text_area(
                        "Catatan Singkat (Wajib)",
                        value=res.get("decision_note") or "",
                        max_chars=1000,
                        placeholder="Misal: Jadwalkan konseling akademik minggu depan dan pantau kehadiran.",
                    )
                    save_inline = st.form_submit_button("Simpan Keputusan", type="primary")

                if save_inline:
                    cleaned_note = chosen_note.strip()
                    if not cleaned_note:
                        st.error("Catatan singkat keputusan wajib diisi.")
                    else:
                        updated, patch_err = utils.patch_decision(
                            res["case_code"], chosen_decision, cleaned_note
                        )
                        if patch_err:
                            st.error(patch_err)
                        elif updated is not None:
                            st.session_state["last_assessment"] = updated
                            st.session_state["new_case_decision_flash"] = (
                                f"Keputusan untuk kasus **{res['case_code']}** berhasil disimpan sebagai "
                                f"**{utils.DECISION_LABELS.get(chosen_decision, chosen_decision)}**."
                            )
                            st.rerun()

        with right_res:
            with st.container(border=True):
                st.subheader("Faktor Utama yang Memengaruhi Penilaian")
                utils.render_shap_explanation(res.get("top_factors", []), schema_by_name)

with tab_cases:
    flash_msg = st.session_state.pop("decision_flash", None)
    if flash_msg:
        st.success(flash_msg)

    f_col, b_col = st.columns([3, 1])
    with f_col:
        filter_decision = st.selectbox(
            "Filter Status Tindak Lanjut",
            options=["SEMUA", *utils.DECISION_LABELS.keys()],
            format_func=lambda k: "Semua Status" if k == "SEMUA" else utils.DECISION_LABELS.get(k, k),
        )
    with b_col:
        st.write("")
        st.write("")
        if st.button("Muat Ulang", width="stretch"):
            st.rerun()

    rows, list_err = utils.fetch_assessments(decision=filter_decision)
    if list_err:
        st.error(list_err)
    elif not rows:
        st.info("Belum ada kasus tersimpan pada pilihan status ini.")
    else:
        table_df = pd.DataFrame(
            [
                {
                    "Kode Kasus": r["case_code"],
                    "Tingkat Risiko": float(r["risk_probability"]),
                    "Kategori Risiko": utils.format_risk_category(int(r.get("prediction", 0))),
                    "Status Tindak Lanjut": utils.DECISION_LABELS.get(
                        r["human_decision"], r["human_decision"]
                    ),
                    "Catatan": (r.get("decision_note") or "-")[:70],
                    "Waktu": utils.format_timestamp(r.get("updated_at")),
                }
                for r in rows
            ]
        )
        st.dataframe(
            table_df.style.format({"Tingkat Risiko": "{:.1%}"}),
            width="stretch",
            hide_index=True,
        )

        st.write("")
        selected_code = st.selectbox("Pilih Kasus untuk Ditinjau", options=[r["case_code"] for r in rows])
        selected_row = next(r for r in rows if r["case_code"] == selected_code)

        rev_left, rev_right = st.columns([1.05, 1.1])
        with rev_left:
            with st.container(border=True):
                st.subheader(selected_code)
                sel_prob = float(selected_row["risk_probability"])
                sel_pred = int(selected_row.get("prediction", 0))
                c1, c2 = st.columns(2)
                c1.metric("Tingkat Risiko", f"{sel_prob:.1%}", utils.format_risk_category(sel_pred), delta_color="off")
                c2.metric(
                    "Status Tindak Lanjut",
                    utils.DECISION_LABELS.get(selected_row["human_decision"], selected_row["human_decision"]),
                )
                utils.render_risk_bar(sel_prob, sel_pred)
                st.markdown(f"**Catatan terakhir:** {selected_row.get('decision_note') or '_Belum ada catatan._'}")
                with st.expander("Lihat data input & faktor utama penentu"):
                    feat_items = [
                        {
                            "Data Input": utils.SHORT_LABELS.get(k, k),
                            "Nilai": utils.format_feature_value(k, v, schema_by_name),
                        }
                        for k, v in selected_row.get("features", {}).items()
                    ]
                    st.dataframe(pd.DataFrame(feat_items), width="stretch", hide_index=True)
                    utils.render_shap_explanation(selected_row.get("top_factors", []), schema_by_name)

        with rev_right:
            with st.container(border=True):
                st.subheader("Perbarui Keputusan Dosen Wali")
                decision_options = [
                    "PERLU_PENDAMPINGAN",
                    "PERLU_EVALUASI_LANJUT",
                    "TIDAK_PERLU_PENDAMPINGAN",
                ]
                current_dec = selected_row["human_decision"]
                default_dec_idx = decision_options.index(current_dec) if current_dec in decision_options else 0

                with st.form(key=f"case_decision_form_{selected_code}"):
                    new_decision = st.selectbox(
                        "Pilihan Tindak Lanjut",
                        options=decision_options,
                        index=default_dec_idx,
                        format_func=lambda k: utils.DECISION_LABELS.get(k, k),
                    )
                    new_note = st.text_area(
                        "Catatan Singkat (Wajib)",
                        value=selected_row.get("decision_note") or "",
                        max_chars=1000,
                        placeholder="Contoh: Jadwalkan konsultasi akademik minggu depan.",
                    )
                    save_btn = st.form_submit_button("Simpan Keputusan", type="primary")

                if save_btn:
                    cleaned_note = new_note.strip()
                    if not cleaned_note:
                        st.error("Catatan singkat keputusan wajib diisi.")
                    else:
                        updated, patch_err = utils.patch_decision(selected_code, new_decision, cleaned_note)
                        if patch_err:
                            st.error(patch_err)
                        elif updated is not None:
                            if (
                                st.session_state.get("last_assessment", {}).get("case_code")
                                == selected_code
                            ):
                                st.session_state["last_assessment"] = updated
                            st.session_state["decision_flash"] = (
                                f"Keputusan untuk kasus **{selected_code}** diperbarui menjadi "
                                f"**{utils.DECISION_LABELS.get(new_decision, new_decision)}**."
                            )
                            st.rerun()
