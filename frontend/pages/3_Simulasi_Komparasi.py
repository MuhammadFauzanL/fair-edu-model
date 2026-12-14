"""Halaman 3 — Dampak Mitigasi, Ringkasan Data Historis, & Riwayat Evaluasi."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend import utils

st.set_page_config(
    page_title="Dampak Mitigasi & Riwayat — FairEdu Auditor",
    page_icon=utils.get_page_icon(),
    layout="wide",
)

utils.inject_styles()
summary, schema, health = utils.require_backend_data()
utils.render_sidebar_status(summary, health, portal="audit")
utils.render_page_header(
    "Dampak Mitigasi & Riwayat Evaluasi",
    "Tinjauan perbandingan dampak antar-kelompok, profil data historis, dan catatan peninjauan sistem.",
    summary,
    mode="audit",
)

compare_data, cmp_err = utils.fetch_audit_compare()
if cmp_err or compare_data is None:
    st.error(cmp_err or "Gagal memuat data perbandingan dari layanan evaluasi.")
    st.stop()

schema_by_name: dict[str, dict[str, Any]] = {
    item["column_name"]: item for item in schema.get("features", [])
}

tab_cmp, tab_seed, tab_logs = st.tabs(
    ["Perbandingan Dampak", "Ringkasan Data Historis", "Riwayat Evaluasi"]
)


def _normalize_shap_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Memastikan setiap faktor penentu memiliki arah kontribusi untuk visualisasi."""
    normalized: list[dict[str, Any]] = []
    for item in items:
        sv = float(item.get("shap_value", 0.0))
        direction = item.get("direction")
        if not direction:
            direction = (
                "meningkatkan_risiko"
                if sv > 0
                else ("menurunkan_risiko" if sv < 0 else "netral")
            )
        normalized.append({**item, "direction": direction})
    return normalized


with tab_cmp:
    samples = compare_data.get("comparison_samples", [])
    if not samples:
        st.info(
            "**Belum Ada Kasus Perubahan Prediksi Individu**\n\n"
            "Saat ini sistem menjalankan model standar dengan peninjauan manual wajib, sehingga hasil "
            "prediksi aktif identik dengan model standar. Anda tetap dapat meninjau perbandingan dampak "
            "ketiga metode mitigasi pada tabel dan grafik kelompok di bawah ini."
        )
    else:
        sample_ids = [str(s.get("sample_id", f"KASUS-{i}")) for i, s in enumerate(samples)]
        selected_id = st.selectbox("Pilih Contoh Kasus Data Uji", options=sample_ids)
        sample = next(
            s for i, s in enumerate(samples) if str(s.get("sample_id", f"KASUS-{i}")) == selected_id
        )
        with st.expander("Lihat Profil Data Input Mahasiswa"):
            inp_rows = [
                {
                    "Data Input": utils.SHORT_LABELS.get(k, k),
                    "Nilai": utils.format_feature_value(k, v, schema_by_name),
                }
                for k, v in sample.get("input_features", {}).items()
            ]
            st.dataframe(pd.DataFrame(inp_rows), width="stretch", hide_index=True)

        col_b, col_a = st.columns(2)
        with col_b:
            with st.container(border=True):
                st.markdown("**Model Standar**")
                b_prob = float(sample["baseline_risk_prob"])
                b_pred = int(sample["baseline_prediction"])
                st.metric("Tingkat Risiko", f"{b_prob:.1%}", utils.format_risk_category(b_pred), delta_color="off")
                utils.render_risk_bar(b_prob, b_pred)
                utils.render_shap_explanation(
                    _normalize_shap_items(sample.get("baseline_top_shap", [])), schema_by_name
                )
        with col_a:
            with st.container(border=True):
                st.markdown("**Model Aktif**")
                a_prob = float(sample["active_risk_prob"])
                a_pred = int(sample["active_prediction"])
                st.metric("Tingkat Risiko", f"{a_prob:.1%}", utils.format_risk_category(a_pred), delta_color="off")
                utils.render_risk_bar(a_prob, a_pred)
                utils.render_shap_explanation(
                    _normalize_shap_items(sample.get("active_top_shap", [])), schema_by_name
                )

    model_comp = compare_data.get("model_comparison", {})
    impact_rows: list[dict[str, Any]] = []
    for key in ("baseline", "reweighing", "gridsearch"):
        m = model_comp.get(key)
        if not m:
            continue
        subgroups = m.get("subgroups", {})
        for g_label in ("Perempuan", "Laki-laki"):
            sg = subgroups.get(g_label)
            if not sg:
                continue
            impact_rows.append(
                {
                    "Metode": utils.MODEL_LABELS.get(key, utils.format_model_label(key)),
                    "Kelompok Gender": g_label,
                    "Sampel": int(sg["count"]),
                    "Tingkat Deteksi (TPR)": float(sg["tpr"]),
                    "Proporsi Ditandai": float(sg["selection_rate"]),
                    "Perubahan vs Standar": float(sg["tpr_delta_vs_baseline"]),
                }
            )

    if impact_rows:
        impact_df = pd.DataFrame(impact_rows)
        c_chart, c_tbl = st.columns([1.15, 1.0])
        with c_chart:
            with st.container(border=True):
                st.subheader("Tingkat Deteksi Risiko per Gender")
                fig_impact = px.bar(
                    impact_df,
                    x="Metode",
                    y="Tingkat Deteksi (TPR)",
                    color="Kelompok Gender",
                    barmode="group",
                    text=impact_df["Tingkat Deteksi (TPR)"].map(lambda v: f"{v:.1%}"),
                    color_discrete_sequence=["#15803D", "#94A3B8"],
                )
                fig_impact.update_layout(
                    font=utils.PLOTLY_FONT,
                    height=320,
                    yaxis_tickformat=".0%",
                    yaxis_range=[0.0, 1.05],
                    xaxis_title="",
                    yaxis_title="Tingkat Deteksi (TPR)",
                    legend_title_text="",
                    margin={"t": 20, "b": 16},
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_impact, width="stretch")

        with c_tbl:
            with st.container(border=True):
                st.subheader("Rincian Dampak per Kelompok")
                st.dataframe(
                    impact_df.style.format(
                        {
                            "Tingkat Deteksi (TPR)": "{:.1%}",
                            "Proporsi Ditandai": "{:.1%}",
                            "Perubahan vs Standar": "{:+.1%}",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )

with tab_seed:
    seed_stats = summary.get("historical_seed_stats", {})
    by_gender = seed_stats.get("by_gender", {})
    split_counts = seed_stats.get("split_counts", {})

    total_pop = int(seed_stats.get("total_rows", 0))
    total_dropout = sum(int(info.get("dropout_count", 0)) for info in by_gender.values())
    total_grad = sum(int(info.get("graduate_count", 0)) for info in by_gender.values())
    test_pop = int(split_counts.get("test", 0))

    dropout_pct = (total_dropout / total_pop) if total_pop else 0.0
    grad_pct = (total_grad / total_pop) if total_pop else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Data Historis", f"{total_pop:,}", "Mahasiswa catatan historis", delta_color="off")
    k2.metric("Lulus (Graduate)", f"{total_grad:,}", f"{grad_pct:.1%} dari total data", delta_color="off")
    k3.metric("Putus Studi (Dropout)", f"{total_dropout:,}", f"{dropout_pct:.1%} dari total data", delta_color="off")
    k4.metric("Data Uji Evaluasi", f"{test_pop:,}", "Terpisah dari pelatihan model", delta_color="off")

    st.write("")

    if by_gender:
        gender_rows = [
            {
                "Kelompok Gender": g_name,
                "Total Mahasiswa": int(g_info["count"]),
                "Lulus": int(g_info["graduate_count"]),
                "Putus Studi": int(g_info["dropout_count"]),
                "Persentase Putus Studi": float(g_info["dropout_rate"]),
            }
            for g_name, g_info in by_gender.items()
        ]
        gdf = pd.DataFrame(gender_rows)
        gdf_melt = gdf.melt(
            id_vars="Kelompok Gender",
            value_vars=["Lulus", "Putus Studi"],
            var_name="Status Studi",
            value_name="Jumlah Mahasiswa",
        )

        s_l, s_r = st.columns([1.05, 1.15])
        with s_l:
            with st.container(border=True):
                st.subheader("Distribusi Status Studi per Gender")
                fig_g = px.bar(
                    gdf_melt,
                    x="Kelompok Gender",
                    y="Jumlah Mahasiswa",
                    color="Status Studi",
                    barmode="group",
                    text_auto=True,
                    color_discrete_map={"Lulus": "#15803D", "Putus Studi": "#94A3B8"},
                )
                fig_g.update_layout(
                    font=utils.PLOTLY_FONT,
                    height=300,
                    xaxis_title="",
                    yaxis_title="Jumlah Mahasiswa",
                    legend_title_text="",
                    margin={"t": 20, "b": 16},
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_g, width="stretch")
        with s_r:
            with st.container(border=True):
                st.subheader("Statistik Populasi Historis")
                st.dataframe(
                    gdf.style.format({"Persentase Putus Studi": "{:.1%}"}),
                    width="stretch",
                    hide_index=True,
                )
                st.caption(
                    f"Pembagian dataset historis: {int(split_counts.get('train', 0)):,} pelatihan, "
                    f"{int(split_counts.get('val', 0)):,} validasi, dan {test_pop:,} pengujian."
                )

    st.caption(
        "Catatan: atribut jenis kelamin hanya digunakan untuk mengevaluasi pemerataan layanan pada data historis "
        "dan tidak pernah dimasukkan ke formulir maupun penilaian mahasiswa."
    )

with tab_logs:
    h_l, h_r = st.columns([3, 1])
    with h_l:
        st.subheader("Catatan Aktivitas & Peninjauan Sistem")
    with h_r:
        if st.button("Muat Ulang", width="stretch"):
            st.rerun()

    logs, log_err = utils.fetch_audit_logs()
    if log_err:
        st.error(log_err)
    elif not logs:
        st.info("Belum ada catatan evaluasi atau aktivitas sistem tersimpan.")
    else:
        active_model_name = str(summary.get("active_model_name") or "baseline")
        log_rows = [
            utils.format_audit_log_row(row, active_model_name=active_model_name)
            for row in logs
        ]
        log_df = pd.DataFrame(log_rows)
        st.dataframe(log_df, width="stretch", hide_index=True)
