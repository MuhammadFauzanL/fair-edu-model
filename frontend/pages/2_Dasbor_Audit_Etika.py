"""Halaman 2 — Evaluasi Performa & Pemerataan Layanan untuk Pimpinan Prodi / Penjaminan Mutu."""

from __future__ import annotations

import json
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
    page_title="Evaluasi & Perbandingan Model — FairEdu Auditor",
    page_icon=utils.get_page_icon(),
    layout="wide",
)

utils.inject_styles()
summary, _, health = utils.require_backend_data()
utils.render_sidebar_status(summary, health, portal="audit")

seed_stats = summary.get("historical_seed_stats", {})
test_count = int(seed_stats.get("split_counts", {}).get("test") or 545)

utils.render_page_header(
    "Evaluasi Performa & Pemerataan Layanan",
    f"Ringkasan ketepatan deteksi dan perbandingan metode mitigasi bias pada data uji historis ({test_count:,} mahasiswa).",
    summary,
    mode="audit",
)

# --- Baris Aksi Pencatatan Evaluasi ---
top_l, top_r = st.columns([3.0, 1.15])
with top_l:
    st.caption(
        f"Seluruh angka di bawah diukur pada {test_count:,} data uji historis yang terpisah dari proses pelatihan model."
    )
with top_r:
    if st.button("Catat Evaluasi ke Log", type="primary", width="stretch"):
        eval_res, eval_err = utils.post_audit_evaluate()
        if eval_err:
            st.error(eval_err)
        elif eval_res is not None:
            if eval_res.get("already_recorded"):
                st.info("Evaluasi model versi saat ini sudah tercatat pada riwayat evaluasi.")
            else:
                st.success("Evaluasi model berhasil dicatat ke riwayat evaluasi lembaga.")

# --- Bagian 1: Status Model yang Sedang Aktif ---
model_comp = summary.get("model_comparison", {})
thresholds = summary.get("gate_details", {}).get("thresholds", {})
max_drop_limit = float(thresholds.get("max_tpr_drop", 0.05))
max_gap_limit = float(thresholds.get("max_eo_tpr_diff", 0.08))
active_model_label = utils.format_model_label(str(summary.get("active_model_name", "baseline")))
is_fallback = not utils.is_decision_support_active(summary)

primary_cand_id = str(summary.get("primary_candidate_name") or "")
primary_cand_item = next(
    (
        item
        for item in model_comp.values()
        if str(item.get("model_id", "")) == primary_cand_id
    ),
    model_comp.get("reweighing"),
)

worst_group_label = "salah satu kelompok mahasiswa"
worst_drop_pct = 0.0
if primary_cand_item:
    subgroups_cand = primary_cand_item.get("subgroups", {})
    if subgroups_cand:
        worst_name, worst_info = min(
            subgroups_cand.items(),
            key=lambda kv: float(kv[1].get("tpr_delta_vs_baseline", 0.0)),
        )
        worst_delta = float(worst_info.get("tpr_delta_vs_baseline", 0.0))
        if worst_delta < 0:
            worst_group_label = f"kelompok {worst_name}"
            worst_drop_pct = abs(worst_delta)

st.subheader(f"Ringkasan Model Aktif — {active_model_label}")

# 4 KPI bersih 100% milik Model Aktif saja (tidak mencampur angka kandidat lain)
recall_ci_text = utils.format_ci(
    summary.get("recall_ci_low"),
    summary.get("recall_ci_high"),
    as_pct=True,
)
eo_ci_text = utils.format_ci(
    summary.get("eo_tpr_ci_low"),
    summary.get("eo_tpr_ci_high"),
)

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Akurasi Keseluruhan",
    f"{float(summary['accuracy']):.1%}",
    "Ketepatan prediksi keseluruhan",
    delta_color="off",
)
k2.metric(
    "Ketepatan Deteksi Risiko (Recall)",
    f"{float(summary['recall_dropout']):.1%}",
    f"Rentang 95%: {recall_ci_text}",
    delta_color="off",
)
k3.metric(
    "Ketepatan Sasaran (Precision)",
    f"{float(summary['precision_dropout']):.1%}",
    f"{int(summary['caseload_flagged'])} dari {test_count:,} kasus ditandai ({float(summary['caseload_pct']):.1%})",
    delta_color="off",
)
k4.metric(
    "Selisih Deteksi Antar-Gender",
    f"{float(summary['eo_tpr_diff']):.1%}",
    f"Indeks {float(summary['eo_tpr_diff']):.4f} · makin dekat 0 makin merata",
    delta_color="off",
    help=f"Rentang ketidakpastian 95%: {eo_ci_text}. Batas target pemerataan <= {max_gap_limit:.2f}.",
)

st.write("")

# --- Bagian 2: Perbandingan Metode Mitigasi (2 Tab Bersih) ---
scenario_keys = [k for k in ("baseline", "reweighing", "gridsearch") if k in model_comp]

tab_compare, tab_groups = st.tabs(
    [
        "Perbandingan 3 Metode",
        "Pemerataan Layanan per Kelompok",
    ]
)

with tab_compare:
    chart_rows: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []

    for key in scenario_keys:
        item = model_comp[key]
        label = utils.MODEL_LABELS.get(key, utils.format_model_label(key))
        acc = float(item["accuracy"])
        rec = float(item["recall_dropout"])
        prec = float(item["precision_dropout"])
        load_pct = float(item["caseload_pct"])
        gap = float(item["eo_tpr_diff"])
        eo_diff = float(item["eo_diff"])
        dp_diff = float(item["dp_diff"])
        drop = float(item["max_tpr_drop"])
        gap_ci = utils.format_ci(item.get("eo_tpr_ci_low"), item.get("eo_tpr_ci_high"))

        for metric_name, metric_val in (
            ("Akurasi", acc),
            ("Cakupan Deteksi (Recall)", rec),
            ("Selisih Deteksi Gender", gap),
        ):
            chart_rows.append(
                {
                    "Metode": label,
                    "Ukuran": metric_name,
                    "Nilai": metric_val,
                }
            )

        table_rows.append(
            {
                "Metode": label,
                "Akurasi": acc,
                "Cakupan Deteksi (Recall)": rec,
                "Ketepatan Sasaran (Precision)": prec,
                "Proporsi Ditandai": load_pct,
                "Selisih Deteksi Gender": gap,
                "Rentang 95% Selisih": gap_ci,
                "Equalized Odds": eo_diff,
                "Demographic Parity": dp_diff,
                "Penurunan Deteksi Terbesar": drop,
            }
        )

    if chart_rows:
        chart_df = pd.DataFrame(chart_rows)
        fig_comp = px.bar(
            chart_df,
            x="Ukuran",
            y="Nilai",
            color="Metode",
            barmode="group",
            text=chart_df["Nilai"].map(lambda v: f"{v:.1%}"),
            color_discrete_map=utils.MODEL_COLORS,
        )
        fig_comp.update_layout(
            font=utils.PLOTLY_FONT,
            height=340,
            yaxis_title="Persentase (%)",
            yaxis_tickformat=".0%",
            yaxis_range=[0.0, 1.05],
            xaxis_title="",
            legend_title_text="",
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
            margin={"t": 32, "b": 16},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        fig_comp.update_traces(textposition="outside")
        st.plotly_chart(fig_comp, width="stretch")

    if table_rows:
        tbl_df = pd.DataFrame(table_rows)
        st.dataframe(
            tbl_df.style.format(
                {
                    "Akurasi": "{:.1%}",
                    "Cakupan Deteksi (Recall)": "{:.1%}",
                    "Ketepatan Sasaran (Precision)": "{:.1%}",
                    "Proporsi Ditandai": "{:.1%}",
                    "Selisih Deteksi Gender": "{:.4f}",
                    "Equalized Odds": "{:.4f}",
                    "Demographic Parity": "{:.4f}",
                    "Penurunan Deteksi Terbesar": "{:.1%}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    if is_fallback:
        st.caption(
            f"Mengapa metode mitigasi tidak otomatis diaktifkan? Kandidat terpilih dari tahap validasi "
            f"(metode Pembobotan Data) memang berhasil menekan selisih deteksi gender di data uji, tetapi menurunkan "
            f"cakupan deteksi pada {worst_group_label} melebihi batas aman {max_drop_limit:.0%}. Agar prosedur "
            "evaluasi tetap jujur, sistem tidak memilih ulang metode lain secara retroaktif dari data uji."
        )

with tab_groups:
    group_rows: list[dict[str, Any]] = []
    for key in scenario_keys:
        item = model_comp[key]
        label = utils.MODEL_LABELS.get(key, utils.format_model_label(key))
        subgroups = item.get("subgroups", {})
        for g_label in ("Perempuan", "Laki-laki"):
            sg = subgroups.get(g_label)
            if not sg:
                continue
            group_rows.append(
                {
                    "Metode": label,
                    "Kelompok": g_label,
                    "Jumlah Sampel": int(sg["count"]),
                    "Tingkat Deteksi (TPR)": float(sg["tpr"]),
                    "Proporsi Ditandai": float(sg["selection_rate"]),
                    "Perubahan vs Standar": float(sg["tpr_delta_vs_baseline"]),
                }
            )

    if group_rows:
        gdf = pd.DataFrame(group_rows)
        g_left, g_right = st.columns(2)
        with g_left:
            with st.container(border=True):
                st.markdown("**Tingkat Deteksi Risiko per Kelompok (True Positive Rate)**")
                fig_tpr = px.bar(
                    gdf,
                    x="Metode",
                    y="Tingkat Deteksi (TPR)",
                    color="Kelompok",
                    barmode="group",
                    text=gdf["Tingkat Deteksi (TPR)"].map(lambda v: f"{v:.1%}"),
                    color_discrete_sequence=["#15803D", "#94A3B8"],
                )
                fig_tpr.update_layout(
                    font=utils.PLOTLY_FONT,
                    height=300,
                    yaxis_tickformat=".0%",
                    yaxis_range=[0.0, 1.05],
                    xaxis_title="",
                    yaxis_title="Tingkat Deteksi",
                    legend_title_text="",
                    margin={"t": 20, "b": 16},
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_tpr, width="stretch")

        with g_right:
            with st.container(border=True):
                st.markdown("**Proporsi Mahasiswa Ditandai per Kelompok (Selection Rate)**")
                fig_sel = px.bar(
                    gdf,
                    x="Metode",
                    y="Proporsi Ditandai",
                    color="Kelompok",
                    barmode="group",
                    text=gdf["Proporsi Ditandai"].map(lambda v: f"{v:.1%}"),
                    color_discrete_sequence=["#15803D", "#94A3B8"],
                )
                fig_sel.update_layout(
                    font=utils.PLOTLY_FONT,
                    height=300,
                    yaxis_tickformat=".0%",
                    yaxis_range=[0.0, 1.05],
                    xaxis_title="",
                    yaxis_title="Proporsi Ditandai",
                    legend_title_text="",
                    margin={"t": 20, "b": 16},
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_sel, width="stretch")

        st.dataframe(
            gdf.style.format(
                {
                    "Tingkat Deteksi (TPR)": "{:.1%}",
                    "Proporsi Ditandai": "{:.1%}",
                    "Perubahan vs Standar": "{:+.1%}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    # Ringkasan audit dimensi tambahan (Status Merantau & Kelompok Usia)
    multi_dim = summary.get("multi_dimensional_audit", {})
    extra_dims = [k for k in ("displaced", "age_group") if k in multi_dim]
    if extra_dims:
        st.write("")
        st.markdown("**Pemantauan Pemerataan Dimensi Tambahan (Model Aktif)**")
        st.caption(
            "Selain kelompok gender, prodi juga memantau pemerataan deteksi berdasarkan status perantau dan kelompok usia."
        )
        dim_cols = st.columns(len(extra_dims))
        friendly_dim_titles = {
            "displaced": "Status Merantau",
            "age_group": "Kelompok Usia",
        }
        friendly_subgroup_names = {
            "Tidak Merantau (Lokal)": "Mahasiswa Lokal",
            "Merantau (Displaced)": "Mahasiswa Merantau",
            "Usia Muda (<23 thn)": "Usia < 23 Tahun",
            "Usia Dewasa (>=23 thn)": "Usia >= 23 Tahun",
        }

        for col_widget, dim_key in zip(dim_cols, extra_dims):
            dim_data = multi_dim[dim_key]
            act_dim = dim_data.get("active", {})
            with col_widget:
                with st.container(border=True):
                    st.markdown(f"**{friendly_dim_titles.get(dim_key, dim_data.get('dimension_label', dim_key))}**")
                    st.metric(
                        "Selisih Deteksi Antar-Kelompok",
                        f"{float(act_dim.get('eo_tpr_diff', 0.0)):.1%}",
                        f"Indeks selisih {float(act_dim.get('eo_tpr_diff', 0.0)):.4f}",
                        delta_color="off",
                    )
                    sub_rows = [
                        {
                            "Kelompok": friendly_subgroup_names.get(str(sg["label"]), str(sg["label"])),
                            "Sampel": int(sg["count"]),
                            "Tingkat Deteksi": float(sg["tpr"]),
                            "Proporsi Ditandai": float(sg["selection_rate"]),
                        }
                        for sg in act_dim.get("subgroups", {}).values()
                    ]
                    if sub_rows:
                        st.dataframe(
                            pd.DataFrame(sub_rows).style.format(
                                {
                                    "Tingkat Deteksi": "{:.1%}",
                                    "Proporsi Ditandai": "{:.1%}",
                                }
                            ),
                            width="stretch",
                            hide_index=True,
                        )

# --- Bagian 3: Catatan Keterbatasan Data (Tertutup) ---
st.write("")
with st.expander("Catatan Keterbatasan Data & Validitas Fitur", expanded=False):
    temporal_note = str(summary.get("temporal_validity_note") or "").strip()
    proxy_note = str(summary.get("proxy_disclaimer") or "").strip()
    if temporal_note:
        st.markdown("**Validitas Waktu Fitur Administrasi & Finansial**")
        st.write(temporal_note)
    if proxy_note and proxy_note != temporal_note:
        st.markdown("**Batasan Data & Konteks Penerapan**")
        st.write(proxy_note)
    st.download_button(
        "Unduh Data Evaluasi Lengkap (JSON)",
        data=json.dumps(summary, indent=2, ensure_ascii=False),
        file_name="evaluasi_model_fairedu.json",
        mime="application/json",
    )
