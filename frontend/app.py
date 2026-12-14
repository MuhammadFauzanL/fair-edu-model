"""Halaman Beranda Streamlit — Portal Operasional Dosen Wali."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend import utils

st.set_page_config(
    page_title="Beranda — FairEdu Auditor",
    page_icon=utils.get_page_icon(),
    layout="wide",
)

utils.inject_styles()
summary, _, health = utils.require_backend_data()
utils.render_sidebar_status(summary, health, portal="operational")
utils.render_page_header(
    "Ringkasan Pendampingan Mahasiswa",
    "Pantau kasus mahasiswa Semester 1 yang membutuhkan perhatian akademik lebih awal.",
    summary,
    mode="operational",
)

rows, rows_err = utils.fetch_assessments()
if rows_err:
    st.error(rows_err)
    rows = []
rows = rows or []

at_risk_count = sum(1 for r in rows if int(r.get("prediction", 0)) == 1)
pending_count = sum(1 for r in rows if r.get("human_decision") == "MENUNGGU_PENINJAUAN")
assist_count = sum(1 for r in rows if r.get("human_decision") == "PERLU_PENDAMPINGAN")

# --- Baris 1: 4 Kartu Ringkasan Operasional ---
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Kasus Dinilai", f"{len(rows):,}", "Seluruh catatan anonim", delta_color="off")
k2.metric("Perlu Perhatian Risiko", f"{at_risk_count:,}", "Indikasi risiko tinggi", delta_color="off")
k3.metric("Menunggu Keputusan Dosen", f"{pending_count:,}", "Belum ditindaklanjuti", delta_color="off")
k4.metric("Dijadwalkan Pendampingan", f"{assist_count:,}", "Prioritas konseling", delta_color="off")

st.write("")

# --- Baris 2: Penilaian Terbaru & Distribusi Status Tindak Lanjut ---
left_col, right_col = st.columns([1.45, 1.0])

with left_col:
    with st.container(border=True):
        st.subheader("Penilaian Terbaru")
        if rows:
            recent_df = pd.DataFrame(
                [
                    {
                        "Kode Kasus": r["case_code"],
                        "Tingkat Risiko": float(r["risk_probability"]),
                        "Kategori Risiko": utils.format_risk_category(int(r.get("prediction", 0))),
                        "Status Tindak Lanjut": utils.DECISION_LABELS.get(
                            r["human_decision"], r["human_decision"]
                        ),
                        "Waktu": utils.format_timestamp(r.get("updated_at")),
                    }
                    for r in rows[:8]
                ]
            )
            st.dataframe(
                recent_df.style.format({"Tingkat Risiko": "{:.1%}"}),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info(
                "Belum ada kasus mahasiswa yang dinilai. Klik tombol di bawah untuk memulai penilaian pertama."
            )

        st.write("")
        if st.button("Mulai Penilaian Mahasiswa Baru", type="primary", width="stretch"):
            st.switch_page("pages/1_Penilaian_Kasus.py")

with right_col:
    with st.container(border=True):
        st.subheader("Distribusi Status Tindak Lanjut")
        if rows:
            counts: dict[str, int] = {}
            for r in rows:
                label = utils.DECISION_LABELS.get(r["human_decision"], r["human_decision"])
                counts[label] = counts.get(label, 0) + 1
            status_df = pd.DataFrame(
                {"Status Tindak Lanjut": list(counts.keys()), "Jumlah Kasus": list(counts.values())}
            )
            fig_dec = px.pie(
                status_df,
                names="Status Tindak Lanjut",
                values="Jumlah Kasus",
                hole=0.58,
                color_discrete_sequence=["#15803D", "#64748B", "#34D399", "#CBD5E1"],
            )
            fig_dec.update_layout(
                font=utils.PLOTLY_FONT,
                height=280,
                margin={"l": 8, "r": 8, "t": 10, "b": 10},
                paper_bgcolor="rgba(0,0,0,0)",
                legend={"orientation": "h", "y": -0.15},
            )
            st.plotly_chart(fig_dec, width="stretch")
        else:
            st.markdown(
                """
                **Alur Kerja Dosen Wali (3 Langkah):**
                1. **Isi Data Semester 1 Anonim:** Masukkan capaian mata kuliah, status biaya kuliah, dan latar belakang masuk tanpa Nama, NIM, atau Jenis Kelamin.
                2. **Tinjau Indikasi & Faktor Utama:** Periksa persentase perkiraan risiko beserta faktor akademik atau finansial yang paling berpengaruh.
                3. **Tetapkan Keputusan Pendampingan:** Catat tindak lanjut dosen wali atau jadwal konsultasi akademik secara langsung.
                """
            )

# --- Baris 3: Panduan Operasional Singkat ---
st.write("")
with st.container(border=True):
    st.markdown("**Panduan Penggunaan bagi Dosen Wali**")
    st.caption(
        "Sistem ini berfungsi sebagai alat bantu deteksi dini untuk membantu menyusun prioritas pendampingan mahasiswa. "
        "Pertimbangan kondisi personal mahasiswa dan keputusan akhir pendampingan tetap berada sepenuhnya di tangan dosen wali."
    )
