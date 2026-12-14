"""Entrypoint Streamlit terpisah — Portal Evaluasi & Audit Model (Prodi / Penjaminan Mutu)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pg = st.navigation(
    [
        st.Page(
            "pages/2_Dasbor_Audit_Etika.py",
            title="Evaluasi & Perbandingan Model",
            default=True,
        ),
        st.Page(
            "pages/3_Simulasi_Komparasi.py",
            title="Dampak Mitigasi & Riwayat",
        ),
    ],
    position="hidden",
)
pg.run()
