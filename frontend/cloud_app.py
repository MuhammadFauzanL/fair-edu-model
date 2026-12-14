"""Entrypoint Streamlit Community Cloud — 2 portal terpisah dalam 1 deploy sinkron."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

portal_param = str(st.query_params.get("portal", "")).strip().lower()
if portal_param in {"evaluasi", "audit"}:
    st.session_state["active_portal"] = "audit"
elif portal_param in {"dosen", "operasional", "operational"}:
    st.session_state["active_portal"] = "operational"

active_portal = str(st.session_state.get("active_portal", "operational"))

if active_portal == "audit":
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
else:
    pg = st.navigation(
        [
            st.Page(
                "app.py",
                title="Beranda",
                default=True,
            ),
            st.Page(
                "pages/1_Penilaian_Kasus.py",
                title="Penilaian Mahasiswa",
            ),
        ],
        position="hidden",
    )

pg.run()
