"""Bootstrap FastAPI tertanam untuk deployment tunggal seperti Streamlit Community Cloud."""

from __future__ import annotations

import os
import socket
import threading
import time
from urllib.parse import urlparse

import requests
import streamlit as st
import uvicorn


def _is_healthy(base_url: str, timeout: float = 0.8) -> bool:
    """Memeriksa apakah layanan FastAPI pada base_url merespons HTTP 200 di endpoint health."""
    try:
        resp = requests.get(f"{base_url}/health", timeout=timeout)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def _pick_free_local_port() -> int:
    """Memilih satu port TCP lokal kosong pada antarmuka loopback."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@st.cache_resource(show_spinner=False)
def _start_embedded_uvicorn() -> str:
    """Menjalankan backend FastAPI sekali di thread latar belakang untuk Streamlit Cloud."""
    if os.name != "nt":
        os.environ.setdefault("FAIREDU_DB_URL", "sqlite:////tmp/fairedu.db")

    port = _pick_free_local_port()
    config = uvicorn.Config(
        "backend.main:app",
        host="127.0.0.1",
        port=port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    # Thread daemon tidak berada di main thread sehingga handler sinyal harus dimatikan.
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 45.0
    while time.monotonic() < deadline:
        if _is_healthy(base_url, timeout=0.6):
            return base_url
        if not thread.is_alive():
            raise RuntimeError("Server backend internal berhenti saat startup.")
        time.sleep(0.25)

    raise RuntimeError(
        "Server backend internal tidak merespons dalam 45 detik saat inisialisasi aplikasi."
    )


def resolve_api_base_url(configured_url: str) -> str:
    """Menggunakan backend eksternal jika tersedia, atau menyalakan server tertanam secara otomatis."""
    cleaned = configured_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    hostname = (parsed.hostname or "").lower()

    if hostname not in {"127.0.0.1", "localhost", "::1"}:
        return cleaned

    if _is_healthy(cleaned):
        return cleaned

    return _start_embedded_uvicorn()
