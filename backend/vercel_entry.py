"""Entrypoint Vercel Serverless untuk FairEdu Auditor FastAPI + LightGBM."""

from __future__ import annotations

import ctypes
import os
import site
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")


def _preload_bundled_libgomp() -> None:
    """Memuat libgomp.so bawaan wheel manylinux bila belum tersedia di sistem Linux serverless."""
    if not sys.platform.startswith("linux"):
        return

    try:
        ctypes.CDLL("libgomp.so.1")
        return
    except OSError:
        pass

    search_roots: list[Path] = []
    for raw_dir in [*site.getsitepackages(), *sys.path]:
        if raw_dir:
            path_obj = Path(raw_dir)
            if path_obj.is_dir():
                search_roots.append(path_obj)

    for root in search_roots:
        for libs_dir_name in ("scikit_learn.libs", "lightgbm.libs", "scipy.libs"):
            libs_dir = root / libs_dir_name
            if not libs_dir.is_dir():
                continue
            for candidate in sorted(libs_dir.glob("libgomp*.so*")):
                try:
                    ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
                    return
                except OSError:
                    continue


_preload_bundled_libgomp()

from backend.main import app  # noqa: E402, F401 — diekspor untuk Vercel Python ASGI runtime

__all__ = ["app"]
