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
os.environ.setdefault("JOBLIB_MULTIPROCESSING", "0")


def _preload_bundled_libgomp() -> None:
    """Memuat atau membuat shim libgomp.so.1 dari wheel manylinux agar LightGBM berjalan di Vercel."""
    if not sys.platform.startswith("linux"):
        return

    try:
        ctypes.CDLL("libgomp.so.1", mode=ctypes.RTLD_GLOBAL)
        return
    except OSError:
        pass

    shim_dir = Path("/tmp/_fairedu_libs")
    shim_path = shim_dir / "libgomp.so.1"
    if shim_path.is_file():
        try:
            ctypes.CDLL(str(shim_path), mode=ctypes.RTLD_GLOBAL)
            return
        except OSError:
            pass

    raw_candidates = [
        "/tmp/_vc_deps/lib/python3.13/site-packages",
        *site.getsitepackages(),
        *sys.path,
    ]
    seen_roots: set[Path] = set()
    search_roots: list[Path] = []
    for raw_dir in raw_candidates:
        if raw_dir:
            path_obj = Path(raw_dir)
            if path_obj not in seen_roots and path_obj.is_dir():
                seen_roots.add(path_obj)
                search_roots.append(path_obj)

    for root in search_roots:
        for libs_dir_name in ("scikit_learn.libs", "lightgbm.libs", "scipy.libs"):
            libs_dir = root / libs_dir_name
            if not libs_dir.is_dir():
                continue
            for candidate in sorted(libs_dir.glob("libgomp*.so*")):
                try:
                    raw_bytes = candidate.read_bytes()
                    old_soname = candidate.name.encode("ascii") + b"\x00"
                    new_soname = b"libgomp.so.1\x00"
                    if len(old_soname) >= len(new_soname) and raw_bytes.count(old_soname) == 1:
                        padded_soname = new_soname.ljust(len(old_soname), b"\x00")
                        patched_bytes = raw_bytes.replace(old_soname, padded_soname, 1)
                        shim_dir.mkdir(parents=True, exist_ok=True)
                        tmp_path = shim_dir / f".libgomp.so.1.{os.getpid()}.tmp"
                        tmp_path.write_bytes(patched_bytes)
                        tmp_path.chmod(0o755)
                        os.replace(tmp_path, shim_path)
                        ctypes.CDLL(str(shim_path), mode=ctypes.RTLD_GLOBAL)
                        return
                    ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
                    return
                except OSError:
                    continue


_preload_bundled_libgomp()

from backend.main import app  # noqa: E402, F401 — diekspor untuk Vercel Python ASGI runtime

__all__ = ["app"]
