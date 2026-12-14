@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv belum tersedia. Jalankan instalasi terlebih dahulu.
    pause
    exit /b 1
)

echo [1/4] Menjalankan seeding database SQLite (historical_students_seed.csv)...
".venv\Scripts\python.exe" -m backend.seed_db
if errorlevel 1 (
    echo [ERROR] Gagal melakukan seeding database.
    pause
    exit /b 1
)

echo [2/4] Menjalankan backend FastAPI pada http://127.0.0.1:8000 ...
start "FairEdu Backend (FastAPI)" ".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

echo [3/4] Menunggu backend FastAPI siap (/health)...
".venv\Scripts\python.exe" -c "import time, urllib.request; deadline = time.time() + 30; ok = False
while time.time() < deadline:
    try:
        with urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2) as r:
            if r.status == 200:
                ok = True
                break
    except Exception:
        time.sleep(0.5)
if not ok:
    raise SystemExit(1)"
if errorlevel 1 (
    echo [PERINGATAN] Backend belum merespons dalam 30 detik. Periksa jendela FairEdu Backend.
)

echo [4/5] Menjalankan Portal Dosen Wali (Streamlit) pada http://localhost:8501 ...
start "FairEdu Portal Dosen Wali" ".venv\Scripts\python.exe" -m streamlit run frontend/app.py --server.port 8501 --server.headless false

echo [5/5] Menjalankan Portal Evaluasi & Audit Model (Streamlit) pada http://localhost:8502 ...
start "FairEdu Portal Evaluasi" ".venv\Scripts\python.exe" -m streamlit run frontend/audit_app.py --server.port 8502 --server.headless true

echo.
echo FairEdu Auditor berjalan!
echo - Portal Dosen Wali (Produk)   : http://localhost:8501
echo - Portal Evaluasi & Audit      : http://localhost:8502
echo - Swagger OpenAPI              : http://127.0.0.1:8000/docs
pause
