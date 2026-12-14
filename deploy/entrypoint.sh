#!/bin/sh
set -eu

mkdir -p \
    /tmp/nginx_client_body \
    /tmp/nginx_proxy \
    /tmp/nginx_fastcgi \
    /tmp/nginx_uwsgi \
    /tmp/nginx_scgi

echo "[FairEdu] Seeding historical_students ke SQLite (${FAIREDU_DB_URL:-default})..."
python -m backend.seed_db

echo "[FairEdu] Menjalankan backend FastAPI pada 127.0.0.1:8000..."
uvicorn backend.main:app --host 127.0.0.1 --port 8000 &

python -c "import time, urllib.request
deadline = time.time() + 60
while time.time() < deadline:
    try:
        with urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2) as r:
            if r.status == 200:
                print('[FairEdu] FastAPI sehat.')
                raise SystemExit(0)
    except Exception:
        time.sleep(0.5)
raise SystemExit('[FairEdu] FastAPI tidak merespons dalam 60 detik.')
"

echo "[FairEdu] Menjalankan Portal Dosen Wali (8501 -> /)..."
streamlit run frontend/app.py \
    --server.address=127.0.0.1 \
    --server.port=8501 \
    --server.headless=true \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false &

echo "[FairEdu] Menjalankan Portal Evaluasi & Audit Model (8502 -> /evaluasi/)..."
streamlit run frontend/audit_app.py \
    --server.address=127.0.0.1 \
    --server.port=8502 \
    --server.baseUrlPath=evaluasi \
    --server.headless=true \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false &

python -c "import time, urllib.request
targets = ['http://127.0.0.1:8501/_stcore/health', 'http://127.0.0.1:8502/evaluasi/_stcore/health']
deadline = time.time() + 60
pending = set(targets)
while time.time() < deadline and pending:
    for url in list(pending):
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    pending.remove(url)
        except Exception:
            pass
    if pending:
        time.sleep(0.5)
if pending:
    raise SystemExit(f'[FairEdu] Streamlit tidak siap dalam 60 detik: {sorted(pending)}')
print('[FairEdu] Kedua portal Streamlit siap.')
"

echo "[FairEdu] Memulai reverse proxy Nginx pada port 7860..."
exec nginx -c /app/deploy/nginx.conf -g "daemon off;"
