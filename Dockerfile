FROM python:3.13.2-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    FAIREDU_DB_URL=sqlite:////tmp/fairedu.db

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user

WORKDIR /app

COPY requirements-backend.txt /app/requirements-backend.txt
RUN pip install --upgrade pip && pip install -r /app/requirements-backend.txt

COPY --chown=user:user ml /app/ml
COPY --chown=user:user backend /app/backend
COPY --chown=user:user artifacts /app/artifacts
COPY --chown=user:user data /app/data
COPY --chown=user:user frontend/assets/logo.svg /app/frontend/assets/logo.svg

USER user

EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
