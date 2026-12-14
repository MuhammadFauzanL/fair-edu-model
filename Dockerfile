FROM python:3.13.2-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FAIREDU_API_URL=http://127.0.0.1:8000 \
    FAIREDU_DB_URL=sqlite:////tmp/fairedu.db

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 nginx \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

COPY --chown=user:user . /app
RUN sed -i 's/\r$//' /app/deploy/entrypoint.sh && chmod +x /app/deploy/entrypoint.sh

USER user

EXPOSE 7860

CMD ["/app/deploy/entrypoint.sh"]
