# Pramaan — single-container service (backend + static frontend).
# Suitable for a 2-4 GB RAM VM / Render / Fly / Nebius AI Cloud VM.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /srv/pramaan

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY static ./static
COPY data ./data
COPY scripts ./scripts

RUN useradd --create-home --uid 10001 pramaan \
    && mkdir -p cache uploads \
    && chown -R pramaan:pramaan /srv/pramaan
USER pramaan

EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
