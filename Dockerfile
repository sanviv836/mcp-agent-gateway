# Personal-project demo image: one image, every Compose service runs a
# different uvicorn command from it. Mock providers / demo credentials only.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first so code changes do not bust the pip layer cache.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . ./

# Run as a non-root user; the model router writes its SQLite rate-limit DB
# to /tmp (RATE_LIMIT_DB in docker-compose.yml), so /app stays read-only
# in practice.
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

# Default: the no-network end-to-end demo. Compose services override this
# with their uvicorn command.
CMD ["python", "examples/demo.py"]
