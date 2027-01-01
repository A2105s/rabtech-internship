# Build from repository root:
#   docker build -f task-6-inference-api/Dockerfile -t rabtech-churn-api:1.0.0 .
# Run:
#   docker run --rm -p 8000:8000 rabtech-churn-api:1.0.0

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app:/app/task-6-inference-api \
    CHURN_MODEL_PATH=/app/artifacts/champion_model.joblib \
    CHURN_METADATA_PATH=/app/artifacts/model_metadata.json

WORKDIR /app

COPY task-6-inference-api/requirements-api.txt ./requirements-api.txt
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ ./src/
COPY artifacts/ ./artifacts/
COPY task-6-inference-api/app/ ./task-6-inference-api/app/

RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
