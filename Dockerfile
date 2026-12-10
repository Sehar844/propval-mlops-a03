
FROM python:3.12.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV MODEL_PATH=/app/artifacts/champion/model.joblib
ENV METADATA_PATH=/app/artifacts/champion/metrics.json
ENV BATCH_STATS_PATH=/app/artifacts/batch_stats.json
ENV PREDICTION_LOG_PATH=/app/artifacts/prediction_log.jsonl
ENV API_HOST=0.0.0.0
ENV API_PORT=8000
ENV INFERENCE_MODE=local

RUN useradd --create-home --uid 10001 appuser

COPY requirements-api.txt .
RUN pip install --no-cache-dir --upgrade pip && \
  pip install --no-cache-dir -r requirements-api.txt

COPY --chown=appuser:appuser app/ ./app/
COPY --chown=appuser:appuser artifacts/champion/ ./artifacts/champion/
COPY --chown=appuser:appuser artifacts/batch_stats.json ./artifacts/batch_stats.json

RUN mkdir -p /app/artifacts && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
