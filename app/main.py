
import json
import logging
import os
import time

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import joblib
import numpy as np

from fastapi import BackgroundTasks, FastAPI, HTTPException

from app.schemas import PropertyInput, BatchPredictionRequest


# Logging configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("propval-api")


# Project paths
ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = Path(os.getenv(
    "MODEL_PATH",
    str(ROOT / "artifacts/champion/model.joblib")
))

METADATA_PATH = Path(os.getenv(
    "METADATA_PATH",
    str(ROOT / "artifacts/champion/metrics.json")
))

BATCH_STATS_PATH = Path(os.getenv(
    "BATCH_STATS_PATH",
    str(ROOT / "artifacts/batch_stats.json")
))

PREDICTION_LOG_PATH = Path(os.getenv(
    "PREDICTION_LOG_PATH",
    str(ROOT / "artifacts/prediction_log.jsonl")
))


# Model input features
FEATURE_NAMES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]


# Application state
state = {
    "model": None,
    "metadata": None,
    "started_at": None,
}


# Load champion model and metadata
def load_champion():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model artifact not found: {MODEL_PATH}"
        )

    if not METADATA_PATH.is_file():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    return model, metadata


# Application startup and shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):

    state["started_at"] = datetime.now(timezone.utc)

    try:
        state["model"], state["metadata"] = load_champion()

        logger.info(
            "Champion loaded: version %s",
            state["metadata"].get("model_version")
        )

    except Exception:
        logger.exception("Failed to load champion model")
        raise

    yield

    logger.info("PropVal API shutting down")


# FastAPI application
app = FastAPI(
    title="PropVal Analytics API",
    description="California housing valuation inference service",
    version="1.0.0",
    lifespan=lifespan,
)


# Convert property record into model input
def property_to_array(record):

    return [
        getattr(record, name)
        for name in FEATURE_NAMES
    ]


# Write prediction audit log
def append_audit_log(entry):

    try:
        PREDICTION_LOG_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with PREDICTION_LOG_PATH.open(
            "a",
            encoding="utf-8"
        ) as file:

            file.write(json.dumps(entry) + "\n")

    except Exception:
        logger.exception("Could not append prediction audit log")


# Record prediction metrics in background
def record_metrics(
    background_tasks,
    latency_ms,
    model_version,
    result
):

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "latency_ms": latency_ms,
        **result,
    }

    background_tasks.add_task(
        append_audit_log,
        entry
    )


# 1. Health endpoint
@app.get("/health")
def health():

    return {
        "status": "ok",
        "model_loaded": state["model"] is not None,
        "model_version": (
            state["metadata"].get("model_version")
            if state["metadata"] else None
        ),
    }


# 2. Single prediction endpoint
@app.post("/predict")
def predict(
    record: PropertyInput,
    background_tasks: BackgroundTasks
):

    if state["model"] is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )

    start = time.perf_counter()

    try:
        values = property_to_array(record)

        prediction = float(
            state["model"].predict([values])[0]
        )

    except Exception as exc:
        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    metadata = state["metadata"]

    record_metrics(
        background_tasks,
        latency_ms,
        metadata["model_version"],
        {
            "predicted_median_value": prediction
        }
    )

    return {
        "predicted_median_value": round(prediction, 4),
        "model_version": metadata["model_version"],
        "latency_ms": round(latency_ms, 2),
        "inference_source": os.getenv(
            "INFERENCE_MODE",
            "local"
        ),
    }


# 3. Batch prediction endpoint
@app.post("/predict/batch")
def predict_batch(
    request: BatchPredictionRequest,
    background_tasks: BackgroundTasks
):

    if state["model"] is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )

    start = time.perf_counter()

    try:
        rows = [
            property_to_array(record)
            for record in request.records
        ]

        predictions = [
            float(value)
            for value in state["model"].predict(rows)
        ]

    except Exception as exc:
        logger.exception("Batch prediction failed")

        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    count = len(predictions)
    metadata = state["metadata"]

    record_metrics(
        background_tasks,
        latency_ms,
        metadata["model_version"],
        {
            "batch_size": count
        }
    )

    return {
        "predictions": [
            round(value, 4)
            for value in predictions
        ],
        "count": count,
        "mean": round(float(np.mean(predictions)), 4),
        "min": round(float(np.min(predictions)), 4),
        "max": round(float(np.max(predictions)), 4),
        "model_version": metadata["model_version"],
        "latency_ms": round(latency_ms, 2),
        "inference_source": os.getenv(
            "INFERENCE_MODE",
            "local"
        ),
    }


# 4. Model information endpoint
@app.get("/model/info")
def model_info():

    metadata = state["metadata"]

    if metadata is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )

    return {
        "model_version": metadata.get("model_version"),
        "model_family": metadata.get("model_family"),
        "feature_names": metadata.get(
            "feature_names",
            FEATURE_NAMES
        ),
        "rmse": metadata.get("rmse"),
        "mae": metadata.get("mae"),
        "r2": metadata.get("r2"),
        "promoted_at": metadata.get("promoted_at"),
    }


# 5. API statistics endpoint
@app.get("/stats")
def stats():

    total_predictions = 0
    latencies = []

    started_at = state["started_at"]

    # Read prediction audit log
    if PREDICTION_LOG_PATH.is_file():

        try:
            with PREDICTION_LOG_PATH.open(
                "r",
                encoding="utf-8"
            ) as file:

                for line in file:

                    if not line.strip():
                        continue

                    try:
                        entry = json.loads(line)

                        entry_time = datetime.fromisoformat(
                            entry["timestamp"]
                        )

                        # Count requests served since startup
                        if started_at and entry_time < started_at:
                            continue

                        batch_size = entry.get("batch_size")

                        total_predictions += (
                            int(batch_size)
                            if batch_size is not None
                            else 1
                        )

                        latency = entry.get("latency_ms")

                        if isinstance(latency, (int, float)):
                            latencies.append(float(latency))

                    except (
                        json.JSONDecodeError,
                        KeyError,
                        ValueError,
                        TypeError
                    ):
                        logger.warning(
                            "Skipping invalid audit log entry"
                        )

        except OSError:
            logger.exception(
                "Could not read prediction audit log"
            )

    # Read latest Airflow batch statistics
    batch_summary = {}

    if BATCH_STATS_PATH.is_file():

        try:
            with BATCH_STATS_PATH.open(
                "r",
                encoding="utf-8"
            ) as file:

                batch_summary = json.load(file)

        except (OSError, json.JSONDecodeError):
            logger.exception(
                "Could not read batch statistics"
            )

    return {
        "total_predictions_served": total_predictions,
        "mean_response_latency_ms": (
            round(mean(latencies), 2)
            if latencies else 0.0
        ),
        "airflow_batch_summary": batch_summary,
    }


# 6. Reload champion model endpoint
@app.post("/model/reload")
def reload_model():

    previous_version = (
        state["metadata"].get("model_version")
        if state["metadata"]
        else None
    )

    try:
        new_model, new_metadata = load_champion()

    except Exception as exc:
        logger.exception("Champion reload failed")

        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )

    state["model"] = new_model
    state["metadata"] = new_metadata

    logger.info(
        "Champion reloaded: version %s",
        new_metadata.get("model_version")
    )

    return {
        "status": "reloaded",
        "previous_model_version": previous_version,
        "new_model_version": new_metadata.get("model_version"),
    }
