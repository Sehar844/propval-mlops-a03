"""
PropVal Analytics - SageMaker Inference Handler
Accepts JSON rows containing 8 property features.
Returns JSON predictions compatible with FastAPI.
"""

import json
import os

import joblib
import numpy as np

FEATURE_COUNT = 8


def model_fn(model_dir):
    """Load the trained model artifact."""
    model_path = os.path.join(model_dir, "model.joblib")
    return joblib.load(model_path)


def input_fn(request_body, request_content_type):
    """Parse JSON input rows."""
    if request_content_type != "application/json":
        raise ValueError("Only application/json is supported")

    if isinstance(request_body, bytes):
        request_body = request_body.decode("utf-8")

    rows = json.loads(request_body)

    if not isinstance(rows, list) or not rows:
        raise ValueError("Input must be a non-empty list of rows")

    if any(
        not isinstance(row, list) or len(row) != FEATURE_COUNT
        for row in rows
    ):
        raise ValueError("Each row must contain exactly 8 features")

    return np.asarray(rows, dtype=float)


def predict_fn(input_data, model):
    """Generate predictions."""
    predictions = model.predict(input_data)
    return [float(value) for value in predictions]


def output_fn(prediction, accept):
    """Return JSON predictions."""
    if accept != "application/json":
        raise ValueError("Only application/json responses are supported")

    return json.dumps({"predictions": prediction}), "application/json"
