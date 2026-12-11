import json
import os
import time
import boto3

REGION = os.getenv("AWS_REGION", "ap-south-1")
ENDPOINT_NAME = os.getenv("SAGEMAKER_ENDPOINT_NAME")

sagemaker = boto3.client("sagemaker-runtime", region_name=REGION)

FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude"
]


def lambda_handler(event, context):
    if not ENDPOINT_NAME:
        return {
            "statusCode": 503,
            "body": json.dumps({"error": "SAGEMAKER_ENDPOINT_NAME is not configured"})
        }

    try:
        body = event.get("body", event)

        if isinstance(body, str):
            body = json.loads(body)

        if "records" in body:
            records = body["records"]
            rows = [[float(record[name]) for name in FEATURES] for record in records]
        elif "instances" in body:
            rows = body["instances"]
        else:
            rows = body if isinstance(body, list) else []

        if not rows or len(rows) > 50:
            raise ValueError("Provide between 1 and 50 property records")

        if any(not isinstance(row, list) or len(row) != 8 for row in rows):
            raise ValueError("Each row must contain exactly 8 features")

        start = time.time()

        response = sagemaker.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps(rows)
        )

        result = json.loads(response["Body"].read())
        predictions = result["predictions"]

        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({
                "predictions": predictions,
                "count": len(predictions),
                "model_endpoint": ENDPOINT_NAME,
                "latency_ms": round((time.time() - start) * 1000, 2)
            })
        }

    except Exception as error:
        return {
            "statusCode": 400,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": str(error)})
        }
