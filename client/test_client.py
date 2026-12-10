
import requests
import sys
import time

BASE_URL = "http://127.0.0.1:8000"

passed = 0
failed = 0


def check(name, condition, details=""):
    global passed, failed

    if condition:
        passed += 1
        print(f"[PASS] {name} {details}")
    else:
        failed += 1
        print(f"[FAIL] {name} {details}")


def main():

    global passed, failed

    print("\n===================================")
    print(" PropVal Analytics API Test Client")
    print("===================================\n")

    # Test 1: Health
    try:
        response = requests.get(
            f"{BASE_URL}/health",
            timeout=10
        )
        check(
            "Health endpoint",
            response.status_code == 200
            and response.json().get("model_loaded") is True,
            f"HTTP {response.status_code}"
        )
    except requests.RequestException as exc:
        check("Health endpoint", False, str(exc))
        print("\nAPI is not reachable. Check Uvicorn.")
        sys.exit(1)

    # Test 2: Model information
    response = requests.get(
        f"{BASE_URL}/model/info",
        timeout=10
    )

    model_info = response.json()

    check(
        "Model information",
        response.status_code == 200
        and model_info.get("model_version") == "1.0.1",
        f"Version: {model_info.get('model_version')}"
    )

    # Three valid property records
    records = [
        {
            "MedInc": 1,
            "HouseAge": 52,
            "AveRooms": 1,
            "AveBedrms": 1,
            "Population": 1,
            "AveOccup": 1,
            "Latitude": 32,
            "Longitude": -125
        },
        {
            "MedInc": 5,
            "HouseAge": 20,
            "AveRooms": 5,
            "AveBedrms": 1,
            "Population": 1000,
            "AveOccup": 3,
            "Latitude": 35,
            "Longitude": -120
        },
        {
            "MedInc": 3,
            "HouseAge": 30,
            "AveRooms": 4,
            "AveBedrms": 1,
            "Population": 800,
            "AveOccup": 2,
            "Latitude": 37,
            "Longitude": -122
        }
    ]

    # Test 3: Three single predictions
    for index, record in enumerate(records, start=1):

        response = requests.post(
            f"{BASE_URL}/predict",
            json=record,
            timeout=30
        )

        data = response.json()

        check(
            f"Single prediction {index}",
            response.status_code == 200
            and "predicted_median_value" in data,
            f"HTTP {response.status_code}"
        )

    # Test 4: Invalid input
    invalid_record = records[0].copy()
    invalid_record["MedInc"] = -1

    response = requests.post(
        f"{BASE_URL}/predict",
        json=invalid_record,
        timeout=10
    )

    check(
        "Invalid input validation",
        response.status_code == 422,
        f"HTTP {response.status_code}"
    )

    # Test 5: Batch prediction
    response = requests.post(
        f"{BASE_URL}/predict/batch",
        json={"records": records},
        timeout=30
    )

    batch_data = response.json()

    check(
        "Batch prediction",
        response.status_code == 200
        and batch_data.get("count") == 3
        and len(batch_data.get("predictions", [])) == 3,
        f"HTTP {response.status_code}"
    )

    # Test 6: Statistics
    response = requests.get(
        f"{BASE_URL}/stats",
        timeout=10
    )

    stats_data = response.json()

    check(
        "API statistics",
        response.status_code == 200
        and "total_predictions_served" in stats_data
        and stats_data.get("airflow_batch_summary", {}).get(
            "prediction_count"
        ) == 2064,
        f"HTTP {response.status_code}"
    )

    # Test 7: Model reload
    response = requests.post(
        f"{BASE_URL}/model/reload",
        timeout=30
    )

    reload_data = response.json()

    check(
        "Model reload",
        response.status_code == 200
        and reload_data.get("status") == "reloaded",
        f"HTTP {response.status_code}"
    )

    # Final summary
    print("\n===================================")
    print(" TEST SUMMARY")
    print("===================================")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Total:  {passed + failed}")

    if failed == 0:
        print("\nALL TESTS PASSED!")
    else:
        print("\nSOME TESTS FAILED!")

    print("===================================\n")

    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
