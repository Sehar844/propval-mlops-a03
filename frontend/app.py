
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="PropVal Analytics",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 PropVal Analytics")
st.caption("Machine Learning Property Valuation Dashboard")

# Sidebar
st.sidebar.header("API Connection")
st.sidebar.write(f"API: {API_URL}")

if st.sidebar.button("Check API Health"):
    try:
        response = requests.get(f"{API_URL}/health", timeout=10)
        st.sidebar.json(response.json())
    except requests.RequestException as error:
        st.sidebar.error(str(error))

# Input features
st.header("Property Details")

col1, col2, col3, col4 = st.columns(4)

with col1:
    med_inc = st.number_input("Median Income", min_value=0.01, value=3.5)
    house_age = st.number_input("House Age", min_value=1.0, max_value=52.0, value=25.0)

with col2:
    ave_rooms = st.number_input("Average Rooms", min_value=0.01, value=5.0)
    ave_bedrms = st.number_input("Average Bedrooms", min_value=0.01, value=1.0)

with col3:
    population = st.number_input("Population", min_value=1.0, value=1000.0)
    ave_occup = st.number_input("Average Occupancy", min_value=0.01, value=3.0)

with col4:
    latitude = st.number_input("Latitude", min_value=32.0, max_value=42.0, value=34.0)
    longitude = st.number_input("Longitude", min_value=-125.0, max_value=-114.0, value=-120.0)

property_data = {
    "MedInc": med_inc,
    "HouseAge": house_age,
    "AveRooms": ave_rooms,
    "AveBedrms": ave_bedrms,
    "Population": population,
    "AveOccup": ave_occup,
    "Latitude": latitude,
    "Longitude": longitude
}

st.divider()

# Prediction
st.subheader("Property Prediction")

if st.button("Predict Property Value", type="primary"):
    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=property_data,
            timeout=30
        )

        if response.status_code == 200:
            result = response.json()
            st.success("Prediction completed successfully!")
            st.metric(
                "Predicted Median House Value",
                f"${result['predicted_median_value']:.4f}"
            )
            st.write("Model Version:", result["model_version"])
            st.write("Latency:", result["latency_ms"], "ms")
        else:
            st.error(f"API Error: {response.status_code}")
            st.json(response.json())

    except requests.RequestException as error:
        st.error(f"Connection error: {error}")

st.divider()

# Model and batch statistics
st.header("Model Information & Batch Statistics")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Model Information")
    if st.button("Load Model Information"):
        try:
            response = requests.get(f"{API_URL}/model/info", timeout=10)
            response.raise_for_status()
            info = response.json()

            st.metric("Model Version", info["model_version"])
            st.write("Model Family:", info["model_family"])
            st.write("R² Score:", info["r2"])
            st.write("RMSE:", info["rmse"])
            st.write("MAE:", info["mae"])
            st.write("Features:", info["feature_names"])
        except requests.RequestException as error:
            st.error(str(error))

with col2:
    st.subheader("Batch Statistics")
    if st.button("Load Batch Statistics"):
        try:
            response = requests.get(f"{API_URL}/stats", timeout=10)
            response.raise_for_status()
            stats = response.json()

            st.metric(
                "Total Predictions Served",
                stats["total_predictions_served"]
            )
            st.metric(
                "Mean Response Latency",
                f"{stats['mean_response_latency_ms']:.2f} ms"
            )

            st.write("Airflow Batch Summary")
            st.json(stats["airflow_batch_summary"])
        except requests.RequestException as error:
            st.error(str(error))

st.divider()

# Model reload
st.header("Model Management")

if st.button("Reload Champion Model"):
    try:
        response = requests.post(
            f"{API_URL}/model/reload",
            timeout=30
        )
        response.raise_for_status()
        st.success("Champion model reloaded successfully!")
        st.json(response.json())
    except requests.RequestException as error:
        st.error(str(error))

st.divider()

# Four manual API tests
st.header("Manual API Tests")

if st.button("Run All 4 Manual Tests"):
    results = []

    # Test 1: Health
    try:
        r = requests.get(f"{API_URL}/health", timeout=10)
        results.append(("Health endpoint", r.status_code == 200, r.status_code))
    except requests.RequestException:
        results.append(("Health endpoint", False, "Connection failed"))

    # Test 2: Valid prediction
    try:
        r = requests.post(
            f"{API_URL}/predict",
            json=property_data,
            timeout=30
        )
        results.append(("Valid prediction", r.status_code == 200, r.status_code))
    except requests.RequestException:
        results.append(("Valid prediction", False, "Connection failed"))

    # Test 3: Invalid input
    try:
        invalid_data = property_data.copy()
        invalid_data["MedInc"] = -1
        r = requests.post(
            f"{API_URL}/predict",
            json=invalid_data,
            timeout=10
        )
        results.append(("Invalid input validation", r.status_code == 422, r.status_code))
    except requests.RequestException:
        results.append(("Invalid input validation", False, "Connection failed"))

    # Test 4: Batch prediction
    try:
        batch_data = {
            "records": [property_data, property_data, property_data]
        }
        r = requests.post(
            f"{API_URL}/predict/batch",
            json=batch_data,
            timeout=30
        )
        results.append(("Batch prediction", r.status_code == 200, r.status_code))
    except requests.RequestException:
        results.append(("Batch prediction", False, "Connection failed"))

    passed = 0
    for name, success, status in results:
        if success:
            st.success(f"PASS: {name} (HTTP {status})")
            passed += 1
        else:
            st.error(f"FAIL: {name} ({status})")

    st.metric("Manual Tests Passed", f"{passed}/4")
