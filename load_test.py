
import time
import requests
import statistics

API_URL = "http://127.0.0.1:8001/predict"

# Prepare a sample transaction with all 30 features
features = {"Time": 0, "Amount": 0}

for i in range(1, 29):
    features[f"V{i}"] = 0

payload = {"features": features}

TOTAL_REQUESTS = 100
response_times = []
successful = 0
failed = 0

print("\n========== SENTINELGUARD LOAD TEST ==========")

for i in range(TOTAL_REQUESTS):
    start = time.perf_counter()

    try:
        response = requests.post(
            API_URL,
            json=payload,
            timeout=10
        )

        elapsed = (time.perf_counter() - start) * 1000

        if response.status_code == 200:
            successful += 1
            response_times.append(elapsed)
        else:
            failed += 1

    except requests.RequestException:
        failed += 1

print("\n========== LOAD TEST RESULTS ==========")
print("Total Requests:", TOTAL_REQUESTS)
print("Successful Requests:", successful)
print("Failed Requests:", failed)

if response_times:
    print("Average Response Time:", round(statistics.mean(response_times), 2), "ms")
    print("Minimum Response Time:", round(min(response_times), 2), "ms")
    print("Maximum Response Time:", round(max(response_times), 2), "ms")
    print("Median Response Time:", round(statistics.median(response_times), 2), "ms")

print("========================================")
