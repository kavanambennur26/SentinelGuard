
import joblib
import pandas as pd
import time
from pathlib import Path

print("\n========== SENTINELGUARD LATENCY BENCHMARK ==========\n")

MODEL_PATH = Path("sentinelguard_xgboost_tuned.pkl")
DATA_PATH = Path("data") / "creditcard.csv"

# Load saved model
artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
features = artifact["features"]

# Load one real transaction for testing
data = pd.read_csv(DATA_PATH)
data = data.drop_duplicates()

sample = data.drop(columns=["Class"]).loc[:, features].iloc[[0]]

# Warm-up predictions
for _ in range(20):
    model.predict_proba(sample)

# Benchmark individual transaction predictions
iterations = 300

start_time = time.perf_counter()

for _ in range(iterations):
    model.predict_proba(sample)

end_time = time.perf_counter()

latency_ms = ((end_time - start_time) / iterations) * 1000

# Save measured latency in model artifact
if "evaluation_metrics" not in artifact:
    artifact["evaluation_metrics"] = {}

artifact["evaluation_metrics"]["inference_latency_ms"] = float(latency_ms)

joblib.dump(artifact, MODEL_PATH)

print(f"Average prediction latency: {latency_ms:.4f} ms")
print(f"Target (<100 ms): {'MET' if latency_ms < 100 else 'NOT MET'}")

print("\nLatency saved successfully!")
print("\n========== BENCHMARK COMPLETED ==========\n")
