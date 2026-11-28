
import pandas as pd
from scipy.stats import ks_2samp

print("\n========== SENTINELGUARD ADVANCED DRIFT MONITOR ==========\n")

# Load dataset
data = pd.read_csv("data/creditcard.csv")
data = data.drop_duplicates()

# Model features (Time is monitored separately)
features = [
    f"V{i}" for i in range(1, 29)
] + ["Amount"]

# Divide chronologically into reference and current periods
split_point = int(len(data) * 0.70)

reference = data.iloc[:split_point]
current = data.iloc[split_point:]

# Use equal-sized random samples
sample_size = min(5000, len(reference), len(current))

reference_sample = reference[features].sample(
    n=sample_size, random_state=42
)

current_sample = current[features].sample(
    n=sample_size, random_state=42
)

print("Reference sample:", sample_size)
print("Current sample:", sample_size)

results = []

for feature in features:
    statistic, p_value = ks_2samp(
        reference_sample[feature],
        current_sample[feature]
    )

    # Practical drift threshold
    drift_detected = (
        p_value < 0.01 and statistic >= 0.10
    )

    results.append({
        "Feature": feature,
        "KS Statistic": round(statistic, 5),
        "P-Value": p_value,
        "Status": "Drift Detected" if drift_detected else "No Significant Drift"
    })

report = pd.DataFrame(results)

drift_count = (
    report["Status"] == "Drift Detected"
).sum()

print("\nDRIFT MONITORING REPORT\n")
print(report.to_string(index=False))

print("\nDrifted features:", drift_count)
print("Total monitored features:", len(features))

# Time is expected to differ between chronological periods
print("\nTime feature is excluded from the drift count.")
print("It is a chronological field in this dataset.")

if drift_count > 0:
    print("\nWARNING: Potential feature distribution changes detected.")
else:
    print("\nNo significant practical feature drift detected.")

report.to_csv("drift_report.csv", index=False)

print("\nReport saved as drift_report.csv")
print("\n========================================================\n")
