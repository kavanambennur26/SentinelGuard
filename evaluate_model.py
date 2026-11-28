
import joblib
import pandas as pd
import shutil
import time
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

MODEL_PATH = Path("sentinelguard_model.pkl")
DATA_PATH = Path("data") / "creditcard.csv"

print("\n========== SENTINELGUARD EVALUATION ==========\n")

# Load existing model
saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
scaler = saved_data["scaler"]
features = saved_data["features"]
threshold = saved_data["threshold"]

# Load and clean dataset
data = pd.read_csv(DATA_PATH)
data = data.drop_duplicates().reset_index(drop=True)

X = data[features].copy()
y = data["Class"].astype(int)

# Reconstruct the earlier 80:20 stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Test transactions:", len(X_test))
print("Test fraud cases:", int(y_test.sum()))

# Apply the saved scaler to the correct columns
X_test = X_test.copy()

scaled_values = scaler.transform(X_test[["Time", "Amount"]])
X_test.loc[:, ["Time", "Amount"]] = scaled_values

# Measure prediction latency
start = time.perf_counter()
probabilities = model.predict_proba(X_test)[:, 1]
elapsed = time.perf_counter() - start

predictions = (probabilities >= threshold).astype(int)

# Calculate genuine test metrics
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

fpr = fp / (fp + tn) if (fp + tn) else 0
latency_ms = (elapsed / len(X_test)) * 1000

metrics = {
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1": float(f1),
    "false_positive_rate": float(fpr),
    "inference_latency_ms": float(latency_ms),
    "threshold": float(threshold),
    "test_samples": int(len(X_test)),
    "true_positives": int(tp),
    "false_positives": int(fp),
    "true_negatives": int(tn),
    "false_negatives": int(fn)
}

# Display results before saving
print("\n========== TEST RESULTS ==========")
for key, value in metrics.items():
    print(f"{key}: {value}")

# Create backup before updating model file
backup_path = Path("sentinelguard_model_backup.pkl")
shutil.copy2(MODEL_PATH, backup_path)

# Save metrics inside existing model dictionary
saved_data["metrics"] = metrics
joblib.dump(saved_data, MODEL_PATH)

print("\nMetrics saved successfully!")
print("Original model backup:", backup_path)
print("\n========== COMPLETE ==========")
