
import joblib
import numpy as np
import pandas as pd
import time
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# -------------------------------------------------
# 1. CONFIGURATION
# -------------------------------------------------

DATA_PATH = Path("data") / "creditcard.csv"
OUTPUT_PATH = Path("sentinelguard_xgboost.pkl")

RANDOM_STATE = 42
FPR_LIMIT = 0.05

print("\n========== SENTINELGUARD XGBOOST TRAINING ==========\n")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}. Check its location."
    )

# -------------------------------------------------
# 2. LOAD AND PREPARE DATA
# -------------------------------------------------

print("Loading dataset...")

data = pd.read_csv(DATA_PATH)
data = data.drop_duplicates().reset_index(drop=True)

features = [col for col in data.columns if col != "Class"]

X = data[features].copy()
y = data["Class"].astype(int)

print("Dataset shape:", X.shape)
print("Fraud transactions:", int(y.sum()))
print("Legitimate transactions:", int((y == 0).sum()))

# -------------------------------------------------
# 3. TRAIN / VALIDATION / TEST SPLIT
# -------------------------------------------------

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y_train_full
)

print("\nTraining rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Test rows:", len(X_test))

# -------------------------------------------------
# 4. SCALE FEATURES
# -------------------------------------------------

print("\nScaling features...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# -------------------------------------------------
# 5. APPLY SMOTE TO TRAINING DATA ONLY
# -------------------------------------------------

print("\nApplying SMOTE to training data...")

smote = SMOTE(
    sampling_strategy=0.10,
    random_state=RANDOM_STATE
)

X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train_scaled, y_train
)

print("Before SMOTE:", y_train.value_counts().to_dict())
print("After SMOTE:", pd.Series(y_train_resampled).value_counts().to_dict())

# -------------------------------------------------
# 6. COMPARE THREE XGBOOST CONFIGURATIONS
# -------------------------------------------------

configurations = [
    {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 200},
    {"max_depth": 6, "learning_rate": 0.05, "n_estimators": 200},
    {"max_depth": 5, "learning_rate": 0.10, "n_estimators": 250}
]

best_model = None
best_threshold = 0.5
best_recall = -1
best_f1 = -1
best_config = None
best_validation_metrics = None

print("\n========== MODEL COMPARISON ==========")

for index, config in enumerate(configurations, start=1):

    print(f"\nTraining configuration {index}: {config}")

    model = XGBClassifier(
        max_depth=config["max_depth"],
        learning_rate=config["learning_rate"],
        n_estimators=config["n_estimators"],
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X_train_resampled, y_train_resampled)

    val_probabilities = model.predict_proba(X_val_scaled)[:, 1]

    # Find the highest recall while respecting the FPR limit.
    thresholds = np.linspace(0.01, 0.99, 100)
    config_best = None

    for threshold in thresholds:

        val_predictions = (
            val_probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val, val_predictions, labels=[0, 1]
        ).ravel()

        fpr = fp / (fp + tn) if (fp + tn) else 0

        recall = recall_score(
            y_val, val_predictions, zero_division=0
        )

        precision = precision_score(
            y_val, val_predictions, zero_division=0
        )

        f1 = f1_score(
            y_val, val_predictions, zero_division=0
        )

        if fpr <= FPR_LIMIT:
            candidate = {
                "threshold": float(threshold),
                "recall": float(recall),
                "precision": float(precision),
                "f1": float(f1),
                "fpr": float(fpr)
            }

            if config_best is None or (
                candidate["recall"], candidate["f1"]
            ) > (
                config_best["recall"], config_best["f1"]
            ):
                config_best = candidate

    if config_best is None:
        print("No threshold satisfied the FPR limit.")
        continue

    print("Best validation threshold:", config_best["threshold"])
    print("Validation recall:", round(config_best["recall"], 4))
    print("Validation F1:", round(config_best["f1"], 4))
    print("Validation FPR:", round(config_best["fpr"], 6))

    if (
    config_best["recall"] >= 0.80
    and config_best["fpr"] < 0.05
    and config_best["f1"] > best_f1):
        best_model = model
        best_threshold = config_best["threshold"]
        best_recall = config_best["recall"]
        best_f1 = config_best["f1"]
        best_config = config
        best_validation_metrics = config_best

# -------------------------------------------------
# 7. EVALUATE BEST MODEL ON UNTOUCHED TEST DATA
# -------------------------------------------------

if best_model is None:
    raise RuntimeError("No suitable XGBoost model was selected.")

print("\n========== FINAL TEST EVALUATION ==========")

start = time.perf_counter()

test_probabilities = best_model.predict_proba(
    X_test_scaled
)[:, 1]

elapsed = time.perf_counter() - start

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

accuracy = accuracy_score(y_test, test_predictions)
precision = precision_score(y_test, test_predictions, zero_division=0)
recall = recall_score(y_test, test_predictions, zero_division=0)
f1 = f1_score(y_test, test_predictions, zero_division=0)

tn, fp, fn, tp = confusion_matrix(
    y_test, test_predictions, labels=[0, 1]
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
    "threshold": float(best_threshold),
    "test_samples": int(len(X_test)),
    "true_positives": int(tp),
    "false_positives": int(fp),
    "true_negatives": int(tn),
    "false_negatives": int(fn),
    "validation_metrics": best_validation_metrics
}

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nSelected configuration:", best_config)

# -------------------------------------------------
# 8. SAVE XGBOOST MODEL SEPARATELY
# -------------------------------------------------

saved_model = {
    "model": best_model,
    "scaler": scaler,
    "features": features,
    "threshold": best_threshold,
    "metrics": metrics,
    "model_name": "XGBoost with SMOTE"
}

joblib.dump(saved_model, OUTPUT_PATH)

print("\nNew XGBoost model saved to:", OUTPUT_PATH)
print("Original Random Forest model remains unchanged.")
print("\n========== TRAINING COMPLETE ==========")
