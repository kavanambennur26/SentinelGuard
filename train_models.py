
import time
import joblib
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score
)

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier


# ==========================================================
# SENTINELGUARD PERFORMANCE REQUIREMENTS
# ==========================================================

RECALL_TARGET = 0.85
VALIDATION_RECALL_TARGET = 0.90

FPR_TARGET = 0.01
MAX_VALIDATION_FPR = 0.0099

LATENCY_TARGET_MS = 100

DATA_PATH = Path("data") / "creditcard.csv"
MODEL_PATH = "sentinelguard_xgboost_weighted_candidate.pkl"


print("\n========== SENTINELGUARD MODEL IMPROVEMENT ==========\n")

print("REQUIRED PERFORMANCE TARGETS")
print("Recall:", ">= 85%")
print("False Positive Rate:", "< 1%")
print("Inference Latency:", "< 100 ms")


# ==========================================================
# 1. LOAD DATASET
# ==========================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

data = pd.read_csv(DATA_PATH)

data = data.drop_duplicates()

if "Class" not in data.columns:
    raise ValueError("Dataset must contain a Class column.")

if data.isnull().values.any():
    raise ValueError("Dataset contains missing values.")

X = data.drop(columns=["Class"])
y = data["Class"]

print("\nDATASET INFORMATION")
print("Dataset shape:", X.shape)
print("Fraud transactions:", int(y.sum()))
print("Legitimate transactions:", int((y == 0).sum()))


# ==========================================================
# 2. TRAIN / VALIDATION / TEST SPLIT
# ==========================================================

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.20,
    random_state=42,
    stratify=y_train_full
)

print("\nDATA SPLIT")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# ==========================================================
# 3. LOGISTIC REGRESSION BASELINE
# ==========================================================

print("\nTraining Logistic Regression...")

lr_scaler = StandardScaler()

X_train_lr = lr_scaler.fit_transform(X_train)
X_test_lr = lr_scaler.transform(X_test)

lr_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

lr_model.fit(X_train_lr, y_train)


# ==========================================================
# 4. XGBOOST WITH CLASS WEIGHTING
# ==========================================================

print("\nStarting class-weighted XGBoost tuning...")
print("Testing different fraud class weights.")

xgb_pipeline = Pipeline([
    ("scaler", StandardScaler()),

    ("model", XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=2,
        tree_method="hist"
    ))
])

parameter_grid = {
    "model__n_estimators": [250, 400],
    "model__max_depth": [3, 4],
    "model__learning_rate": [0.05],
    "model__scale_pos_weight": [10, 25, 50, 100]
}

grid_search = GridSearchCV(
    estimator=xgb_pipeline,
    param_grid=parameter_grid,
    scoring="average_precision",
    cv=2,
    n_jobs=1,
    verbose=1
)

grid_search.fit(X_train, y_train)

best_pipeline = grid_search.best_estimator_

print("\nBEST CLASS-WEIGHTED PARAMETERS")
print(grid_search.best_params_)



# ==========================================================
# 5. VALIDATION THRESHOLD OPTIMIZATION
# ==========================================================

print("\nAnalyzing validation recall and false-positive trade-off...")

val_probabilities = best_pipeline.predict_proba(X_val)[:, 1]

threshold_candidates = np.linspace(0.001, 0.999, 5000)

threshold_results = []

for threshold in threshold_candidates:

    predictions = (val_probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    recall = recall_score(y_val, predictions, zero_division=0)
    precision = precision_score(y_val, predictions, zero_division=0)
    f1 = f1_score(y_val, predictions, zero_division=0)

    fpr = fp / (fp + tn) if (fp + tn) else 0

    threshold_results.append({
        "threshold": float(threshold),
        "recall": float(recall),
        "precision": float(precision),
        "f1_score": float(f1),
        "fpr": float(fpr)
    })


# Find thresholds satisfying the required FPR
fpr_candidates = [
    item for item in threshold_results
    if item["fpr"] < MAX_VALIDATION_FPR
]

if not fpr_candidates:
    raise RuntimeError(
        "No validation threshold satisfies FPR < 1%. "
        "Further model optimization is required."
    )


# Select the highest validation recall under the FPR limit
best_candidate = max(
    fpr_candidates,
    key=lambda item: (
        item["recall"],
        item["precision"],
        item["f1_score"]
    )
)

best_threshold = best_candidate["threshold"]

# Define validation_metrics for the model artifact
validation_metrics = {
    "recall": best_candidate["recall"],
    "precision": best_candidate["precision"],
    "f1_score": best_candidate["f1_score"],
    "false_positive_rate": best_candidate["fpr"]
}

diagnostics_df = pd.DataFrame(threshold_results)

diagnostics_df.to_csv(
    "threshold_diagnostics.csv",
    index=False
)

print("\n========== SELECTED VALIDATION RESULTS ==========")
print("Threshold:", best_threshold)
print("Recall:", validation_metrics["recall"])
print("Precision:", validation_metrics["precision"])
print("F1 Score:", validation_metrics["f1_score"])
print("FPR:", validation_metrics["false_positive_rate"])

print("\nSaved threshold_diagnostics.csv")

# ==========================================================
# 6. EVALUATION FUNCTION
# ==========================================================

def evaluate_model(name, actual, predicted, probabilities=None):

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    fpr = fp / (fp + tn) if (fp + tn) else 0

    metrics = {
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),

        "precision": float(
            precision_score(actual, predicted, zero_division=0)
        ),

        "recall": float(
            recall_score(actual, predicted, zero_division=0)
        ),

        "f1_score": float(
            f1_score(actual, predicted, zero_division=0)
        ),

        "false_positive_rate": float(fpr),

        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn)
    }

    if probabilities is not None:
        metrics["average_precision"] = float(
            average_precision_score(actual, probabilities)
        )

    print(f"\n{name}")
    print("--------------------------------")

    print(f"Accuracy  : {metrics['accuracy']:.6f}")
    print(f"Precision : {metrics['precision']:.6f}")
    print(f"Recall    : {metrics['recall']:.6f}")
    print(f"F1 Score  : {metrics['f1_score']:.6f}")
    print(f"FPR       : {metrics['false_positive_rate']:.6f}")

    if "average_precision" in metrics:
        print(f"Average Precision: {metrics['average_precision']:.6f}")

    print(
        f"TP: {tp} | FP: {fp} | "
        f"TN: {tn} | FN: {fn}"
    )

    return metrics


# ==========================================================
# 7. LOGISTIC REGRESSION EVALUATION
# ==========================================================

print("\n========== MODEL COMPARISON ==========")

lr_test_probabilities = lr_model.predict_proba(X_test_lr)[:, 1]

lr_test_predictions = (
    lr_test_probabilities >= 0.50
).astype(int)

lr_test_metrics = evaluate_model(
    "LOGISTIC REGRESSION BASELINE",
    y_test,
    lr_test_predictions,
    lr_test_probabilities
)


# ==========================================================
# 8. FINAL XGBOOST TEST EVALUATION
# ==========================================================

print("\nEvaluating tuned XGBoost on untouched test data...")

xgb_test_probabilities = best_pipeline.predict_proba(X_test)[:, 1]

xgb_test_predictions = (
    xgb_test_probabilities >= best_threshold
).astype(int)

test_metrics = evaluate_model(
    "SENTINELGUARD TUNED XGBOOST",
    y_test,
    xgb_test_predictions,
    xgb_test_probabilities
)


# ==========================================================
# 9. INFERENCE LATENCY BENCHMARK
# ==========================================================

print("\nMeasuring inference latency...")

# Warm-up calls are excluded from timing.
sample = X_test.iloc[:1]

for _ in range(10):
    best_pipeline.predict_proba(sample)

latency_times = []

for _ in range(200):

    start = time.perf_counter()

    best_pipeline.predict_proba(sample)

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    latency_times.append(elapsed)

average_latency = float(np.mean(latency_times))
median_latency = float(np.median(latency_times))
maximum_latency = float(np.max(latency_times))

print("\nINFERENCE LATENCY")
print("------------------------------")
print("Average:", round(average_latency, 4), "ms")
print("Median:", round(median_latency, 4), "ms")
print("Maximum:", round(maximum_latency, 4), "ms")


# ==========================================================
# 10. VALIDATION AVERAGE PRECISION
# ==========================================================

validation_ap = average_precision_score(
    y_val,
    val_probabilities
)


# ==========================================================
# 11. PERFORMANCE TARGET VERIFICATION
# ==========================================================

recall_met = test_metrics["recall"] >= RECALL_TARGET

fpr_met = (
    test_metrics["false_positive_rate"] < FPR_TARGET
)

latency_met = average_latency < LATENCY_TARGET_MS

print("\n========== PERFORMANCE TARGET VERIFICATION ==========")

print(
    f"Recall >= 85%: "
    f"{'MET' if recall_met else 'NOT MET'} "
    f"({test_metrics['recall'] * 100:.2f}%)"
)

print(
    f"FPR < 1%: "
    f"{'MET' if fpr_met else 'NOT MET'} "
    f"({test_metrics['false_positive_rate'] * 100:.4f}%)"
)

print(
    f"Latency < 100 ms: "
    f"{'MET' if latency_met else 'NOT MET'} "
    f"({average_latency:.4f} ms)"
)


# ==========================================================
# 12. SAVE MODEL ARTIFACT
# ==========================================================

artifact = {
    "model": best_pipeline,
    "scaler": None,
    "features": list(X.columns),

    "threshold": float(best_threshold),

    "model_name": "SentinelGuard Tuned XGBoost",

    "best_parameters": grid_search.best_params_,

    "validation_average_precision": float(validation_ap),

    "validation_metrics": validation_metrics,

    "evaluation_metrics": test_metrics,

    "inference_latency_ms": average_latency,

    "performance_targets": {
        "recall_target": RECALL_TARGET,
        "false_positive_rate_target": FPR_TARGET,
        "latency_target_ms": LATENCY_TARGET_MS
    }
}

joblib.dump(artifact, MODEL_PATH)


# ==========================================================
# 13. FINAL SUMMARY
# ==========================================================

print("\n========== SAVED MODEL DETAILS ==========")

print("Model:", artifact["model_name"])
print("Threshold:", round(best_threshold, 6))
print("Validation AP:", round(validation_ap, 6))

print("\nTest Metrics:", test_metrics)

print("\nSaved file:", MODEL_PATH)

if recall_met and fpr_met and latency_met:

    print("\nALL THREE PERFORMANCE TARGETS ACHIEVED!")

else:

    print("\nNOT ALL PERFORMANCE TARGETS ARE MET.")
    print("Further model optimization may be required.")

print("\n========== TRAINING COMPLETED ==========\n")
