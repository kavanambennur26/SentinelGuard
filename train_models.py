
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

print("\n========== SENTINELGUARD MODEL IMPROVEMENT ==========\n")

# 1. LOAD DATASET
data = pd.read_csv(Path("data") / "creditcard.csv")
data = data.drop_duplicates()

X = data.drop(columns=["Class"])
y = data["Class"]

print("Dataset loaded:", X.shape)
print("Fraud transactions:", int(y.sum()))
print("Legitimate transactions:", int((y == 0).sum()))

# 2. TRAIN / VALIDATION / TEST SPLIT
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full,
    test_size=0.20,
    random_state=42,
    stratify=y_train_full
)

print("\nDATA SPLIT")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

# 3. LOGISTIC REGRESSION BASELINE
print("\nTraining Logistic Regression...")

lr_scaler = StandardScaler()

X_train_lr = lr_scaler.fit_transform(X_train)
X_val_lr = lr_scaler.transform(X_val)

lr_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

lr_model.fit(X_train_lr, y_train)

# 4. XGBOOST WITH SMOTE AND GRID SEARCH
print("\nStarting XGBoost hyperparameter tuning...")
print("This may take some time.")

xgb_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("smote", SMOTE(
        sampling_strategy=0.10,
        random_state=42
    )),
    ("model", XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=2,
        tree_method="hist"
    ))
])

parameter_grid = {
    "model__n_estimators": [150, 250],
    "model__max_depth": [4, 5],
    "model__learning_rate": [0.05]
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

print("\nBest parameters:")
print(grid_search.best_params_)

best_pipeline = grid_search.best_estimator_

# 5. SELECT THRESHOLD USING VALIDATION DATA
val_probabilities = best_pipeline.predict_proba(X_val)[:, 1]

best_threshold = 0.50
best_f1 = -1

for threshold in np.linspace(0.01, 0.99, 100):

    predictions = (val_probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    fpr = fp / (fp + tn) if (fp + tn) else 0

    if recall >= 0.80 and fpr < 0.05:

        score = f1_score(
            y_val, predictions, zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

print(f"\nSelected threshold: {best_threshold:.4f}")

# 6. EVALUATE BOTH MODELS ON TEST DATA
print("\n========== MODEL COMPARISON ==========")

X_test_lr = lr_scaler.transform(X_test)

lr_test_prob = lr_model.predict_proba(X_test_lr)[:, 1]
lr_test_pred = (lr_test_prob >= 0.50).astype(int)

xgb_test_prob = best_pipeline.predict_proba(X_test)[:, 1]
xgb_test_pred = (xgb_test_prob >= best_threshold).astype(int)


def evaluate_model(name, actual, predicted):

    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    fpr = fp / (fp + tn) if (fp + tn) else 0

    print(f"\n{name}")
    print("------------------------------")
    print(f"Accuracy : {accuracy_score(actual, predicted):.4f}")
    print(f"Precision: {precision_score(actual, predicted, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(actual, predicted, zero_division=0):.4f}")
    print(f"F1 Score : {f1_score(actual, predicted, zero_division=0):.4f}")
    print(f"FPR      : {fpr:.6f}")
    print(f"TP: {tp} | FP: {fp} | TN: {tn} | FN: {fn}")


evaluate_model("LOGISTIC REGRESSION", y_test, lr_test_pred)
evaluate_model("TUNED XGBOOST", y_test, xgb_test_pred)

# 7. CALCULATE TEST METRICS
tn, fp, fn, tp = confusion_matrix(
    y_test, xgb_test_pred, labels=[0, 1]
).ravel()

test_metrics = {
    "accuracy": float(accuracy_score(y_test, xgb_test_pred)),
    "precision": float(precision_score(y_test, xgb_test_pred, zero_division=0)),
    "recall": float(recall_score(y_test, xgb_test_pred, zero_division=0)),
    "f1_score": float(f1_score(y_test, xgb_test_pred, zero_division=0)),
    "false_positive_rate": float(fp / (fp + tn))
}

# 8. CALCULATE VALIDATION AVERAGE PRECISION
val_ap = average_precision_score(y_val, val_probabilities)

# 9. SAVE MODEL AND EVALUATION METRICS
artifact = {
    "model": best_pipeline,
    "scaler": None,
    "features": list(X.columns),
    "threshold": float(best_threshold),
    "model_name": "SentinelGuard Tuned XGBoost",
    "best_parameters": grid_search.best_params_,
    "validation_average_precision": float(val_ap),
    "evaluation_metrics": test_metrics
}

joblib.dump(
    artifact,
    "sentinelguard_xgboost_tuned.pkl"
)

print("\n========== SAVED MODEL DETAILS ==========")
print("Threshold:", round(best_threshold, 4))
print("Validation Average Precision:", round(val_ap, 4))
print("Test Metrics:", test_metrics)

print("\nTuned model saved successfully!")
print("File: sentinelguard_xgboost_tuned.pkl")

print("\n========== TRAINING COMPLETED ==========\n")
