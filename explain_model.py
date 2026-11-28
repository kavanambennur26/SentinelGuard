
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split

print("\n========== SENTINELGUARD XGBOOST SHAP ==========\n")

# 1. LOAD THE TUNED XGBOOST ARTIFACT
MODEL_PATH = Path("sentinelguard_xgboost_tuned.pkl")
DATA_PATH = Path("data") / "creditcard.csv"

artifact = joblib.load(MODEL_PATH)

pipeline = artifact["model"]
features = artifact["features"]

# Extract fitted preprocessing and XGBoost model
scaler = pipeline.named_steps["scaler"]
xgb_model = pipeline.named_steps["model"]

print("Loaded model:", artifact["model_name"])
print("Model type:", type(xgb_model).__name__)

# 2. LOAD AND CLEAN DATASET
data = pd.read_csv(DATA_PATH)
data = data.drop_duplicates()

X = data[features]
y = data["Class"]

# Recreate the original test split
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 3. SELECT A SAMPLE
sample = X_test.sample(
    n=min(500, len(X_test)),
    random_state=42
).copy()

# Apply the fitted scaler
scaled_sample = scaler.transform(sample)

print("Sample shape:", scaled_sample.shape)
print("Calculating SHAP values...")

# 4. EXPLAIN THE XGBOOST CLASSIFIER
explainer = shap.TreeExplainer(xgb_model)

shap_values = explainer(scaled_sample)

# 5. GENERATE GLOBAL SUMMARY
print("Generating SHAP summary plot...")

plt.figure()

shap.summary_plot(
    shap_values,
    scaled_sample,
    feature_names=features,
    show=False
)

plt.tight_layout()
plt.savefig(
    "shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# 6. GENERATE INDIVIDUAL EXPLANATION
print("Generating individual transaction explanation...")

probabilities = pipeline.predict_proba(sample)[:, 1]

row_index = int(probabilities.argmax())

plt.figure()

shap.plots.waterfall(
    shap_values[row_index],
    max_display=12,
    show=False
)

plt.tight_layout()
plt.savefig(
    "shap_transaction_explanation.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("\n========== SHAP COMPLETED ==========")
print("Model: SentinelGuard Tuned XGBoost")
print("Created: shap_summary.png")
print("Created: shap_transaction_explanation.png")
print("Highest sample fraud probability:", round(
    float(probabilities[row_index]), 6
))
print("\n====================================\n")
