
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(
    title="SentinelGuard Fraud Detection API",
    description="Banking transaction fraud prediction service",
    version="1.0.0"
)

MODEL_PATH = Path("sentinelguard_xgboost_tuned.pkl")

if not MODEL_PATH.exists():
    raise FileNotFoundError("Tuned XGBoost model not found.")

artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
features = artifact["features"]
threshold = float(artifact["threshold"])


class Transaction(BaseModel):
    features: dict[str, float]


@app.get("/")
def home():
    return {
        "message": "SentinelGuard API is running",
        "model": artifact.get("model_name", "Tuned XGBoost")
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(transaction: Transaction):
    try:
        missing = [
            feature for feature in features
            if feature not in transaction.features
        ]

        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Missing features: {missing}"
            )

        input_data = pd.DataFrame(
            [[transaction.features[name] for name in features]],
            columns=features
        )

        if input_data.isna().any().any():
            raise HTTPException(
                status_code=400,
                detail="Feature values cannot be missing."
            )

        probability = float(model.predict_proba(input_data)[0, 1])
        prediction = int(probability >= threshold)

        return {
            "fraud_probability": round(probability, 6),
            "threshold": threshold,
            "prediction": prediction,
            "decision": (
                "Potential Fraud" if prediction == 1
                else "Legitimate"
            )
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
