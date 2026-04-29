from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import pandas as pd
import joblib
import xgboost as xgb
import os
import sys
from datetime import datetime

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from model.train import preprocess, CATEGORICAL_COLS, NUMERICAL_COLS
from monitoring.logger import log_prediction
from monitoring.scheduler import start_scheduler

app = FastAPI(title="Fraud Detection API", version="1.0")

# Load model and encoders at startup — not on every request
model = None
encoders = None
response_version = None

@app.on_event("startup")
def load_model():
    global model, encoders, response_version
    try:
        current_model_path = os.path.join(base_dir, 'model/artifacts/current_model.json')
        encoders_path = os.path.join(base_dir, 'model/artifacts/encoders.pkl')
        model = xgb.XGBClassifier()
        model.load_model(current_model_path)
        encoders = joblib.load(encoders_path)
        response_version = get_current_version()
        print(f"[STARTUP] Model loaded. Version: {response_version}")
    except Exception as e:
        print(f"[STARTUP ERROR] Could not load model: {e}")

    start_scheduler()

def get_current_version() -> str:
    version_path = os.path.join(base_dir, 'model/artifacts/current_version.txt')
    if os.path.exists(version_path):
        with open(version_path) as f:
            return f.read().strip()
    return "v1"

# Pydantic model defines and validates the request schema
class Transaction(BaseModel):
    transaction_id: str
    TransactionAmt: float
    ProductCD: Optional[str] = None
    card4: Optional[str] = None
    card6: Optional[str] = None
    P_emaildomain: Optional[str] = None
    R_emaildomain: Optional[str] = None
    DeviceType: Optional[str] = None
    DeviceInfo: Optional[str] = None
    id_30: Optional[str] = None
    id_31: Optional[str] = None

class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    predicted_label: int       # 1 = fraud, 0 = not fraud
    confidence: float
    model_version: str
    timestamp: str

@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: Transaction):
    global model, encoders, response_version

    if model is None or encoders is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    # Reload model if version has changed (hot swap after retraining)
    current_version = get_current_version()
    if response_version != current_version:
        print(f"[HOT SWAP] Loading new model version {current_version}")
        current_model_path = os.path.join(base_dir, 'model/artifacts/current_model.json')
        model = xgb.XGBClassifier()
        model.load_model(current_model_path)
        response_version = current_version

    # Build input DataFrame
    input_data = transaction.dict(exclude={'transaction_id'})
    input_df = pd.DataFrame([input_data])

    # Preprocess using saved encoders
    input_enc = preprocess(input_df, encoders=encoders, fit=False)
    input_enc = input_enc[CATEGORICAL_COLS + NUMERICAL_COLS]

    # Get probability scores for both classes
    proba = model.predict_proba(input_enc)[0]
    fraud_prob = float(proba[1])
    predicted_label = int(fraud_prob >= 0.5)

    response = PredictionResponse(
        transaction_id=transaction.transaction_id,
        fraud_probability=round(fraud_prob, 4),
        predicted_label=predicted_label,
        confidence=round(max(proba), 4),   # confidence = probability of predicted class
        model_version=current_version,
        timestamp=datetime.utcnow().isoformat()
    )

    # Log to TimescaleDB asynchronously
    log_prediction(transaction, response)

    return response

@app.get("/health")
def health():
    """Returns system health — drift score, model version, last retrain."""
    return {
        "status": "healthy",
        "model_version": get_current_version(),
        "timestamp": datetime.utcnow().isoformat()
    }

@app.get("/metrics")
def metrics():
    """Returns prediction volume and average confidence from the last hour."""
    from monitoring.logger import get_db_connection
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("""
            SELECT
                COUNT(*) as total_predictions,
                AVG(confidence) as avg_confidence,
                SUM(predicted_label) as fraud_count,
                model_version
            FROM predictions
            WHERE time > NOW() - INTERVAL '1 hour'
            GROUP BY model_version
            ORDER BY model_version DESC
            LIMIT 1
        """)
        row = cur.fetchone()
        conn.close()

        if row:
            return {
                "last_hour_predictions": row[0],
                "avg_confidence": round(float(row[1]), 4),
                "fraud_count": row[2],
                "model_version": row[3]
            }
        return {"message": "No predictions in the last hour"}
    except Exception as e:
         return {"error": str(e)}
