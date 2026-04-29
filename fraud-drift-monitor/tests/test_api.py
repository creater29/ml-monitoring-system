from fastapi.testclient import TestClient
import pytest
import sys
import os

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from serving.api import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert "model_version" in response.json()

def test_predict_model_not_loaded():
    payload = {
        "transaction_id": "test_1",
        "TransactionAmt": 100.5,
        "ProductCD": "W",
        "card4": "visa",
        "card6": "debit"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 503
    assert response.json()["detail"] == "Model not loaded yet."
