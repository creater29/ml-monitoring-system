from fastapi.testclient import TestClient
import pytest
import sys
import os
import joblib
from unittest.mock import patch, MagicMock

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
    # Because app has startup events that might load real models,
    # we simulate the scenario where models aren't loaded by explicitly setting them to None.
    import serving.api as api
    original_model = api.model
    original_encoders = api.encoders

    api.model = None
    api.encoders = None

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

    # Restore
    api.model = original_model
    api.encoders = original_encoders

@patch('serving.api.log_prediction')
@patch('serving.api.get_current_version', return_value="v_mock")
@patch('xgboost.XGBClassifier.load_model')
def test_predict_happy_path(mock_load, mock_version, mock_log):
    # Mock the model and encoders
    import serving.api as api
    from model.train import CATEGORICAL_COLS, NUMERICAL_COLS

    mock_model = MagicMock()
    # Return a dummy probability vector [prob_class_0, prob_class_1]
    mock_model.predict_proba.return_value = [[0.2, 0.8]]

    mock_encoders = MagicMock()

    api.model = mock_model
    api.encoders = mock_encoders
    api.response_version = "v_mock"

    with patch('serving.api.preprocess') as mock_preprocess:
        import pandas as pd
        # Return a dataframe with the exact columns needed
        cols = CATEGORICAL_COLS + NUMERICAL_COLS
        mock_preprocess.return_value = pd.DataFrame([{c: 1 for c in cols}])

        payload = {
            "transaction_id": "test_happy_path",
            "TransactionAmt": 1000.0,
            "ProductCD": "C",
            "card4": "mastercard",
            "card6": "credit"
        }

        response = client.post("/predict", json=payload)

        assert response.status_code == 200
        data = response.json()
        assert data["transaction_id"] == "test_happy_path"
        assert data["predicted_label"] == 1
        assert data["fraud_probability"] == 0.8
        assert data["confidence"] == 0.8
        assert data["model_version"] == "v_mock"

        # Verify logging was called
        mock_log.assert_called_once()
