import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score, classification_report
import mlflow
import mlflow.xgboost
import joblib
import json
import os
from datetime import datetime
import psycopg2
import sys

# Get absolute path to project root to allow importing model.train
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from model.train import preprocess, CATEGORICAL_COLS, NUMERICAL_COLS

# The eval harness pass rate required to promote a new model to production
EVAL_PASS_THRESHOLD = 0.80   # 80% of 20 test cases must pass

def get_current_model_version() -> str:
    """Reads which model version is currently live from a simple state file."""
    version_path = os.path.join(base_dir, 'model/artifacts/current_version.txt')
    if os.path.exists(version_path):
        with open(version_path) as f:
            return f.read().strip()
    return "v1"

def set_current_model_version(version: str):
    """Updates the live model version pointer."""
    version_path = os.path.join(base_dir, 'model/artifacts/current_version.txt')
    with open(version_path, 'w') as f:
        f.write(version)

def fetch_recent_training_data(days: int = 7) -> pd.DataFrame:
    """
    Pulls the last N days of predictions WITH ground truth from TimescaleDB.
    In a real system, ground truth arrives with delay (you learn if a
    transaction was truly fraudulent a few days later).
    For this project, we simulate ground truth by reading from a pre-saved file.
    """
    # For simulation: read from validation set
    # In production: this would JOIN predictions with a ground_truth table
    X_path = os.path.join(base_dir, 'data/processed/X_val.csv')
    y_path = os.path.join(base_dir, 'data/processed/y_val.csv')
    X = pd.read_csv(X_path)
    y = pd.read_csv(y_path).squeeze()
    return X, y

def run_eval_harness(model, encoders) -> dict:
    """
    Runs the 20-case eval harness. These are fixed, labeled test cases
    that never change. Think of them as your unit tests for model quality.
    Returns pass rate and per-case results.
    """
    eval_path = os.path.join(base_dir, 'tests/eval_suite.json')
    with open(eval_path) as f:
        eval_cases = json.load(f)

    passed = 0
    results = []

    for case in eval_cases:
        # Build a single-row DataFrame from the test case
        input_df = pd.DataFrame([case['input']])
        input_enc = preprocess(input_df, encoders=encoders, fit=False)
        input_enc = input_enc[CATEGORICAL_COLS + NUMERICAL_COLS]

        prob = model.predict_proba(input_enc)[0][1]
        predicted_label = int(prob >= 0.5)

        # Check against expected output
        case_passed = (predicted_label == case['expected_label'])
        passed += int(case_passed)

        results.append({
            'case_id': case['id'],
            'predicted_prob': round(prob, 4),
            'predicted_label': predicted_label,
            'expected_label': case['expected_label'],
            'passed': case_passed
        })

    pass_rate = passed / len(eval_cases)

    print(f"\n=== Eval Harness Results ===")
    print(f"Passed: {passed}/{len(eval_cases)} ({pass_rate:.1%})")
    for r in results:
        status = "✓" if r['passed'] else "✗"
        print(f"  {status} Case {r['case_id']}: pred={r['predicted_label']} "
              f"(p={r['predicted_prob']}) expected={r['expected_label']}")

    return {'pass_rate': pass_rate, 'passed': passed, 'total': len(eval_cases), 'details': results}

def retrain_and_evaluate() -> dict:
    """
    Full retraining pipeline:
    1. Fetch recent data
    2. Retrain model
    3. Run eval harness
    4. Promote if passes threshold, reject if not
    """
    old_version = get_current_model_version()
    print(f"\n[RETRAIN] Starting. Current live version: {old_version}")

    # Fetch recent data for retraining
    X_new, y_new = fetch_recent_training_data(days=7)

    # Reload existing encoders — we fine-tune on the same encoding scheme
    # to avoid feature schema mismatch at serving time
    encoders_path = os.path.join(base_dir, 'model/artifacts/encoders.pkl')
    encoders = joblib.load(encoders_path)
    X_new_enc = preprocess(X_new, encoders=encoders, fit=False)
    X_new_enc = X_new_enc[CATEGORICAL_COLS + NUMERICAL_COLS]

    fraud_ratio = (y_new == 0).sum() / (y_new == 1).sum()

    # Use slightly different hyperparameters to adapt to recent data distribution
    params = {
        'n_estimators': 200,           # fewer trees for faster retraining
        'max_depth': 5,
        'learning_rate': 0.08,         # higher LR to adapt faster to new pattern
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'scale_pos_weight': fraud_ratio,
        'eval_metric': 'auc',
        'random_state': int(datetime.utcnow().timestamp())  # different seed each run
    }

    mlflow_uri = os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000')
    mlflow.set_tracking_uri(mlflow_uri)
    try:
        mlflow.set_experiment("fraud_detection")
    except Exception as e:
        print(f"Warning: could not set MLflow experiment. Error: {e}.")

    with mlflow.start_run(run_name=f"retrain_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"):
        new_model = xgb.XGBClassifier(**params)
        new_model.fit(X_new_enc, y_new, verbose=False)

        # Run eval harness BEFORE promoting
        eval_result = run_eval_harness(new_model, encoders)

        mlflow.log_params(params)
        mlflow.log_metric("eval_pass_rate", eval_result['pass_rate'])
        mlflow.xgboost.log_model(new_model, "model")

        new_run_id = mlflow.active_run().info.run_id
        new_version = f"v{datetime.utcnow().strftime('%Y%m%d%H%M%S')}"

    # Promotion decision
    if eval_result['pass_rate'] >= EVAL_PASS_THRESHOLD:
        # Promote: save new model as the live artifact
        new_model_path = os.path.join(base_dir, f'model/artifacts/model_{new_version}.json')
        current_model_path = os.path.join(base_dir, 'model/artifacts/current_model.pkl')
        new_model.save_model(new_model_path)
        joblib.dump(new_model, current_model_path)
        set_current_model_version(new_version)
        promoted = True
        reason = f"Eval pass rate {eval_result['pass_rate']:.1%} >= threshold {EVAL_PASS_THRESHOLD:.1%}"
        print(f"\n[RETRAIN] ✅ PROMOTED to {new_version}. {reason}")
    else:
        # Reject: keep old model live
        promoted = False
        reason = f"Eval pass rate {eval_result['pass_rate']:.1%} < threshold {EVAL_PASS_THRESHOLD:.1%}"
        print(f"\n[RETRAIN] ❌ REJECTED. {reason}. Keeping {old_version} live.")

    # Log to TimescaleDB
    log_retrain_event(old_version, new_version, eval_result['pass_rate'], promoted, reason)

    return {
        'old_version': old_version,
        'new_version': new_version,
        'eval_pass_rate': eval_result['pass_rate'],
        'promoted': promoted,
        'reason': reason
    }

def log_retrain_event(old_v, new_v, pass_rate, promoted, reason):
    try:
        conn = psycopg2.connect(
            host=os.getenv('DB_HOST', 'localhost'), dbname=os.getenv('DB_NAME', 'frauddb'),
            user=os.getenv('DB_USER', 'postgres'), password=os.getenv('DB_PASSWORD', 'postgres')
        )
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO retrain_log (time, old_version, new_version, eval_pass_rate, promoted, reason)
            VALUES (NOW(), %s, %s, %s, %s, %s)
        """, (old_v, new_v, pass_rate, promoted, reason))
        conn.commit()
        cur.close()
        conn.close()
    except Exception as e:
        print(f"Error logging retrain event to DB: {e}")
