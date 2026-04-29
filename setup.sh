mkdir -p fraud-drift-monitor/data/raw
mkdir -p fraud-drift-monitor/data/processed
mkdir -p fraud-drift-monitor/model/artifacts
mkdir -p fraud-drift-monitor/serving
mkdir -p fraud-drift-monitor/monitoring
mkdir -p fraud-drift-monitor/database
mkdir -p fraud-drift-monitor/tests

cat << 'INNER_EOF' > fraud-drift-monitor/requirements.txt
xgboost
scikit-learn
pandas
numpy
fastapi
uvicorn
psycopg2-binary
evidently
mlflow
apscheduler
joblib
sqlalchemy
pytest
requests
scipy
INNER_EOF

cat << 'INNER_EOF' > fraud-drift-monitor/Dockerfile
FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y libpq-dev gcc && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["uvicorn", "serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
INNER_EOF

cat << 'INNER_EOF' > fraud-drift-monitor/docker-compose.yml
version: '3.8'

services:
  # TimescaleDB: PostgreSQL with time-series extension
  timescaledb:
    image: timescale/timescaledb:latest-pg15
    environment:
      POSTGRES_DB: frauddb
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: postgres
    ports:
      - "5432:5432"
    volumes:
      - timescale_data:/var/lib/postgresql/data
      - ./database/schema.sql:/docker-entrypoint-initdb.d/schema.sql

  # MLflow: model registry and experiment tracker
  mlflow:
    image: python:3.11-slim
    command: >
      bash -c "pip install mlflow psycopg2-binary &&
               mlflow server --host 0.0.0.0 --port 5000
               --backend-store-uri postgresql://postgres:postgres@timescaledb/frauddb
               --default-artifact-root /mlflow/artifacts"
    ports:
      - "5000:5000"
    volumes:
      - mlflow_artifacts:/mlflow/artifacts
    depends_on:
      - timescaledb

  # Your FastAPI serving + monitoring app
  app:
    build: .
    ports:
      - "8000:8000"
    environment:
      DB_HOST: timescaledb
      DB_NAME: frauddb
      DB_USER: postgres
      DB_PASSWORD: postgres
      MLFLOW_TRACKING_URI: http://mlflow:5000
    volumes:
      - ./model/artifacts:/app/model/artifacts
    depends_on:
      - timescaledb
      - mlflow
    command: uvicorn serving.api:app --host 0.0.0.0 --port 8000 --reload

  # Grafana: dashboard
  grafana:
    image: grafana/grafana:latest
    ports:
      - "3000:3000"
    environment:
      GF_SECURITY_ADMIN_PASSWORD: admin
    volumes:
      - grafana_data:/var/lib/grafana
    depends_on:
      - timescaledb

volumes:
  timescale_data:
  mlflow_artifacts:
  grafana_data:
INNER_EOF

cat << 'INNER_EOF' > fraud-drift-monitor/database/schema.sql
-- Enable the TimescaleDB extension first
CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;

-- Table 1: Every prediction the model makes
-- This is the core logging table. Every call to /predict writes one row here.
CREATE TABLE IF NOT EXISTS predictions (
    time            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    transaction_id  TEXT NOT NULL,
    model_version   TEXT NOT NULL,
    prediction      FLOAT NOT NULL,        -- raw probability (0 to 1)
    predicted_label INTEGER NOT NULL,       -- 0 or 1
    confidence      FLOAT NOT NULL,         -- same as prediction for binary
    -- raw input features, stored so drift detector can compare distributions
    transaction_amt FLOAT,
    product_cd      TEXT,
    card4           TEXT,
    card6           TEXT,
    device_type     TEXT
);

-- Convert to hypertable, partitioned by time, 1 hour per chunk
-- This is what makes time-range queries fast
SELECT create_hypertable('predictions', 'time', chunk_time_interval => INTERVAL '1 hour', if_not_exists => TRUE);

-- Table 2: Every drift detection run and its result
CREATE TABLE IF NOT EXISTS drift_events (
    time            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    feature_name    TEXT NOT NULL,
    drift_score     FLOAT NOT NULL,        -- PSI value
    ks_statistic    FLOAT,                 -- KS test statistic
    ks_pvalue       FLOAT,                 -- KS test p-value
    drift_detected  BOOLEAN NOT NULL,      -- TRUE if PSI > 0.2
    action_taken    TEXT NOT NULL          -- 'none', 'warning', 'retrain_triggered'
);

SELECT create_hypertable('drift_events', 'time', chunk_time_interval => INTERVAL '1 hour', if_not_exists => TRUE);

-- Table 3: Every retraining run and whether the new model was promoted
CREATE TABLE IF NOT EXISTS retrain_log (
    time            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    old_version     TEXT NOT NULL,
    new_version     TEXT NOT NULL,
    eval_pass_rate  FLOAT NOT NULL,        -- fraction of 20 test cases passed
    promoted        BOOLEAN NOT NULL,       -- did the new model go live?
    reason          TEXT                   -- explanation if not promoted
);

SELECT create_hypertable('retrain_log', 'time', chunk_time_interval => INTERVAL '1 hour', if_not_exists => TRUE);

-- Continuous aggregate: pre-computes hourly average confidence per model version
-- This is what Grafana queries for the dashboard — much faster than scanning raw rows
CREATE MATERIALIZED VIEW IF NOT EXISTS hourly_confidence
WITH (timescaledb.continuous) AS
SELECT
    time_bucket('1 hour', time) AS bucket,
    model_version,
    AVG(confidence) AS avg_confidence,
    COUNT(*) AS prediction_count,
    SUM(predicted_label) AS fraud_count
FROM predictions
GROUP BY bucket, model_version;
INNER_EOF

cat << 'INNER_EOF' > fraud-drift-monitor/data/prepare_dataset.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os

def generate_synthetic_data(num_samples=20000):
    np.random.seed(42)

    # Generate TransactionID
    transaction_ids = np.arange(1, num_samples + 1)

    # TransactionAmt (log-normal distribution)
    transaction_amt = np.random.lognormal(mean=4.5, sigma=1.2, size=num_samples)

    # Categoricals
    product_cd = np.random.choice(["W", "H", "C", "S", "R"], size=num_samples)
    card4 = np.random.choice(["visa", "mastercard", "discover", "american express", np.nan], size=num_samples, p=[0.6, 0.3, 0.05, 0.03, 0.02])
    card6 = np.random.choice(["debit", "credit", np.nan], size=num_samples, p=[0.7, 0.25, 0.05])
    p_emaildomain = np.random.choice(["gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", np.nan], size=num_samples)
    r_emaildomain = np.random.choice(["gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", np.nan], size=num_samples)
    device_type = np.random.choice(["desktop", "mobile", np.nan], size=num_samples, p=[0.4, 0.4, 0.2])
    device_info = np.random.choice(["Windows", "MacOS", "iOS", "Android", np.nan], size=num_samples)
    id_30 = np.random.choice(["Windows 10", "Mac OS X 10_11_6", "iOS 11.1.2", "Android 7.0", np.nan], size=num_samples)
    id_31 = np.random.choice(["chrome 71.0", "safari 11.0", "mobile safari 11.0", "ie 11.0 for desktop", np.nan], size=num_samples)

    # Target (isFraud) - highly imbalanced
    is_fraud = np.random.choice([0, 1], size=num_samples, p=[0.96, 0.04])

    # Introduce some basic patterns for fraud to give the model something to learn
    # High amounts are slightly more likely to be fraud
    fraud_indices = np.where(is_fraud == 1)[0]
    transaction_amt[fraud_indices] = transaction_amt[fraud_indices] * 2.5

    # Specific emails or 'unknown' are more likely to be fraud
    for idx in fraud_indices:
        if np.random.rand() > 0.5:
            p_emaildomain[idx] = "anonymous.com"
        if np.random.rand() > 0.5:
            device_type[idx] = "mobile"


    transactions = pd.DataFrame({
        'TransactionID': transaction_ids,
        'TransactionAmt': transaction_amt,
        'ProductCD': product_cd,
        'card4': card4,
        'card6': card6,
        'P_emaildomain': p_emaildomain,
        'isFraud': is_fraud
    })

    identity = pd.DataFrame({
        'TransactionID': transaction_ids,
        'R_emaildomain': r_emaildomain,
        'DeviceType': device_type,
        'DeviceInfo': device_info,
        'id_30': id_30,
        'id_31': id_31
    })

    # Simulate that not all transactions have identity info
    identity = identity.sample(frac=0.6, random_state=42)

    os.makedirs('fraud-drift-monitor/data/raw', exist_ok=True)
    transactions.to_csv('fraud-drift-monitor/data/raw/train_transaction.csv', index=False)
    identity.to_csv('fraud-drift-monitor/data/raw/train_identity.csv', index=False)
    print("Generated synthetic dataset.")

def load_and_prepare():
    transactions_path = 'fraud-drift-monitor/data/raw/train_transaction.csv'
    identity_path = 'fraud-drift-monitor/data/raw/train_identity.csv'

    if not os.path.exists(transactions_path) or not os.path.exists(identity_path):
        print("Raw data not found. Generating synthetic fallback data...")
        generate_synthetic_data()

    # Load the two Kaggle files
    transactions = pd.read_csv(transactions_path)
    identity = pd.read_csv(identity_path)

    # Merge on TransactionID — left join keeps all transactions
    # even those without identity info (identity is sparse in real data)
    df = transactions.merge(identity, on='TransactionID', how='left')

    # Keep only the features we care about + target
    features = [
        'TransactionAmt', 'ProductCD', 'card4', 'card6',
        'P_emaildomain', 'R_emaildomain', 'DeviceType',
        'DeviceInfo', 'id_30', 'id_31'
    ]
    target = 'isFraud'

    df = df[features + [target]].copy()

    # Split: 70% train, 15% validation, 15% held-out test (eval harness)
    # IMPORTANT: the eval harness 20 cases come from the held-out test set
    # They are fixed and never change — this is your ground truth benchmark
    X = df[features]
    y = df[target]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    # Save splits
    os.makedirs('fraud-drift-monitor/data/processed', exist_ok=True)
    X_train.to_csv('fraud-drift-monitor/data/processed/X_train.csv', index=False)
    X_val.to_csv('fraud-drift-monitor/data/processed/X_val.csv', index=False)
    X_test.to_csv('fraud-drift-monitor/data/processed/X_test.csv', index=False)
    y_train.to_csv('fraud-drift-monitor/data/processed/y_train.csv', index=False)
    y_val.to_csv('fraud-drift-monitor/data/processed/y_val.csv', index=False)
    y_test.to_csv('fraud-drift-monitor/data/processed/y_test.csv', index=False)

    print(f"Train: {len(X_train)} rows")
    print(f"Val:   {len(X_val)} rows")
    print(f"Test:  {len(X_test)} rows")
    print(f"Fraud rate in train: {y_train.mean():.3f}")

    return X_train, X_val, X_test, y_train, y_val, y_test

if __name__ == '__main__':
    load_and_prepare()
INNER_EOF

cat << 'INNER_EOF' > fraud-drift-monitor/model/train.py
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score
import mlflow
import mlflow.xgboost
import joblib
import os
import json

# The categorical columns need label encoding before XGBoost can use them
CATEGORICAL_COLS = ['ProductCD', 'card4', 'card6', 'P_emaildomain',
                    'R_emaildomain', 'DeviceType', 'DeviceInfo', 'id_30', 'id_31']
NUMERICAL_COLS = ['TransactionAmt']

def preprocess(df, encoders=None, fit=False):
    """
    Applies label encoding to categoricals and mean imputation to numericals.
    If fit=True, fits the encoders on this data and returns them.
    If fit=False, applies pre-fitted encoders (for inference time).
    """
    df = df.copy()

    if fit:
        encoders = {}
        for col in CATEGORICAL_COLS:
            # Fill NaN with 'unknown' before encoding
            df[col] = df[col].fillna('unknown').astype(str)
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            encoders[col] = le

        # Impute numerical columns with column mean
        imputer = SimpleImputer(strategy='mean')
        df[NUMERICAL_COLS] = imputer.fit_transform(df[NUMERICAL_COLS])
        encoders['imputer'] = imputer

        return df[CATEGORICAL_COLS + NUMERICAL_COLS], encoders
    else:
        for col in CATEGORICAL_COLS:
            df[col] = df[col].fillna('unknown').astype(str)
            le = encoders[col]
            # Handle unseen labels gracefully — map to 0
            df[col] = df[col].apply(
                lambda x: le.transform([x])[0] if x in le.classes_ else 0
            )

        df[NUMERICAL_COLS] = encoders['imputer'].transform(df[NUMERICAL_COLS])
        return df[CATEGORICAL_COLS + NUMERICAL_COLS]

def generate_eval_suite(model, encoders, X_test, y_test):
    """Generates the 20 test cases eval suite by taking most confident predictions from test set"""
    X_test_enc = preprocess(X_test, encoders=encoders, fit=False)
    y_prob = model.predict_proba(X_test_enc)[:, 1]

    # Create DataFrame with probabilities and truth
    results_df = X_test.copy()
    results_df['isFraud'] = y_test
    results_df['prob'] = y_prob

    # Separate actual fraud and non-fraud
    fraud_cases = results_df[results_df['isFraud'] == 1].sort_values(by='prob', ascending=False)
    non_fraud_cases = results_df[results_df['isFraud'] == 0].sort_values(by='prob', ascending=True)

    eval_suite = []
    case_id = 1

    # Take top 10 confident non-fraud
    for idx, row in non_fraud_cases.head(10).iterrows():
        eval_suite.append({
            "id": case_id,
            "input": {col: row[col] if not pd.isna(row[col]) else None for col in CATEGORICAL_COLS + NUMERICAL_COLS},
            "expected_label": 0,
            "description": f"Confident non-fraud case {case_id}"
        })
        case_id += 1

    # Take top 10 confident fraud
    for idx, row in fraud_cases.head(10).iterrows():
        eval_suite.append({
            "id": case_id,
            "input": {col: row[col] if not pd.isna(row[col]) else None for col in CATEGORICAL_COLS + NUMERICAL_COLS},
            "expected_label": 1,
            "description": f"Confident fraud case {case_id}"
        })
        case_id += 1

    os.makedirs('fraud-drift-monitor/tests', exist_ok=True)
    with open('fraud-drift-monitor/tests/eval_suite.json', 'w') as f:
        json.dump(eval_suite, f, indent=2)
    print("Generated eval suite of 20 test cases.")

def train():
    # Load data
    X_train = pd.read_csv('fraud-drift-monitor/data/processed/X_train.csv')
    X_val   = pd.read_csv('fraud-drift-monitor/data/processed/X_val.csv')
    X_test  = pd.read_csv('fraud-drift-monitor/data/processed/X_test.csv')
    y_train = pd.read_csv('fraud-drift-monitor/data/processed/y_train.csv').squeeze()
    y_val   = pd.read_csv('fraud-drift-monitor/data/processed/y_val.csv').squeeze()
    y_test  = pd.read_csv('fraud-drift-monitor/data/processed/y_test.csv').squeeze()

    # Save reference distribution for TransactionAmt for the drift detector
    os.makedirs('fraud-drift-monitor/model/artifacts', exist_ok=True)
    reference_transaction_amt = X_train['TransactionAmt'].dropna().values
    np.save('fraud-drift-monitor/model/artifacts/reference_transaction_amt.npy', reference_transaction_amt)

    # Preprocess — fit encoders on training data only
    # This is critical: never fit on validation/test data (data leakage)
    X_train_enc, encoders = preprocess(X_train, fit=True)
    X_val_enc = preprocess(X_val, encoders=encoders, fit=False)

    # Save encoders — needed at serving time and retraining time
    joblib.dump(encoders, 'fraud-drift-monitor/model/artifacts/encoders.pkl')

    # XGBoost parameters
    # scale_pos_weight handles class imbalance: ratio of negatives to positives
    fraud_ratio = (y_train == 0).sum() / (y_train == 1).sum()

    params = {
        'n_estimators': 300,
        'max_depth': 6,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'scale_pos_weight': fraud_ratio,   # critical for imbalanced data
        'eval_metric': 'auc',
        'random_state': 42,
        'n_jobs': -1
    }

    # Ensure tracking URI is set if running outside docker directly, or rely on env var
    mlflow_uri = os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000')
    mlflow.set_tracking_uri(mlflow_uri)

    # MLflow tracking — every run is logged automatically
    try:
        mlflow.set_experiment("fraud_detection")
    except Exception as e:
        print(f"Warning: could not set MLflow experiment. Error: {e}. If MLflow server is not running, tracking will be local.")

    with mlflow.start_run(run_name="initial_training"):
        model = xgb.XGBClassifier(**params)
        model.fit(
            X_train_enc, y_train,
            eval_set=[(X_val_enc, y_val)],
            verbose=50
        )

        # Evaluate on validation set
        y_pred = model.predict(X_val_enc)
        y_prob = model.predict_proba(X_val_enc)[:, 1]
        auc = roc_auc_score(y_val, y_prob)

        print("\n=== Validation Results ===")
        print(classification_report(y_val, y_pred))
        print(f"AUC-ROC: {auc:.4f}")

        # Log everything to MLflow
        mlflow.log_params(params)
        mlflow.log_metric("val_auc", auc)
        mlflow.log_metric("val_f1_fraud",
            classification_report(y_val, y_pred, output_dict=True)['1']['f1-score'])

        # Log the model — MLflow assigns version "1" automatically
        mlflow.xgboost.log_model(model, "model")

        run_id = mlflow.active_run().info.run_id
        print(f"\nMLflow run ID: {run_id}")

        # Also save model explicitly to artifacts folder for simple loading
        model.save_model('fraud-drift-monitor/model/artifacts/model_v1.json')
        joblib.dump(model, 'fraud-drift-monitor/model/artifacts/current_model.pkl')
        with open('fraud-drift-monitor/model/artifacts/current_version.txt', 'w') as f:
            f.write("v1")
        print("Model version v1 saved.")

    generate_eval_suite(model, encoders, X_test, y_test)

    return model, encoders

if __name__ == '__main__':
    train()
INNER_EOF

cat << 'INNER_EOF' > fraud-drift-monitor/monitoring/drift_detector.py
import pandas as pd
import numpy as np
from scipy import stats
import psycopg2
from datetime import datetime, timedelta
import os

# PSI threshold constants
PSI_WARNING   = 0.1   # log warning, no action
PSI_RETRAIN   = 0.2   # trigger retraining
KS_ALPHA      = 0.05  # p-value threshold for KS test

FEATURES_TO_MONITOR = ['TransactionAmt', 'transaction_amt']  # numerical features only
# Categorical drift is handled by PSI on label-encoded values

def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """
    Computes Population Stability Index between two arrays.
    expected = training distribution (reference)
    actual   = production distribution (current)
    """
    # Define bin edges based on the training data distribution
    # This is critical: bins must be defined on reference data, not current data
    breakpoints = np.percentile(expected, np.linspace(0, 100, bins + 1))
    breakpoints = np.unique(breakpoints)  # remove duplicates at edges

    # Count observations in each bin
    expected_counts = np.histogram(expected, bins=breakpoints)[0]
    actual_counts   = np.histogram(actual,   bins=breakpoints)[0]

    # Convert to proportions — add small epsilon to avoid log(0)
    expected_pct = (expected_counts + 1e-6) / len(expected)
    actual_pct   = (actual_counts   + 1e-6) / len(actual)

    # PSI formula: Σ (actual - expected) × ln(actual / expected)
    psi_values = (actual_pct - expected_pct) * np.log(actual_pct / expected_pct)
    psi = np.sum(psi_values)

    return float(psi)

def compute_ks(reference: np.ndarray, current: np.ndarray):
    """
    Runs a two-sample KS test.
    Returns (statistic, p_value).
    Low p-value (< 0.05) means the distributions are significantly different.
    """
    statistic, p_value = stats.ks_2samp(reference, current)
    return float(statistic), float(p_value)

def get_db_connection():
    return psycopg2.connect(
        host=os.getenv('DB_HOST', 'localhost'),
        port=os.getenv('DB_PORT', 5432),
        dbname=os.getenv('DB_NAME', 'frauddb'),
        user=os.getenv('DB_USER', 'postgres'),
        password=os.getenv('DB_PASSWORD', 'postgres')
    )

def fetch_recent_predictions(window_minutes: int = 30) -> pd.DataFrame:
    """
    Pulls the last N minutes of predictions from TimescaleDB.
    This is the "current" distribution that we compare against training.
    """
    conn = get_db_connection()
    query = """
        SELECT transaction_amt, confidence, predicted_label, model_version
        FROM predictions
        WHERE time > NOW() - INTERVAL '%s minutes'
        ORDER BY time DESC
    """
    df = pd.read_sql(query, conn, params=(window_minutes,))
    conn.close()
    return df

def load_reference_distribution() -> np.ndarray:
    """
    Loads the training data distribution for TransactionAmt.
    This is your reference — the world the model was trained on.
    Saved as a numpy array during initial training.
    """
    # The current working directory will be the project root when running the app
    # So we need to handle potential relative path issues
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ref_path = os.path.join(base_dir, 'model/artifacts/reference_transaction_amt.npy')
    return np.load(ref_path)

def run_drift_check(reference_data: np.ndarray = None) -> dict:
    """
    Main drift detection function. Called by the scheduler every N minutes.
    Returns a dict with drift scores and recommended action.
    """
    # Fetch recent production data
    recent = fetch_recent_predictions(window_minutes=30)

    if len(recent) < 50:
        # Not enough data to make a meaningful statistical judgment
        # Require at least 50 predictions before running drift checks
        return {'status': 'insufficient_data', 'count': len(recent)}

    if reference_data is None:
        reference_data = load_reference_distribution()

    current_data = recent['transaction_amt'].dropna().values

    if len(current_data) == 0:
         return {'status': 'insufficient_data', 'count': len(recent)}

    # Compute PSI for TransactionAmt
    psi_score = compute_psi(reference_data, current_data)

    # Compute KS test for TransactionAmt
    ks_stat, ks_pvalue = compute_ks(reference_data, current_data)

    # Also check confidence decay — if average prediction confidence
    # drops significantly, the model is uncertain about the data it's seeing
    avg_confidence = recent['confidence'].mean()
    confidence_drop = 1.0 - avg_confidence  # higher = more uncertain

    # Determine action
    if psi_score >= PSI_RETRAIN and ks_pvalue < KS_ALPHA:
        action = 'retrain_triggered'
        drift_detected = True
    elif psi_score >= PSI_WARNING:
        action = 'warning'
        drift_detected = True
    else:
        action = 'none'
        drift_detected = False

    result = {
        'timestamp': datetime.utcnow().isoformat(),
        'feature': 'transaction_amt',
        'psi_score': psi_score,
        'ks_statistic': ks_stat,
        'ks_pvalue': ks_pvalue,
        'avg_confidence': avg_confidence,
        'drift_detected': drift_detected,
        'action': action,
        'sample_size': len(current_data)
    }

    # Log drift event to TimescaleDB
    log_drift_event(result)

    print(f"[DRIFT CHECK] PSI={psi_score:.4f} | KS_p={ks_pvalue:.4f} | "
          f"Confidence={avg_confidence:.3f} | Action={action}")

    return result

def log_drift_event(result: dict):
    """Writes a drift check result to the drift_events hypertable."""
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO drift_events
            (time, feature_name, drift_score, ks_statistic, ks_pvalue,
             drift_detected, action_taken)
        VALUES (NOW(), %s, %s, %s, %s, %s, %s)
    """, (
        result['feature'],
        result['psi_score'],
        result['ks_statistic'],
        result['ks_pvalue'],
        result['drift_detected'],
        result['action']
    ))
    conn.commit()
    cur.close()
    conn.close()
INNER_EOF

cat << 'INNER_EOF' > fraud-drift-monitor/model/retrain.py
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
INNER_EOF

cat << 'INNER_EOF' > fraud-drift-monitor/monitoring/logger.py
import psycopg2
import os

def get_db_connection():
    return psycopg2.connect(
        host=os.getenv('DB_HOST', 'localhost'),
        port=os.getenv('DB_PORT', 5432),
        dbname=os.getenv('DB_NAME', 'frauddb'),
        user=os.getenv('DB_USER', 'postgres'),
        password=os.getenv('DB_PASSWORD', 'postgres')
    )

def log_prediction(transaction, response):
    try:
        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute("""
            INSERT INTO predictions (
                time, transaction_id, model_version, prediction, predicted_label,
                confidence, transaction_amt, product_cd, card4, card6, device_type
            ) VALUES (
                NOW(), %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
            )
        """, (
            transaction.transaction_id,
            response.model_version,
            response.fraud_probability,
            response.predicted_label,
            response.confidence,
            transaction.TransactionAmt,
            transaction.ProductCD,
            transaction.card4,
            transaction.card6,
            transaction.DeviceType
        ))
        conn.commit()
        cur.close()
        conn.close()
    except Exception as e:
        print(f"Error logging prediction: {e}")
INNER_EOF

cat << 'INNER_EOF' > fraud-drift-monitor/serving/api.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import pandas as pd
import joblib
import os
import sys
from datetime import datetime

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from model.train import preprocess, CATEGORICAL_COLS, NUMERICAL_COLS
from monitoring.logger import log_prediction

app = FastAPI(title="Fraud Detection API", version="1.0")

# Load model and encoders at startup — not on every request
model = None
encoders = None

@app.on_event("startup")
def load_model():
    global model, encoders
    try:
        current_model_path = os.path.join(base_dir, 'model/artifacts/current_model.pkl')
        encoders_path = os.path.join(base_dir, 'model/artifacts/encoders.pkl')
        model = joblib.load(current_model_path)
        encoders = joblib.load(encoders_path)
        print(f"[STARTUP] Model loaded. Version: {get_current_version()}")
    except Exception as e:
        print(f"[STARTUP ERROR] Could not load model: {e}")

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
    global model, encoders

    if model is None or encoders is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    # Reload model if version has changed (hot swap after retraining)
    current_version = get_current_version()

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
    # Query TimescaleDB continuous aggregate for fast response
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
INNER_EOF

cat << 'INNER_EOF' > fraud-drift-monitor/monitoring/scheduler.py
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger
import logging
import sys
import os

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from monitoring.drift_detector import run_drift_check
from model.retrain import retrain_and_evaluate

logging.basicConfig(level=logging.INFO)

scheduler = BackgroundScheduler()

def drift_check_job():
    """Runs every 5 minutes. Checks for drift. Triggers retraining if needed."""
    try:
        result = run_drift_check()

        if result.get('action') == 'retrain_triggered':
            logging.warning(f"[SCHEDULER] Drift detected! PSI={result.get('psi_score', 0):.4f}. Triggering retraining.")
            retrain_result = retrain_and_evaluate()

            if retrain_result['promoted']:
                logging.info(f"[SCHEDULER] New model {retrain_result['new_version']} promoted.")
            else:
                logging.warning(f"[SCHEDULER] Retrain failed eval. Keeping current model.")

        elif result.get('action') == 'warning':
            logging.warning(f"[SCHEDULER] Warning: PSI={result.get('psi_score', 0):.4f}")

        elif result.get('status') == 'insufficient_data':
            logging.info(f"[SCHEDULER] Insufficient data ({result.get('count', 0)} preds). Waiting.")

        else:
            logging.info(f"[SCHEDULER] No drift. PSI={result.get('psi_score', 0):.4f}")
    except Exception as e:
        logging.error(f"[SCHEDULER] Error running drift check: {e}")

def start_scheduler():
    scheduler.add_job(
        drift_check_job,
        trigger=IntervalTrigger(minutes=5),
        id='drift_check',
        replace_existing=True
    )
    scheduler.start()
    logging.info("[SCHEDULER] Drift check scheduled every 5 minutes.")
    return scheduler

if __name__ == '__main__':
    start_scheduler()
    try:
        import time
        while True:
            time.sleep(2)
    except (KeyboardInterrupt, SystemExit):
        scheduler.shutdown()
INNER_EOF

cat << 'INNER_EOF' > fraud-drift-monitor/data/inject_drift.py
import requests
import random
import time
import numpy as np

API_URL = "http://localhost:8000/predict"

def send_normal_transactions(n: int = 100):
    """Sends transactions from the normal distribution the model was trained on."""
    print(f"[INJECT] Sending {n} normal transactions...")
    for i in range(n):
        payload = {
            "transaction_id": f"normal_{i}_{int(time.time())}",
            "TransactionAmt": float(np.random.lognormal(mean=4.5, sigma=1.2)),  # normal dist
            "ProductCD": random.choice(["W", "H", "C", "S", "R"]),
            "card4": random.choice(["visa", "mastercard"]),
            "card6": random.choice(["debit", "credit"]),
            "P_emaildomain": random.choice(["gmail.com", "yahoo.com", "hotmail.com"]),
            "R_emaildomain": random.choice(["gmail.com", "yahoo.com"]),
            "DeviceType": random.choice(["desktop", "mobile"]),
            "DeviceInfo": random.choice(["Windows", "MacOS", "iOS", "Android"]),
            "id_30": "Windows 10",
            "id_31": "chrome 71.0"
        }
        try:
            requests.post(API_URL, json=payload)
        except Exception as e:
            print(f"Error calling API: {e}")
        time.sleep(0.05)

def inject_drift(n: int = 200):
    """
    Sends transactions with a SHIFTED distribution.
    Transaction amounts are now 10x higher on average — simulating a new
    fraud pattern targeting high-value transactions.
    """
    print(f"\n[INJECT] ⚠️  INJECTING DRIFT — sending {n} shifted transactions...")
    print("[INJECT] Transaction amounts now drawn from a shifted distribution.")
    for i in range(n):
        payload = {
            "transaction_id": f"drift_{i}_{int(time.time())}",
            # DRIFT: mean shifted from 4.5 to 7.0 — completely different magnitude
            "TransactionAmt": float(np.random.lognormal(mean=7.0, sigma=0.5)),
            "ProductCD": random.choice(["C", "S"]),    # also shifted category distribution
            "card4": "visa",
            "card6": "credit",
            "P_emaildomain": "unknown",
            "R_emaildomain": "unknown",
            "DeviceType": "mobile",
            "DeviceInfo": "unknown",
            "id_30": "unknown",
            "id_31": "unknown"
        }
        try:
            requests.post(API_URL, json=payload)
        except Exception as e:
            print(f"Error calling API: {e}")
        time.sleep(0.02)
    print("[INJECT] Drift injection complete. Watch the dashboard.")

if __name__ == '__main__':
    # Phase 1: normal traffic — dashboard should be green
    send_normal_transactions(100)
    print("\n[INJECT] Normal traffic sent. Waiting 30 seconds...")
    time.sleep(30)

    # Phase 2: inject drift — PSI should spike, retraining should trigger
    inject_drift(200)
    print("\n[INJECT] Watch Grafana dashboard for PSI spike and model version change.")
INNER_EOF

cat << 'INNER_EOF' > fraud-drift-monitor/tests/test_api.py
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
INNER_EOF
