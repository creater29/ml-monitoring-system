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
