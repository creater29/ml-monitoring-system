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
import sys

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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

    os.makedirs(os.path.join(base_dir, 'tests'), exist_ok=True)
    with open(os.path.join(base_dir, 'tests/eval_suite.json'), 'w') as f:
        json.dump(eval_suite, f, indent=2)
    print("Generated eval suite of 20 test cases.")

def train():
    # Load data
    X_train = pd.read_csv(os.path.join(base_dir, 'data/processed/X_train.csv'))
    X_val   = pd.read_csv(os.path.join(base_dir, 'data/processed/X_val.csv'))
    X_test  = pd.read_csv(os.path.join(base_dir, 'data/processed/X_test.csv'))
    y_train = pd.read_csv(os.path.join(base_dir, 'data/processed/y_train.csv')).squeeze()
    y_val   = pd.read_csv(os.path.join(base_dir, 'data/processed/y_val.csv')).squeeze()
    y_test  = pd.read_csv(os.path.join(base_dir, 'data/processed/y_test.csv')).squeeze()

    # Save reference distribution for TransactionAmt for the drift detector
    os.makedirs(os.path.join(base_dir, 'model/artifacts'), exist_ok=True)
    reference_transaction_amt = X_train['TransactionAmt'].dropna().values
    np.save(os.path.join(base_dir, 'model/artifacts/reference_transaction_amt.npy'), reference_transaction_amt)

    # Preprocess — fit encoders on training data only
    # This is critical: never fit on validation/test data (data leakage)
    X_train_enc, encoders = preprocess(X_train, fit=True)
    X_val_enc = preprocess(X_val, encoders=encoders, fit=False)

    # Save encoders — needed at serving time and retraining time
    joblib.dump(encoders, os.path.join(base_dir, 'model/artifacts/encoders.pkl'))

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

        # Standardize on only saving to native json format (resolves moderate issue #11)
        model.save_model(os.path.join(base_dir, 'model/artifacts/current_model.json'))
        with open(os.path.join(base_dir, 'model/artifacts/current_version.txt'), 'w') as f:
            f.write("v1")
        print("Model version v1 saved.")

    generate_eval_suite(model, encoders, X_test, y_test)

    return model, encoders

if __name__ == '__main__':
    train()
