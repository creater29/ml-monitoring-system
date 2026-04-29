import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os
import sys

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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

    os.makedirs(os.path.join(base_dir, 'data/raw'), exist_ok=True)
    transactions.to_csv(os.path.join(base_dir, 'data/raw/train_transaction.csv'), index=False)
    identity.to_csv(os.path.join(base_dir, 'data/raw/train_identity.csv'), index=False)
    print("Generated synthetic dataset.")

def load_and_prepare():
    transactions_path = os.path.join(base_dir, 'data/raw/train_transaction.csv')
    identity_path = os.path.join(base_dir, 'data/raw/train_identity.csv')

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
    os.makedirs(os.path.join(base_dir, 'data/processed'), exist_ok=True)
    X_train.to_csv(os.path.join(base_dir, 'data/processed/X_train.csv'), index=False)
    X_val.to_csv(os.path.join(base_dir, 'data/processed/X_val.csv'), index=False)
    X_test.to_csv(os.path.join(base_dir, 'data/processed/X_test.csv'), index=False)
    y_train.to_csv(os.path.join(base_dir, 'data/processed/y_train.csv'), index=False)
    y_val.to_csv(os.path.join(base_dir, 'data/processed/y_val.csv'), index=False)
    y_test.to_csv(os.path.join(base_dir, 'data/processed/y_test.csv'), index=False)

    print(f"Train: {len(X_train)} rows")
    print(f"Val:   {len(X_val)} rows")
    print(f"Test:  {len(X_test)} rows")
    print(f"Fraud rate in train: {y_train.mean():.3f}")

    return X_train, X_val, X_test, y_train, y_val, y_test

if __name__ == '__main__':
    load_and_prepare()
