import os
import requests
import random
import time
import numpy as np

API_URL = os.getenv("API_URL", "http://localhost:8000/predict")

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
