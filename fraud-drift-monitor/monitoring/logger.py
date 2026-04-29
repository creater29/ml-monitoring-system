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
