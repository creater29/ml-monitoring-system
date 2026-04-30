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
    if scheduler.running:
        return scheduler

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
