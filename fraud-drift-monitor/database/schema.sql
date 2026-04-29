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
