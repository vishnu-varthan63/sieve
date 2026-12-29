"""Deterministic benchmark datasets for retrieval (paraphrased & noisy) and sensor faults."""

import numpy as np
from sklearn.datasets import make_classification

from sieve.schemas import RetrievalDocument, RetrievalSample

RETRIEVAL_CORPUS: list[RetrievalDocument] = [
    RetrievalDocument(
        doc_id="doc-imu-drift",
        title="IMU Heading Drift & Magnetometer Interference",
        text="Gyroscope bias drift, magnetic anomaly near steel hull, heading oscillation, EKF yaw divergence.",
    ),
    RetrievalDocument(
        doc_id="doc-thruster-cav",
        title="Thruster Cavitation & Current Spike",
        text="Subsea thruster RPM drop, motor current surge, propeller entanglement, asymmetric thrust fault.",
    ),
    RetrievalDocument(
        doc_id="doc-acoustic-drop",
        title="Acoustic Modem & DVL Bottom-Lock Loss",
        text="Doppler velocity log bottom lock lost in turbid water, acoustic packet timeout, high multipath noise.",
    ),
    RetrievalDocument(
        doc_id="doc-pressure-leak",
        title="Depth Pressure Sensor Drift & Enclosure Humidity",
        text="Barometric pressure offset, internal housing humidity climb, O-ring seal warning, depth discrepancy.",
    ),
    RetrievalDocument(
        doc_id="doc-db-pool",
        title="Telemetry DB Connection Pool Saturation",
        text="PostgreSQL connection pool exhausted, slow time-series batch insert, lock contention, timeout 504.",
    ),
    RetrievalDocument(
        doc_id="doc-inference-lag",
        title="Vision Inference Queue Lag & VRAM OOM",
        text="Frame processing backlog, CUDA out of memory on batch inference, high p95 detection latency.",
    ),
]

# Includes paraphrased, abbreviated, and morphologically varied operational queries
# so simple exact-token Jaccard matching struggles against sublinear char+word TF-IDF.
RETRIEVAL_QUERIES: list[RetrievalSample] = [
    RetrievalSample(query_id="q1", query="yaw angle drifting near steel pier structure", expected_doc_id="doc-imu-drift"),
    RetrievalSample(query_id="q2", query="ekf heading oscillation and gyro bias error", expected_doc_id="doc-imu-drift"),
    RetrievalSample(query_id="q3", query="compass readings oscillating beside metallic ship hull", expected_doc_id="doc-imu-drift"),
    RetrievalSample(query_id="q4", query="magnetically induced yaw divergence during inspection", expected_doc_id="doc-imu-drift"),
    RetrievalSample(query_id="q5", query="propeller load spike and low rpm on port motor", expected_doc_id="doc-thruster-cav"),
    RetrievalSample(query_id="q6", query="asymmetric thrust with motor current surge", expected_doc_id="doc-thruster-cav"),
    RetrievalSample(query_id="q7", query="cavitating thrusters drawing excessive amperage", expected_doc_id="doc-thruster-cav"),
    RetrievalSample(query_id="q8", query="entangled blades causing propulsion imbalance", expected_doc_id="doc-thruster-cav"),
    RetrievalSample(query_id="q9", query="dvl lost velocity lock in muddy harbour water", expected_doc_id="doc-acoustic-drop"),
    RetrievalSample(query_id="q10", query="underwater acoustic packets timing out due to multipath", expected_doc_id="doc-acoustic-drop"),
    RetrievalSample(query_id="q11", query="turbidity breaking doppler bottom tracking signal", expected_doc_id="doc-acoustic-drop"),
    RetrievalSample(query_id="q12", query="modem telemetry frames dropped by echo interference", expected_doc_id="doc-acoustic-drop"),
    RetrievalSample(query_id="q13", query="moisture warning inside electronics hull and pressure offset", expected_doc_id="doc-pressure-leak"),
    RetrievalSample(query_id="q14", query="depth reading discrepancy after seal check", expected_doc_id="doc-pressure-leak"),
    RetrievalSample(query_id="q15", query="humid enclosure and barometer calibration drift", expected_doc_id="doc-pressure-leak"),
    RetrievalSample(query_id="q16", query="o-ring dampness alert with shifted depth gauge", expected_doc_id="doc-pressure-leak"),
    RetrievalSample(query_id="q17", query="postgres pool exhausted during telemetry ingestion", expected_doc_id="doc-db-pool"),
    RetrievalSample(query_id="q18", query="batch insert lock contention causing 504 timeouts", expected_doc_id="doc-db-pool"),
    RetrievalSample(query_id="q19", query="relational database connections saturated on timeseries writes", expected_doc_id="doc-db-pool"),
    RetrievalSample(query_id="q20", query="slow sql bulk inserts hitting gateway timeouts", expected_doc_id="doc-db-pool"),
    RetrievalSample(query_id="q21", query="gpu memory overflow during video defect detection", expected_doc_id="doc-inference-lag"),
    RetrievalSample(query_id="q22", query="p95 latency spike in frame inference queue", expected_doc_id="doc-inference-lag"),
    RetrievalSample(query_id="q23", query="cuda oom crashing batched visual inspection pipeline", expected_doc_id="doc-inference-lag"),
    RetrievalSample(query_id="q24", query="video frames piling up in slow neural detector", expected_doc_id="doc-inference-lag"),
]


def load_sensor_fault_dataset(
    n_samples: int = 1200, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate reproducible 4-class noisy multi-sensor fault dataset (train/test split)."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=16,
        n_informative=10,
        n_redundant=4,
        n_classes=4,
        class_sep=1.15,
        flip_y=0.03,
        random_state=seed,
    )
    split = int(0.75 * n_samples)
    return X[:split], X[split:], y[:split], y[split:]
