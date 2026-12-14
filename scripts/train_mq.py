#!/usr/bin/env python
"""Train and validate the MQ-array model on REAL measurements.

    python scripts/train_mq.py [--pilot] [--quick] [--data-dir data/mq_sensor]

Refuses to run without real data (InsufficientDataError). With fewer participants
than the inferential threshold it requires --pilot and stamps the output
PILOT_NON_INFERENTIAL. See docs/DATA_COLLECTION_PROTOCOL.md for the data layout.
"""
import argparse
import sys
from pathlib import Path

from scent_of_cancer.config import DATA_MQ, MODELS_DIR, load_config
from scent_of_cancer.mq.features import FeatureConfig
from scent_of_cancer.mq.hardware import HardwareConfig
from scent_of_cancer.mq.pipeline import InsufficientDataError, load_session_table, train_mq
from scent_of_cancer.mq.qc import QCConfig

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", type=Path, default=DATA_MQ)
ap.add_argument("--out-dir", type=Path, default=MODELS_DIR / "mq")
ap.add_argument("--pilot", action="store_true")
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
cfg = load_config("mq_array")
try:
    tab, qc_log = load_session_table(a.data_dir / "raw", a.data_dir / "sessions.csv", a.data_dir / "participants.csv",
                                     HardwareConfig.from_yaml(), FeatureConfig.from_dict(cfg["features"]), QCConfig.from_dict(cfg["qc"]))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    qc_log.to_csv(a.out_dir / "qc_log.csv", index=False)
    print(qc_log.status.value_counts().to_string())
    res = train_mq(tab, cfg, a.out_dir, pilot=a.pilot, quick=a.quick)
except InsufficientDataError as e:
    print("REFUSING TO TRAIN:", e)
    sys.exit(2)
print("status:", res.status, "| model:", res.model_path)
print("headline metric:", res.metrics["headline"], "| confounded:", res.metrics["confounded"])
print("nested-CV:", {k: round(v, 3) for k, v in res.metrics["nested_cv_overall"].items() if isinstance(v, float)})
