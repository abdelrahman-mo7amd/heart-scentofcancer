#!/usr/bin/env python
"""Run the trained MQ model on one recorded session CSV (research use only)."""
import argparse
import json

import pandas as pd

from scent_of_cancer.config import MODELS_DIR, load_config
from scent_of_cancer.mq.inference import MQPredictor

ap = argparse.ArgumentParser()
ap.add_argument("session_csv")
ap.add_argument("--model", default=str(MODELS_DIR / "mq" / "mq_model.joblib"))
a = ap.parse_args()
pred = MQPredictor.load(a.model, abstain_band=tuple(load_config("mq_array")["inference"]["abstain_band"]))
out = pred.predict_session(pd.read_csv(a.session_csv, parse_dates=["timestamp_utc"]))
print(json.dumps(out.__dict__, indent=2, default=str))
