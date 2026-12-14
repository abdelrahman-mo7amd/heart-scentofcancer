#!/usr/bin/env python
"""Measure compute latency on THIS machine (run it on the deployment hardware).

Uses a timing-placeholder model trained on synthetic data unless --model is given
(then real sessions from --sessions are replayed).
"""
import argparse
import glob
import tempfile
from pathlib import Path

import pandas as pd

from scent_of_cancer.mq.benchmark import benchmark_predictor, build_timing_placeholder
from scent_of_cancer.mq.inference import MQPredictor
from scent_of_cancer.utils import save_json

ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--sessions", help="glob of real session CSVs"); ap.add_argument("-n", type=int, default=200)
a = ap.parse_args()
if a.model:
    frames = [pd.read_csv(f, parse_dates=["timestamp_utc"]) for f in sorted(glob.glob(a.sessions))]
    pred = MQPredictor.load(a.model)
else:
    res, frames, _ = build_timing_placeholder(Path(tempfile.mkdtemp()))
    pred = MQPredictor.load(res.model_path)
    print("NOTE: timing placeholder model on SYNTHETIC data - timings only.")
pred.predict_session(frames[0])
out = benchmark_predictor(pred, frames, a.n)
print(out["end_to_end"]); save_json(out, "reports/metrics/latency_benchmark_local.json")
