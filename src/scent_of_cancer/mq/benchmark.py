"""Latency benchmarking of the MQ inference path.

The model used here is a TIMING PLACEHOLDER trained on SYNTHETIC data purely so
that the feature-extraction + compensation + classifier code path has the right
shape and cost. It is never saved in ``models/`` and its predictions are
meaningless. Real latency must be re-measured with the real model on the target
hardware (e.g. Raspberry Pi) via ``scripts/benchmark_latency.py``.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config
from .features import FeatureConfig
from .hardware import HardwareConfig
from .inference import MQPredictor
from .pipeline import table_from_frames, train_mq
from .synthetic import synthetic_session


def build_timing_placeholder(out_dir: Path, n_per_class: int = 14, seed: int = 0):
    cfg = load_config("mq_array")
    cfg["training"].update(n_trials=2, outer_repeats=1, families=["logreg"])
    hw = HardwareConfig.from_yaml()
    fc = FeatureConfig.from_dict(cfg["features"])
    rng = np.random.default_rng(seed)
    frames, meta = [], []
    for i in range(2 * n_per_class + 16):
        subj = i < 2 * n_per_class
        sid = f"T{i:03d}"
        frames.append(synthetic_session(hw, rng, i % 2 if subj else 0, 0.5, f"TP{i:03d}", sid, t0_hours=(i % 5) * 24.0))
        meta.append({"session_id": sid, "session_type": "subject" if subj else "reference",
                     "label": i % 2 if subj else np.nan, "site": "A", "operator": "x"})
    tab = table_from_frames(frames, pd.DataFrame(meta), hw, fc)
    res = train_mq(tab, cfg, out_dir, pilot=True, quick=True)
    return res, frames, hw


def benchmark_predictor(pred: MQPredictor, frames: list[pd.DataFrame], n: int = 100) -> dict:
    stage: dict[str, list[float]] = {}
    totals = []
    for i in range(n):
        f = frames[i % len(frames)]
        t = time.perf_counter()
        out = pred.predict_session(f)
        totals.append((time.perf_counter() - t) * 1e3)
        for k, v in out.timings_ms.items():
            stage.setdefault(k, []).append(v)
    q = lambda a: {"median_ms": float(np.median(a)), "p95_ms": float(np.quantile(a, .95)), "max_ms": float(np.max(a))}
    return {"n": n, "end_to_end": q(totals), "stages": {k: q(v) for k, v in stage.items() if k != "total"}}
