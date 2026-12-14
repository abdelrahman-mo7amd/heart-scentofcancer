"""Deployment-side inference for one MQ + BME280 session, with QC, abstention and timing."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import FeatureConfig, extract_session_features
from .hardware import HardwareConfig
from .qc import QCConfig, check_features, check_raw_session

DISCLAIMER = ("RESEARCH USE ONLY. Not a medical device and not clinically validated. "
              "Output must not be used for diagnosis, screening decisions or patient management.")


class ModelNotAvailableError(RuntimeError):
    pass


@dataclass
class Prediction:
    status: str                     # OK | QC_REJECTED | UNCERTAIN
    probability: float | None
    label: str | None
    qc_failures: list[str] = field(default_factory=list)
    qc_warnings: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    model_status: str = ""
    disclaimer: str = DISCLAIMER


class MQPredictor:
    def __init__(self, bundle: dict, abstain_band: tuple[float, float] = (0.35, 0.65)):
        self.b = bundle
        self.hw = HardwareConfig(**{k: v for k, v in bundle["hw"].items() if k in HardwareConfig.__dataclass_fields__})
        self.fcfg = FeatureConfig.from_dict(bundle["feature_cfg"])
        self.qc = QCConfig.from_dict(bundle["qc_cfg"])
        self.model = bundle["model"]
        self.cols = bundle["feature_columns"]
        self.t0 = pd.Timestamp(bundle["t0_timestamp"])
        self.band = abstain_band

    @classmethod
    def load(cls, path: str | Path, **kw) -> "MQPredictor":
        path = Path(path)
        if not path.exists():
            raise ModelNotAvailableError(
                f"{path} not found. No MQ model ships with this repository: it must be trained on real, "
                "ethically approved MQ-array measurements (scripts/train_mq.py).")
        return cls(joblib.load(path), **kw)

    def predict_session(self, df: pd.DataFrame) -> Prediction:
        tm: dict[str, float] = {}
        t_all = time.perf_counter()
        t = time.perf_counter()
        q = check_raw_session(df, self.hw, self.qc)
        tm["qc_raw"] = (time.perf_counter() - t) * 1e3
        if not q.passed:
            return Prediction("QC_REJECTED", None, None, q.failures, q.warnings, tm, self.b["status"])
        t = time.perf_counter()
        feats = extract_session_features(df, self.hw, self.fcfg)
        tm["features"] = (time.perf_counter() - t) * 1e3
        q2 = check_features(feats, self.fcfg.sensors, self.qc)
        if not q2.passed:
            return Prediction("QC_REJECTED", None, None, q2.failures, q.warnings + q2.warnings, tm, self.b["status"])
        feats["meta__device_id"] = df["device_id"].iloc[0]
        feats["meta__timestamp"] = df["timestamp_utc"].iloc[0]
        feats["meta__t_hours"] = (pd.Timestamp(feats["meta__timestamp"]) - self.t0).total_seconds() / 3600
        feats["meta__is_reference"], feats["meta__is_blank"] = 0, 0
        row = pd.DataFrame([feats]).reindex(columns=self.cols)
        t = time.perf_counter()
        p = float(self.model.predict_proba(row)[0, 1])
        tm["model"] = (time.perf_counter() - t) * 1e3
        tm["total"] = (time.perf_counter() - t_all) * 1e3
        lo, hi = self.band
        status = "UNCERTAIN" if lo <= p <= hi else "OK"
        label = None if status == "UNCERTAIN" else ("positive-screen-signal" if p > hi else "negative-screen-signal")
        return Prediction(status, p, label, [], q.warnings + q2.warnings, tm, self.b["status"])
