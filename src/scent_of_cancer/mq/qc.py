"""Quality-control gates. A session that fails QC must not be classified."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .hardware import ENV_COLUMNS, HardwareConfig, RAW_COLUMNS, saturation_fraction


@dataclass
class QCConfig:
    min_warmup_minutes: float = 10.0
    min_baseline_s: float = 60.0
    min_exposure_s: float = 30.0
    min_recovery_s: float = 30.0
    max_gap_s: float = 5.0
    max_saturation_fraction: float = 0.02
    max_baseline_slope_per_s: float = 5e-4     # |d ln Rs / dt| in the baseline tail
    min_snr: float = 3.0                       # r_max / baseline noise on >= min_sensors_snr sensors
    min_sensors_snr: int = 3
    temp_range_c: tuple = (10.0, 40.0)
    rh_range_pct: tuple = (5.0, 99.0)

    @classmethod
    def from_dict(cls, d: dict) -> "QCConfig":
        d = dict(d)
        for k in ("temp_range_c", "rh_range_pct"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class QCResult:
    passed: bool
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def check_raw_session(df: pd.DataFrame, hw: HardwareConfig, qc: QCConfig) -> QCResult:
    """Checks that need only the raw recording."""
    fail, warn = [], []
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        return QCResult(False, [f"missing sensor columns: {missing}"])
    if df[RAW_COLUMNS].isna().any().any():
        fail.append("NaN in raw sensor channels")
    if "sensor_warmup_minutes" in df.columns and df["sensor_warmup_minutes"].iloc[0] < qc.min_warmup_minutes:
        fail.append(f"warm-up {df['sensor_warmup_minutes'].iloc[0]:.1f} min < {qc.min_warmup_minutes} min")
    for ph, need in (("baseline", qc.min_baseline_s), ("exposure", qc.min_exposure_s), ("recovery", qc.min_recovery_s)):
        g = df[df["phase"] == ph]
        dur = float(g["elapsed_seconds"].max() - g["elapsed_seconds"].min()) if len(g) else 0.0
        if dur < need:
            (fail if ph != "recovery" else warn).append(f"phase '{ph}' lasts {dur:.0f}s < {need:.0f}s")
    gaps = np.diff(df["elapsed_seconds"].to_numpy())
    if len(gaps) and gaps.max() > qc.max_gap_s:
        fail.append(f"sampling gap of {gaps.max():.1f}s > {qc.max_gap_s}s")
    for c in RAW_COLUMNS:
        sf = saturation_fraction(df[c].to_numpy(), hw)
        if sf > qc.max_saturation_fraction:
            fail.append(f"{c}: {sf:.1%} of samples at ADC rail")
    if "ambient_temperature_C" in df.columns:
        t = df["ambient_temperature_C"]
        if t.isna().any():
            fail.append("BME280 temperature missing")
        elif not t.between(*qc.temp_range_c).all():
            fail.append("BME280 temperature outside permitted range")
    else:
        fail.append("BME280 temperature column absent")
    if "ambient_relative_humidity_pct" in df.columns:
        rh = df["ambient_relative_humidity_pct"]
        if rh.isna().any():
            fail.append("BME280 humidity missing")
        elif not rh.between(*qc.rh_range_pct).all():
            warn.append("BME280 humidity outside nominal range (sensor saturation near 100 % RH?)")
    else:
        fail.append("BME280 humidity column absent")
    return QCResult(not fail, fail, warn)


def check_features(feats: dict[str, float], sensors: list[str], qc: QCConfig) -> QCResult:
    fail, warn = [], []
    n_ok = sum(1 for s in sensors if feats.get(f"{s}__snr", 0) >= qc.min_snr)
    if n_ok < qc.min_sensors_snr:
        fail.append(f"only {n_ok} sensors with SNR >= {qc.min_snr} (no usable exposure response)")
    for s in sensors:
        if abs(feats.get(f"{s}__base_slope", 0)) > qc.max_baseline_slope_per_s:
            warn.append(f"{s}: baseline still drifting ({feats[f'{s}__base_slope']:.2e}/s)")
    return QCResult(not fail, fail, warn)
