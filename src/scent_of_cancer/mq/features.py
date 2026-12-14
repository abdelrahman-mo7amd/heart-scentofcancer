"""Transient feature extraction for one MQ + BME280 measurement session.

Equations
---------
Per sensor *i* with sensor resistance ``Rs_i(t)``:

* baseline        ``Rs0_i = median(Rs_i(t))`` over the last ``baseline_tail_s`` of the *baseline* phase
* log response    ``r_i(t) = ln(Rs0_i / Rs_i(t))``      (>0 when conductance rises, i.e. reducing gas / VOC)
* peak            ``r_max = max_t r_i(t)`` over the exposure window
* initial slope   OLS slope of ``r_i`` over the first ``slope_window_s`` of exposure
* rise time       ``t(90 %·r_max) − t(10 %·r_max)``
* area            ``∫ r_i dt`` (trapezoid) over the exposure window
* recovery        ``rec_frac = 1 − r_end_recovery / r_max``; ``t50`` = time for r to fall to ``r_max/2``
* fingerprint     ``f_i = r_max,i / Σ_j |r_max,j|``  (concentration-invariant pattern)

All features of a session depend only on that session's own recording (no
cross-session information), so extraction is leakage-free by construction.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from .hardware import ENV_COLUMNS, SENSOR_NAMES, HardwareConfig, absolute_humidity_gm3, raw_to_rs

PHASES = ("warmup", "baseline", "exposure", "recovery", "blank", "reference")


@dataclass
class FeatureConfig:
    baseline_tail_s: float = 20.0
    slope_window_s: float = 10.0
    smooth_window: int = 5          # Savitzky-Golay window (samples, odd); 0 disables
    smooth_poly: int = 2
    tail_s: float = 10.0            # window used for "end of phase" averages
    fixed_times_s: tuple = (10.0, 20.0, 40.0)
    sensors: list[str] = field(default_factory=lambda: list(SENSOR_NAMES))

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureConfig":
        d = dict(d)
        if "fixed_times_s" in d:
            d["fixed_times_s"] = tuple(d["fixed_times_s"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def smooth(x: np.ndarray, window: int, poly: int) -> np.ndarray:
    if window and window >= poly + 2 and len(x) >= window:
        w = window if window % 2 == 1 else window + 1
        return savgol_filter(x, w, poly, mode="interp")
    return x


def _linfit_slope(t: np.ndarray, y: np.ndarray) -> float:
    if len(t) < 3:
        return np.nan
    tc = t - t.mean()
    return float((tc * (y - y.mean())).sum() / max((tc**2).sum(), 1e-12))


def _first_crossing(t: np.ndarray, y: np.ndarray, level: float) -> float:
    idx = np.where(y >= level)[0]
    return float(t[idx[0]]) if len(idx) else np.nan


def phase_slices(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {p: g for p, g in df.groupby("phase", sort=False)}


def sensor_features(t_exp, r_exp, t_rec, r_rec, cfg: FeatureConfig, noise: float) -> dict[str, float]:
    f: dict[str, float] = {}
    t0 = t_exp[0]
    te = t_exp - t0
    i_peak = int(np.argmax(r_exp))
    r_max = float(r_exp[i_peak])
    f["r_max"] = r_max
    f["r_min"] = float(r_exp.min())
    f["r_mean"] = float(r_exp.mean())
    f["r_end"] = float(r_exp[te >= te[-1] - cfg.tail_s].mean())
    f["t_peak"] = float(te[i_peak])
    f["area"] = float(np.trapezoid(r_exp, te)) if hasattr(np, "trapezoid") else float(np.trapz(r_exp, te))
    m = te <= cfg.slope_window_s
    f["slope_init"] = _linfit_slope(te[m], r_exp[m])
    dr = np.gradient(r_exp, te) if len(te) > 2 else np.zeros_like(r_exp)
    f["slope_max"] = float(dr.max())
    f["slope_min"] = float(dr.min())
    if r_max > 0:
        t10, t90 = _first_crossing(te, r_exp, 0.1 * r_max), _first_crossing(te, r_exp, 0.9 * r_max)
        f["rise_time_10_90"] = t90 - t10 if np.isfinite(t10) and np.isfinite(t90) else np.nan
    else:
        f["rise_time_10_90"] = np.nan
    for ft in cfg.fixed_times_s:
        f[f"r_at_{int(ft)}s"] = float(np.interp(ft, te, r_exp)) if te[-1] >= ft else np.nan
    f["snr"] = float(r_max / noise) if noise > 0 else np.nan
    # recovery
    if t_rec is not None and len(t_rec) > 2:
        tr = t_rec - t_rec[0]
        r_end = float(r_rec[tr >= tr[-1] - cfg.tail_s].mean())
        f["rec_end"] = r_end
        f["rec_frac"] = float(1 - r_end / r_max) if r_max > 1e-9 else np.nan
        half = np.where(r_rec <= 0.5 * r_max)[0]
        f["rec_t50"] = float(tr[half[0]]) if len(half) else float(tr[-1])  # censored at window end
        f["rec_t50_censored"] = float(len(half) == 0)
    else:
        f.update(rec_end=np.nan, rec_frac=np.nan, rec_t50=np.nan, rec_t50_censored=np.nan)
    return f


def extract_session_features(df: pd.DataFrame, hw: HardwareConfig, cfg: FeatureConfig) -> dict[str, float]:
    """Features for ONE session (one continuous recording of one participant)."""
    df = df.sort_values("elapsed_seconds")
    ph = phase_slices(df)
    for need in ("baseline", "exposure"):
        if need not in ph or len(ph[need]) < 5:
            raise ValueError(f"session lacks a usable '{need}' phase")
    base, expo, rec = ph["baseline"], ph["exposure"], ph.get("recovery")
    out: dict[str, float] = {}
    peaks = {}
    for s in cfg.sensors:
        col = f"raw_{s}"
        rs_b = raw_to_rs(base[col].to_numpy(), s, hw)
        tail = base["elapsed_seconds"].to_numpy() >= base["elapsed_seconds"].iloc[-1] - cfg.baseline_tail_s
        rs0 = float(np.median(rs_b[tail]))
        tb = base["elapsed_seconds"].to_numpy()[tail]
        lb = np.log(rs0 / rs_b[tail])
        noise = float(1.4826 * np.median(np.abs(lb - np.median(lb)))) + 1e-9
        out[f"{s}__ln_Rs0"] = float(np.log(rs0))
        out[f"{s}__base_noise"] = noise
        out[f"{s}__base_slope"] = _linfit_slope(tb, lb)
        r_e = smooth(np.log(rs0 / raw_to_rs(expo[col].to_numpy(), s, hw)), cfg.smooth_window, cfg.smooth_poly)
        r_r = None
        t_r = None
        if rec is not None and len(rec) > 2:
            r_r = smooth(np.log(rs0 / raw_to_rs(rec[col].to_numpy(), s, hw)), cfg.smooth_window, cfg.smooth_poly)
            t_r = rec["elapsed_seconds"].to_numpy()
        feats = sensor_features(expo["elapsed_seconds"].to_numpy(), r_e, t_r, r_r, cfg, noise)
        for k, v in feats.items():
            out[f"{s}__{k}"] = v
        peaks[s] = feats["r_max"]
    denom = sum(abs(v) for v in peaks.values()) + 1e-12
    for s in cfg.sensors:
        out[f"{s}__fingerprint"] = peaks[s] / denom
    # environment (BME280) -- covariates only, carried under ENV__ prefix
    for name, col in zip(("T", "RH", "P"), ENV_COLUMNS):
        if col in df.columns:
            out[f"ENV__{name}_base"] = float(base[col].median())
            out[f"ENV__{name}_exp"] = float(expo[col].median())
    if "ENV__T_base" in out and "ENV__RH_base" in out:
        out["ENV__AH_base"] = float(absolute_humidity_gm3(out["ENV__T_base"], out["ENV__RH_base"]))
        out["ENV__AH_exp"] = float(absolute_humidity_gm3(out["ENV__T_exp"], out["ENV__RH_exp"]))
        out["ENV__dAH"] = out["ENV__AH_exp"] - out["ENV__AH_base"]
        out["ENV__dT"] = out["ENV__T_exp"] - out["ENV__T_base"]
    return out
