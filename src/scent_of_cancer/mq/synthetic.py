"""SYNTHETIC MQ-sensor signal generator -- FOR SOFTWARE TESTS AND TIMING ONLY.

*****************************************************************************
*  Nothing produced here is a measurement. It exists so that unit tests can   *
*  verify that the feature extractor, compensators, drift detectors, QC and   *
*  pipeline code behave correctly on signals whose ground truth is known.     *
*  Never report accuracy, AUC or any clinical-sounding number computed from   *
*  this module. Models trained on it are timing placeholders, not models.     *
*****************************************************************************

Forward model (first-order MOS kinetics + humidity/temperature interference)::

    ln(Rs/Rs0)(t) = −r(t) − γ_i·ΔAH(t) − κ_i·ΔT(t) + drift_i + ε_i(t)
    r(t) rises as r∞(1 − e^{−t/τ_a}) during exposure and decays as r_e e^{−t/τ_d} afterwards
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .hardware import SENSOR_NAMES, HardwareConfig, absolute_humidity_gm3


def synthetic_session(
    hw: HardwareConfig,
    rng: np.random.Generator,
    label: int = 0,
    effect_size: float = 0.0,
    participant: str = "SYN001",
    session_id: str = "SYN-S001",
    device_id: str = "SYN-DEV",
    t0_hours: float = 0.0,
    sensitivity_scale: float = 1.0,
    baseline_walk: float = 0.0,
    humidity_gain: float = 1.0,
    temperature_gain: float = 1.0,
    durations=(90, 90, 120),
    noise: float = 0.004,
    warmup_minutes: float = 30.0,
    T0_c: float | None = None,
    RH0_pct: float | None = None,
    dT_c: float | None = None,
    dRH_pct: float | None = None,
    r_inf_override=None,
) -> pd.DataFrame:
    n_b, n_e, n_r = (int(d * hw.sampling_hz) for d in durations)
    dt = 1.0 / hw.sampling_hz
    n = n_b + n_e + n_r
    t = np.arange(n) * dt
    phase = np.array(["baseline"] * n_b + ["exposure"] * n_e + ["recovery"] * n_r)
    k = len(SENSOR_NAMES)
    srng = np.random.default_rng(12345)          # fixed per-sensor "hardware" constants
    alpha = srng.uniform(0.04, 0.12, k)          # base sensitivity
    class_w = srng.normal(0, 1, k)               # how the (synthetic) class effect loads on sensors
    gamma = srng.uniform(0.004, 0.02, k)         # ln Rs change per g/m^3 absolute humidity
    kappa = srng.uniform(-0.01, 0.0, k)          # per deg C
    tau_a, tau_d = srng.uniform(15, 40, k), srng.uniform(40, 90, k)
    rs0 = srng.uniform(8e3, 40e3, k) * np.exp(baseline_walk)

    T0, RH0 = rng.normal(23.0, 1.0), rng.normal(45.0, 6.0)
    dT, dRH = rng.normal(8.0, 1.0), rng.normal(35.0, 5.0)
    T0 = T0 if T0_c is None else float(T0_c)            # optional user-specified environment (what-if tool)
    RH0 = RH0 if RH0_pct is None else float(RH0_pct)
    dT = dT if dT_c is None else float(dT_c)
    dRH = dRH if dRH_pct is None else float(dRH_pct)
    T = np.full(n, T0); RH = np.full(n, RH0)
    # breath enters the chamber at exposure start: T/RH rise with tau ~ 12 s, relax after exposure
    te_ = np.clip(t - n_b * dt, 0, None)
    td_ = np.clip(t - (n_b + n_e) * dt, 0, None)
    rise = 1 - np.exp(-te_ / 12.0)
    level_end = 1 - np.exp(-(n_e * dt) / 12.0)
    shape = np.where(phase == "baseline", 0.0, np.where(phase == "exposure", rise, level_end * np.exp(-td_ / 40.0)))
    T = T0 + dT * shape
    RH = RH0 + dRH * shape
    T += rng.normal(0, 0.05, n); RH += rng.normal(0, 0.3, n)
    RH = np.clip(RH, 1, 99)
    AH = absolute_humidity_gm3(T, RH)
    dAH = AH - AH[:n_b].mean()

    r_inf = sensitivity_scale * alpha * (1.0 + 0.8 * effect_size * (2 * label - 1) * class_w) * rng.lognormal(0, 0.15)
    if r_inf_override is not None:                       # what-if: user-specified plateau responses ln(Rs0/Rs)
        r_inf = np.asarray(r_inf_override, dtype=float)
    r = np.zeros((n, k))
    for i in range(k):
        te = np.clip(t - n_b * dt, 0, None)
        up = r_inf[i] * (1 - np.exp(-te / tau_a[i]))
        peak_end = r_inf[i] * (1 - np.exp(-(n_e * dt) / tau_a[i]))
        td = np.clip(t - (n_b + n_e) * dt, 0, None)
        r[:, i] = np.where(phase == "baseline", 0.0, np.where(phase == "exposure", up, peak_end * np.exp(-td / tau_d[i])))
    ln_rs = -r - humidity_gain * gamma * dAH[:, None] - temperature_gain * kappa * (T - T[:n_b].mean())[:, None]
    ln_rs += rng.normal(0, noise, (n, k))
    rs = rs0 * np.exp(ln_rs)
    rl = np.array([hw.rl_ohm[s_] for s_ in SENSOR_NAMES])
    v = hw.vcc * rl / (rs + rl)
    counts = np.clip(np.round(v / hw.vref * hw.adc_max), 0, hw.adc_max)
    df = pd.DataFrame(counts, columns=[f"raw_{s}" for s in SENSOR_NAMES])
    df.insert(0, "phase", phase)
    df.insert(0, "elapsed_seconds", t)
    df.insert(0, "timestamp_utc", pd.Timestamp("2030-01-01") + pd.to_timedelta(t0_hours * 3600 + t, unit="s"))
    df.insert(0, "participant_code_pseudonymous", participant)
    df.insert(0, "session_id", session_id)
    df["sensor_warmup_minutes"] = warmup_minutes
    df["ambient_temperature_C"], df["ambient_relative_humidity_pct"] = T, RH
    df["ambient_pressure_Pa_optional"] = 101_000 + rng.normal(0, 30, n)
    df["device_id"], df["sensor_array_id"], df["calibration_id"] = device_id, "SYN-ARRAY", "SYN-CAL"
    return df
