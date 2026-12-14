"""Physical layer for the project's MQ-2/3/5/7/8/9/135 + BME280 array.

Circuit model (standard MQ module)::

        Vcc ──┬── Rs (sensing element) ──┬── RL ── GND
              │                          └── V_out  → ADC

    V_out = Vcc · RL / (Rs + RL)     ⇒     Rs = RL · (Vcc − V_out) / V_out

For a reducing gas Rs falls, so V_out rises. We analyse the *conductance-like*
log response ``r(t) = ln(Rs0 / Rs(t))`` where ``Rs0`` is the clean-air baseline
resistance of the **same session** (a per-session reference, robust to slow
ageing and to the unknown absolute R0 of each individual sensor).

Nominal datasheet targets are listed for orientation only. MQ sensors are
broadly cross-sensitive MOS devices and none is selective for any cancer
biomarker; that is a *design assumption to be tested empirically*, not a fact.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from ..config import PROJECT_ROOT

SENSOR_NAMES = ["MQ2", "MQ3", "MQ5", "MQ7", "MQ8", "MQ9", "MQ135"]
RAW_COLUMNS = [f"raw_{s}" for s in SENSOR_NAMES]
ENV_COLUMNS = ["ambient_temperature_C", "ambient_relative_humidity_pct", "ambient_pressure_Pa_optional"]

NOMINAL_TARGETS = {
    "MQ2": "LPG, propane, hydrogen, methane, alcohol, smoke",
    "MQ3": "alcohol / ethanol, benzene vapour",
    "MQ5": "LPG, natural gas, coal gas",
    "MQ7": "carbon monoxide (datasheet assumes heater cycling)",
    "MQ8": "hydrogen",
    "MQ9": "carbon monoxide and combustible gases (datasheet assumes heater cycling)",
    "MQ135": "ammonia, NOx, alcohol, benzene, smoke, CO2 (air-quality)",
}


@dataclass
class HardwareConfig:
    raw_units: str = "adc_counts"            # adc_counts | voltage | resistance_ohm
    adc_bits: int = 16
    vref: float = 4.096
    vcc: float = 5.0
    sampling_hz: float = 1.0
    heater_mode: str = "constant"            # only constant heater voltage is supported
    rl_ohm: dict[str, float] = field(default_factory=lambda: {s: 10_000.0 for s in SENSOR_NAMES})
    sensors: list[str] = field(default_factory=lambda: list(SENSOR_NAMES))
    saturation_margin: float = 0.01          # fraction of full-scale treated as rail

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "HardwareConfig":
        path = Path(path) if path else PROJECT_ROOT / "configs" / "mq_array.yaml"
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)["hardware"]
        cfg = cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})
        if cfg.heater_mode != "constant":
            raise NotImplementedError(
                "Only constant heater voltage is implemented. MQ-7/MQ-9 heater cycling "
                "needs phase-locked sampling; see docs/HARDWARE.md before extending."
            )
        return cfg

    @property
    def adc_max(self) -> float:
        return float(2 ** self.adc_bits - 1)


def counts_to_voltage(counts, cfg: HardwareConfig):
    return np.asarray(counts, dtype=float) / cfg.adc_max * cfg.vref


def voltage_to_rs(v_out, rl_ohm: float, vcc: float, eps: float = 1e-6):
    """Sensor resistance from divider voltage (clipped to avoid division by 0)."""
    v = np.clip(np.asarray(v_out, dtype=float), eps, vcc - eps)
    return rl_ohm * (vcc - v) / v


def raw_to_rs(raw, sensor: str, cfg: HardwareConfig):
    """Convert a raw channel to sensor resistance Rs [ohm] according to ``cfg.raw_units``."""
    if cfg.raw_units == "resistance_ohm":
        return np.asarray(raw, dtype=float)
    v = counts_to_voltage(raw, cfg) if cfg.raw_units == "adc_counts" else np.asarray(raw, dtype=float)
    return voltage_to_rs(v, cfg.rl_ohm[sensor], cfg.vcc)


def saturation_fraction(raw, cfg: HardwareConfig) -> float:
    """Fraction of samples within ``saturation_margin`` of either ADC rail."""
    x = np.asarray(raw, dtype=float)
    if cfg.raw_units == "adc_counts":
        lo, hi = cfg.saturation_margin * cfg.adc_max, (1 - cfg.saturation_margin) * cfg.adc_max
    elif cfg.raw_units == "voltage":
        lo, hi = cfg.saturation_margin * cfg.vref, (1 - cfg.saturation_margin) * cfg.vref
    else:
        return 0.0
    return float(np.mean((x <= lo) | (x >= hi)))


def absolute_humidity_gm3(temp_c, rh_pct):
    """Absolute humidity [g/m^3] from T [deg C] and RH [%] (Magnus-Tetens).

    Breath is ~34 deg C and ~90-100 % RH: water vapour is by far the strongest
    interferent for MOS sensors, so RH/AH compensation is non-optional.
    """
    t = np.asarray(temp_c, dtype=float)
    rh = np.asarray(rh_pct, dtype=float)
    es_hpa = 6.112 * np.exp(17.62 * t / (243.12 + t))
    return 216.7 * (rh / 100.0 * es_hpa) / (273.15 + t)
