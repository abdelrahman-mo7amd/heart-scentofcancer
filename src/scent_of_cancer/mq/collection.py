"""Data-collection interface: serial line protocol, session recording, schema validation.

Line protocol (device -> host, one line per sample, ASCII, 115200 baud)::

    DATA,<millis>,<MQ2>,<MQ3>,<MQ5>,<MQ7>,<MQ8>,<MQ9>,<MQ135>,<T_C>,<RH_pct>,<P_Pa>
    #META,key=value,...        (optional comment/metadata lines, ignored by the parser)

The host (this module) owns the *phase* label and the participant/session
identifiers, so the firmware stays dumb and cannot mislabel data.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT
from .hardware import SENSOR_NAMES

DATA_FIELDS = ["millis", *SENSOR_NAMES, "T_C", "RH_pct", "P_Pa"]


def required_fields() -> list[str]:
    with open(PROJECT_ROOT / "configs" / "mq_record_schema.json", "r", encoding="utf-8") as fh:
        return json.load(fh)["required_record_fields"]


def parse_data_line(line: str) -> dict | None:
    """Parse one ``DATA,...`` line; returns ``None`` for non-data/corrupt lines."""
    line = line.strip()
    if not line.startswith("DATA,"):
        return None
    parts = line.split(",")[1:]
    if len(parts) != len(DATA_FIELDS):
        return None
    try:
        vals = [float(p) for p in parts]
    except ValueError:
        return None
    if not np.all(np.isfinite(vals)):
        return None
    return dict(zip(DATA_FIELDS, vals))


@dataclass
class SessionRecorder:
    participant_code: str
    session_id: str
    device_id: str
    sensor_array_id: str
    calibration_id: str
    warmup_minutes: float
    phase: str = "warmup"
    rows: list[dict] = field(default_factory=list)
    n_dropped: int = 0
    _t0_ms: float | None = None

    def set_phase(self, phase: str) -> None:
        self.phase = phase

    def add_line(self, line: str, utc_now: pd.Timestamp | None = None) -> bool:
        rec = parse_data_line(line)
        if rec is None:
            self.n_dropped += 1
            return False
        if self._t0_ms is None:
            self._t0_ms = rec["millis"]
        ts = utc_now if utc_now is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
        self.rows.append({
            "participant_code_pseudonymous": self.participant_code,
            "session_id": self.session_id,
            "timestamp_utc": ts,
            "elapsed_seconds": (rec["millis"] - self._t0_ms) / 1000.0,
            "phase": self.phase,
            "sensor_warmup_minutes": self.warmup_minutes,
            "ambient_temperature_C": rec["T_C"],
            "ambient_relative_humidity_pct": rec["RH_pct"],
            "ambient_pressure_Pa_optional": rec["P_Pa"],
            "device_id": self.device_id,
            "sensor_array_id": self.sensor_array_id,
            "calibration_id": self.calibration_id,
            **{f"raw_{s}": rec[s] for s in SENSOR_NAMES},
        })
        return True

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def save(self, directory: str | Path) -> Path:
        df = self.to_frame()
        errs = validate_session_frame(df)
        if errs:
            raise ValueError("session failed schema validation: " + "; ".join(errs))
        out = Path(directory) / f"{self.session_id}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        return out


def validate_session_frame(df: pd.DataFrame) -> list[str]:
    errs = []
    missing = [c for c in required_fields() if c not in df.columns]
    if missing:
        errs.append(f"missing required columns: {missing}")
        return errs
    if df["session_id"].nunique() != 1:
        errs.append("more than one session_id in a file")
    if df["participant_code_pseudonymous"].nunique() != 1:
        errs.append("more than one participant in a file")
    if not df["elapsed_seconds"].is_monotonic_increasing:
        errs.append("elapsed_seconds not monotonic")
    bad = sorted(set(df["phase"]) - {"warmup", "baseline", "exposure", "recovery", "blank", "reference"})
    if bad:
        errs.append(f"unknown phases {bad}")
    ident = df["participant_code_pseudonymous"].astype(str).iloc[0]
    if any(ch in ident for ch in (" ", "@")):
        errs.append("participant code looks like a name/e-mail; use a pseudonymous code")
    return errs


def run_timeline(
    lines: Iterable[str],
    recorder: SessionRecorder,
    timeline: list[tuple[str, float]],
    sampling_hz: float = 1.0,
) -> SessionRecorder:
    """Drive a recording from any line source (serial port or a replayed file).

    ``timeline`` is e.g. ``[("baseline", 90), ("exposure", 90), ("recovery", 120)]``;
    phase switches after the stated number of *valid samples* (clock-independent,
    so replay in tests is deterministic).
    """
    sched = [(p, int(round(d * sampling_hz))) for p, d in timeline]
    i_phase, count = 0, 0
    recorder.set_phase(sched[0][0])
    for line in lines:
        if not recorder.add_line(line):
            continue
        count += 1
        if count >= sched[i_phase][1]:
            i_phase += 1
            count = 0
            if i_phase >= len(sched):
                break
            recorder.set_phase(sched[i_phase][0])
    return recorder


def serial_lines(port: str, baud: int = 115200, timeout: float = 2.0) -> Iterator[str]:
    """Yield decoded lines from a serial port (requires ``pyserial``)."""
    import serial  # imported lazily so the package works without hardware

    with serial.Serial(port, baud, timeout=timeout) as ser:
        ser.reset_input_buffer()
        while True:
            raw = ser.readline()
            if raw:
                yield raw.decode("ascii", errors="ignore")
