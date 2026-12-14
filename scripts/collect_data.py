#!/usr/bin/env python
"""Record one session from the logger firmware over serial (or replay a log file).

    python scripts/collect_data.py --port /dev/ttyUSB0 --participant P0007 --session S0007 \
        --device DEV01 --array ARR01 --calibration CAL01 --warmup-min 30 [--session-type subject|blank|reference]

Phases follow configs/mq_array.yaml (baseline -> exposure -> recovery). The operator is
prompted at each phase switch so that breath sampling is synchronised with the label.
"""
import argparse
from pathlib import Path

from scent_of_cancer.config import DATA_MQ, load_config
from scent_of_cancer.mq.collection import SessionRecorder, run_timeline, serial_lines

ap = argparse.ArgumentParser()
ap.add_argument("--port"); ap.add_argument("--replay", help="text file of DATA lines instead of a serial port")
ap.add_argument("--participant", required=True); ap.add_argument("--session", required=True)
ap.add_argument("--device", required=True); ap.add_argument("--array", required=True); ap.add_argument("--calibration", required=True)
ap.add_argument("--warmup-min", type=float, required=True)
ap.add_argument("--session-type", default="subject", choices=["subject", "blank", "reference"])
a = ap.parse_args()
cfg = load_config("mq_array")
rec = SessionRecorder(a.participant, a.session, a.device, a.array, a.calibration, a.warmup_min)
# blank / reference sessions use the same 'exposure' window (humidified clean air / standard gas);
# session_type is recorded in data/mq_sensor/sessions.csv, not in the phase column.
timeline = [tuple(t) for t in cfg["protocol"]["timeline"]]
lines = open(a.replay) if a.replay else serial_lines(a.port)
print("Timeline:", timeline, "\nStart when the participant is ready; the exposure phase will be announced.")
run_timeline(lines, rec, timeline, cfg["hardware"]["sampling_hz"])
out = rec.save(DATA_MQ / "raw")
print(f"saved {out} ({len(rec.rows)} rows, {rec.n_dropped} corrupt lines dropped)")
print("Remember: add the session to data/mq_sensor/sessions.csv and the participant to participants.csv")
