#!/usr/bin/env python
"""Produce Table 1 / Fig 8 / Fig 10 / Fig 11 from REAL MQ sessions (refuses without data).

    python scripts/make_mq_report.py
Outputs: reports/figures/mq_REAL_*.png, reports/metrics/mq_report.json
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scent_of_cancer.config import DATA_MQ, FIGURES_DIR, METRICS_DIR, MODELS_DIR, load_config
from scent_of_cancer.mq import report as R
from scent_of_cancer.mq.features import FeatureConfig
from scent_of_cancer.mq.hardware import HardwareConfig
from scent_of_cancer.mq.pipeline import InsufficientDataError, load_session_table
from scent_of_cancer.mq.qc import QCConfig
from scent_of_cancer.plotting import setup
from scent_of_cancer.utils import load_json, save_json

setup(); cfg = load_config("mq_array")
try:
    tab, _ = load_session_table(DATA_MQ / "raw", DATA_MQ / "sessions.csv", DATA_MQ / "participants.csv", HardwareConfig.from_yaml(),
                                FeatureConfig.from_dict(cfg["features"]), QCConfig.from_dict(cfg["qc"]))
except InsufficientDataError as e:
    print("REFUSING:", e); sys.exit(2)
fus = R.per_sensor_vs_fused(tab); imp = R.sensor_importance(tab); drift = R.drift_stability(tab)
fig, ax = plt.subplots(figsize=(7, 5)); f = fus.sort_values("accuracy_mean")
ax.barh(f.feature_set, 100 * f.accuracy_mean, xerr=100 * f.accuracy_sd, color=["C0" if x.startswith("Fused") else "lightgray" for x in f.feature_set])
ax.axvline(85, color="r", ls="--"); ax.set(xlabel="Participant-grouped CV accuracy (%), mean ± SD", title="Fusion vs single sensors (REAL MQ data)"); fig.savefig(FIGURES_DIR / "mq_REAL_fusion.png", dpi=140, bbox_inches="tight")
fig, ax = plt.subplots(figsize=(7, 4)); imp.sort_values().plot.barh(ax=ax); ax.set(xlabel="share of total importance (%)", title="Which sensors drive decisions (REAL MQ data)"); fig.savefig(FIGURES_DIR / "mq_REAL_importance.png", dpi=140, bbox_inches="tight")
fig, ax = plt.subplots(figsize=(7, 4))
for k, d in drift.groupby("variant"): ax.plot(d.block, 100 * d.accuracy, "o-", label=k)
ax.axhline(85, color="gray", ls="--"); ax.set(xlabel="later time block (train = earliest block)", ylabel="accuracy (%)", title="Drift stability (REAL MQ data)"); ax.legend(); fig.savefig(FIGURES_DIR / "mq_REAL_stability.png", dpi=140, bbox_inches="tight")
m = load_json(MODELS_DIR / "mq" / "mq_metrics.json")["nested_cv_overall"] if (MODELS_DIR / "mq" / "mq_metrics.json").exists() else {}
mq = {**{k: m.get(k) for k in ("accuracy", "sensitivity", "specificity")}, "fusion_gain_points": fus.attrs["fusion_gain_points"], "recovery_s": R.recovery_time_s(tab)}
save_json({"mq": mq, "fusion": fus.to_dict("records"), "importance": imp.to_dict(), "drift": drift.to_dict("records")}, METRICS_DIR / "mq_report.json")
print(fus.round(3).to_string()); print(imp.round(1).to_string()); print(drift.round(3).to_string())
