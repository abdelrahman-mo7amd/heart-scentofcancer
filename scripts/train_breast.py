#!/usr/bin/env python
"""Reproduce the breast breath-MS benign-vs-malignant experiments and save the final model.

    python scripts/train_breast.py [--quick]

Outputs: reports/metrics/breast_*.json, reports/metrics/breast_oof.csv,
         models/breast_ms_benign_vs_malignant/{model.joblib,metadata.json}

SCOPE: external mass-spectrometry dataset. NOT the MQ sensor array.
"""
import argparse
import time

import joblib
import numpy as np
import pandas as pd

from scent_of_cancer.config import DATA_EXTERNAL, METRICS_DIR, MODELS_DIR, load_config
from scent_of_cancer.external.breast import load_breast
from scent_of_cancer.external.breast_training import fit_final, run_nested, summarize_nested, temporal_holdout
from scent_of_cancer.utils import environment_info, save_json, seed_everything, sha256_file

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="tiny search for smoke-testing")
ap.add_argument("--stage", choices=["all", "nested", "temporal", "final"], default="all")
args = ap.parse_args()
cfg = load_config("default")
seed = cfg["project"]["seed"]
seed_everything(seed)
if args.quick:
    cfg["external"]["breast"].update(n_trials=3, outer_repeats=1)

data = load_breast()
y, groups = data.y, data.patients["Patient_ID"].to_numpy()
c = cfg["external"]["breast"]
t0 = time.time()
if args.stage in ("all", "nested"):
    res = run_nested(data, cfg, seed)
    summ = summarize_nested(res, y, groups)
    res.oof.to_csv(METRICS_DIR / "breast_oof.csv", index=False)
    res.params.to_csv(METRICS_DIR / "breast_nested_params.csv", index=False)
    summ["per_repeat"].to_csv(METRICS_DIR / "breast_nested_per_repeat.csv", index=False)
    save_json({"nested_mean": summ["mean"], "nested_sd": summ["sd"], "auc_pooled_ci95": summ["auc_pooled_ci95"]},
              METRICS_DIR / "breast_nested_metrics.json")
    print("nested-CV mean:", {k: round(v, 3) for k, v in summ["mean"].items()})
if args.stage in ("all", "temporal"):
    th = temporal_holdout(data, cfg, seed)
    save_json({k: v for k, v in th.items() if k not in ("scores", "y")}, METRICS_DIR / "breast_temporal_holdout.json")
    pd.DataFrame({"y": th["y"], "score": th["scores"]}).to_csv(METRICS_DIR / "breast_temporal_scores.csv", index=False)
    print("temporal hold-out:", {k: round(v, 3) for k, v in th["metrics"].items() if isinstance(v, float)})
if args.stage in ("all", "final"):
    from scent_of_cancer.utils import load_json
    model, info = fit_final(data.X, y, groups, c["families"], 6 if args.quick else c["final_trials"], 5, seed, c["threshold_criterion"])
    out = MODELS_DIR / "breast_ms_benign_vs_malignant"
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "mz_columns": data.mz_cols, "threshold": info["threshold"]}, out / "model.joblib")
    est = {}
    for f, k in (("breast_nested_metrics.json", "nested_cv"), ("breast_temporal_holdout.json", "temporal_holdout")):
        if (METRICS_DIR / f).exists():
            est[k] = load_json(METRICS_DIR / f)
    save_json({
        "name": "breast_ms_benign_vs_malignant", "scope": "EXTERNAL mass-spectrometry dataset; NOT for MQ sensors; research only",
        "task": "benign vs malignant breast lesion from exhaled-breath mass spectra (patient-level)",
        "selected": info, "n_patients": int(len(y)), "n_malignant": int(y.sum()),
        "training_data_sha256": {f: sha256_file(DATA_EXTERNAL / f) for f in ("breast_breath_patient_median.csv", "breast_clinical_metadata.csv")},
        "generalisation_estimates": est, "environment": environment_info(), "seed": seed,
    }, out / "metadata.json")
    print("final model:", info)
print(f"stage {args.stage} done in {time.time()-t0:.0f}s")
