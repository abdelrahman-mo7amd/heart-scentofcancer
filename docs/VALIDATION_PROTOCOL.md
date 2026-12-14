# Validation protocol

1. **Unit of independence = participant.** Sessions/replicates of one participant never straddle a split (`StratifiedGroupKFold`).
2. **Everything fitted is fitted in-fold:** imputer, scaler, feature selection, environment compensator, drift corrector, hyper-parameters, family, **decision threshold**, calibrator.
3. **Nested CV** (outer repeated 5-fold; inner Optuna 3-fold) for any model-selection claim. The outer fold is touched once.
4. **Confounding audit before modelling** (`mq.pipeline.confounding_report`; notebook 01 for S-OH): label vs date/device/operator/site/age/sex. If significant, headline = **within-batch AUC** (pairs from the same batch only) and `confounded: true` is written to the metrics file.
5. **Batch-held-out generalisation:** leave-one-day-out and leave-one-device-out AUC.
6. **Locked independent test:** model, threshold and pipeline frozen (hash recorded) *before* the test participants are measured; ideally another day/operator/site and a second physical array.
7. **Baselines always reported:** majority-class accuracy, age(+sex)-only model, time-/environment-only model, label-permutation null.
8. **Metrics:** ROC-AUC with cluster-bootstrap CI; sensitivity/specificity with Wilson CI at the pre-specified threshold; balanced accuracy, MCC, PPV/NPV *at stated prevalence*, calibration (Brier, ECE). Accuracy is never reported alone.
9. **Leakage canaries:** unit test (label independent of signal ⇒ AUC≈0.5) and real-data permutation null.
10. **Claims:** none of clinical utility; "90 % accuracy" is meaningful only for a locked threshold on an independent, batch-balanced test set with its CI.

## Sample size (computed by `validation.n_for_proportion`, `n_for_auc_ci`)
| Goal | Participants |
|---|---|
| Sensitivity (or specificity) 90 % ± 5 % (95 % CI), per class | **139** |
| AUC 0.90 with CI half-width 0.05 (Hanley–McNeil) | 79 per class |
| Pilot (feasibility, non-inferential) | ≥ 10 per class (code minimum) |
Plan for ≥ 140 cases and ≥ 140 controls plus attrition (QC failures), interleaved across days and devices.
