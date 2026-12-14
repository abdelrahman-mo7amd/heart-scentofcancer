# Model card — MQ-array + BME280 model (TEMPLATE — no model exists)

Fill from `models/mq/mq_metrics.json` after `scripts/train_mq.py` on **real** data. Delete nothing in the "Limitations" block.

| Field | Value |
|---|---|
| Status | `PILOT_NON_INFERENTIAL` / `VALIDATED_CANDIDATE` (from the bundle) |
| Hardware | sensor lots, `sensor_array_id`s, `device_id`s, RL values, supply/heater voltages, chamber design |
| Data | n participants per class, sites, dates, devices, operators, exclusion/QC counts (`qc_log.csv`) |
| Cohort | cases (histology, stage), controls (selection, matching), exclusion criteria, ethics approval ID |
| Confounding audit | `confounding_report` table; whether headline metric is ROC-AUC or within-batch AUC |
| Validation | nested participant-grouped CV; leave-one-day-out and leave-one-device-out AUC; independent locked test set (n, dates, sites) |
| Metrics | AUC (95 % CI), sensitivity/specificity at the locked threshold (Wilson CIs), PPV/NPV at stated prevalence, calibration |
| Ablations | env compensation on/off, drift mode, per-sensor leave-out |
| Explainability | SHAP by sensor/feature group; stability |
| Latency | measured on the deployment device |

## Limitations (mandatory text)
Research prototype. MQ sensors are non-selective; they respond to ethanol, acetone-like compounds, humidity, smoking and diet residues. Performance is valid only for the device, protocol, sample handling and population in which it was validated. Not a medical device; not for diagnosis or screening.
