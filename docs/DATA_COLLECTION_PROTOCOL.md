# Data-collection protocol for the MQ array (what is still required)

**Nothing in this repository can be trained on MQ data until these measurements exist.** This is a *technical* protocol; clinical, ethics (IRB/REC), consent, privacy and sampling-hygiene requirements must be set with your clinical partners and approved before any participant is measured.

## A. Required real measurements
1. **Cases/controls:** ≥ 140 histologically confirmed cases of the *target* cancer and ≥ 140 controls (inferential); ≥ 10 per class for a pilot. Controls should be matched on age, sex, smoking status, fasting and comorbidity-relevant factors; record them (`participants.csv`).
2. **Interleaving (the lesson of S-OH):** every collection day / device / operator must contain both classes in similar proportions, in randomised order. Never collect all cases in one block.
3. **Per session** (schema in `configs/mq_record_schema.json`): warm-up (≥ 10 min enforced, longer recommended), baseline (≥ 60 s clean air), exposure (breath, ≥ 30 s), recovery (≥ 30 s), 1 Hz or faster raw ADC counts of all 7 sensors + BME280 T/RH/P **inside the chamber**.
4. **Daily per device:** one **reference exposure** (same standard gas/vapour, same concentration, e.g. ethanol in air from a certified source) and one **blank** (humidified clean air at breath-like T/RH) session — label-free, used to fit environment/drift correction and to run `DriftMonitor`.
5. **Replicates:** ≥ 2 sessions per participant if tolerable (grouped by participant in analysis).
6. **Devices:** ≥ 2 physical arrays if you ever intend to deploy more than one; log `sensor_array_id`, `calibration_id`, RL, supply and heater voltages, sensor lot and age.
7. **Covariates:** age, sex, BMI, smoking, alcohol, last meal/fasting hours, medications, time of day, collection site/operator, room T/RH.
8. **Independent test set:** a later block (ideally another site/operator) measured only after the model is frozen.

## B. Practical sampling notes
* Humidity dominates MOS response to breath: control it physically (drier / pre-conditioning / matched humidified blanks) *and* log BME280; do not rely on software alone.
* Use end-tidal (alveolar) sampling consistently; record the sampling method.
* Avoid ethanol-based hand sanitiser/mouthwash, smoking, strong food before sampling (these are the MQ-3/MQ-135 confounders par excellence) — and record violations.

## C. File layout
See `data/mq_sensor/README.md`. Validate every file with `validate_session_frame`; `scripts/collect_data.py` writes compliant files.

## D. Decision after data exist
`python scripts/train_mq.py --pilot` (small n) → `python scripts/train_mq.py` (inferential n). Read `models/mq/mq_metrics.json`: `status`, `confounded`, `headline`, batch-held-out AUCs.
