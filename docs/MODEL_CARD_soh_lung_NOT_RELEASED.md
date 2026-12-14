# Model card — S-OH lung-cancer (C34) e-nose model: **NOT RELEASED**

No model is shipped because none passes controlled validation.

* Data: 1234 patients, 100 C34 (8.1 %), 17-channel MOS e-nose + BME280. Not the MQ array.
* Naive stratified 5-fold: AUC 0.85–0.89 for sensor-side feature sets, accuracy up to 0.94 at threshold 0.5 (majority baseline 0.919). **Recording time alone** gets AUC 0.89; **BME280 alone** 0.87.
* Batch-controlled (leave-one-week-out training, within-week comparisons): response features (Δ, fractional) AUC 0.44–0.50; best e-nose-side sets 0.57–0.60 (baseline/environment-based, not significant after correcting 14 tests); **age + sex 0.82–0.83**.
* Group-permutation audit: the naive model relies on BME280 and absolute exposure levels, not on response columns.
* Conclusion: the data do not demonstrate lung-cancer breath chemistry detectable by this e-nose; recording batch, age and sex explain the apparent performance. Limits: only patient-level summaries, limited within-week power (≈ 4 k comparable pairs).
* Value retained: a real e-nose drift dataset (notebook 03) and a worked example of shortcut detection.
