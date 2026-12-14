# Model card — `breast_ms_benign_vs_malignant` (EXTERNAL modality, research reference only)

**Not the MQ sensor array. Not a clinical device. No clinical-readiness claim.**

| | |
|---|---|
| Artifact | `models/breast_ms_benign_vs_malignant/model.joblib` (+ `metadata.json`) |
| Task | benign vs malignant breast lesion from exhaled-breath mass spectra (patient-level) |
| Data | 238 patients (77 malignant, 161 benign), median of 2 replicates, 1500 m/z bins; Mar–Nov 2022; single study |
| Model | `SpectralPreprocessor` (bins populated in >5 % of training spectra, `log1p(10x)`) → ExtraTrees (300 trees, `min_samples_leaf=3`, `max_features=0.1`, balanced); threshold 0.434 chosen on inner out-of-fold scores |
| Selection | nested CV over {L2-logistic, RBF-SVM, ExtraTrees} × hyper-parameters (Optuna TPE) |
| Environment | see `metadata.json` (scikit-learn version etc.; pickle — load only trusted files) |

## Performance (all estimates leakage-free, patient-level)
| Evaluation | AUC | Accuracy (majority baseline) | Sens / Spec |
|---|---|---|---|
| Nested CV 5×3, pooled (n=238) | 0.909 (pooled-score 95 % CI 0.878–0.948) | **0.797** (0.676) | 0.78 / 0.80 |
| …early patients Mar–Jun (n=107) | **0.60** | **0.55** (0.654) | 0.56 / 0.55 |
| …late patients Jul–Nov (n=131) | 1.00 | 0.997 (0.695) | 0.99 / 1.00 |
| Temporal hold-out, latest 30 % (n=71, all in late regime) | 0.998 (CI 0.993–1.0) | 0.986 (0.606) | 0.96 / 1.00 |
| Age-stratified AUC (nested scores) | 0.912 (CI 0.870–0.952) | — | — |
| Label-permutation null (80 perms) | 0.49 ± 0.05 | — | — |

**The 90 % accuracy target is not met in pooled leakage-free validation (0.80).** It is exceeded only within the late acquisition regime and in a temporal hold-out that lies entirely inside it.

## Known limitations
* **Regime heterogeneity** (above) — the pooled number is an average of "no useful signal" and "near-perfect"; cause unknown (instrument/protocol change vs class-linked collection artefact). Cross-regime transfer is model-dependent (logistic early→late AUC 0.99; ExtraTrees 0.51; late→early ≈ 0.67).
* **Single study, single site assumed, n=238, 77 positives.** No external validation.
* **Age confounding** (partially controlled; not eliminated).
* **Not calibrated** (ECE 0.077; scores are ranks).
* **m/z-axis fragility:** a 0.2 amu shift reduces AUC to chance.
* Benign *lesion* comparator, not healthy controls; breast cancer only; no stage information used.
* Explanations are m/z regions, not identified compounds; the top bins are not stable across bootstrap refits (top-20 Jaccard ≈ 0.5).

## Intended use
Methodological reference for how validated breath-signature modelling looks, and a robustness/XAI template. **Out of scope:** diagnosis, screening, any decision about a person, transfer to other instruments or to MQ sensors.
