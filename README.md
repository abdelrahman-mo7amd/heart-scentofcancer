![Sticker](sticker.png)

**Research framework for exhaled-breath VOC analysis with a low-cost electronic nose (MQ-2/3/5/7/8/9/135 + BME280).**
Scientific audit of external datasets · hardware-specific MQ pipeline · leakage-aware validation · explainability · reproducible notebooks.

> ### ⚠️ Read this first — honest project status
> * **No real MQ-array measurements exist yet.** None of the supplied datasets was recorded with your sensors, and none were fabricated. The MQ pipeline is fully implemented and unit-tested, but **no MQ model, accuracy or latency-on-real-data can be reported**; `scripts/train_mq.py` refuses to train without real data.
> * **The 90 % accuracy target was not reached under leakage-free validation** on any external dataset: breast breath-MS nested CV = **0.80 accuracy / 0.91 AUC** (0.99 accuracy only inside one acquisition regime); the S-OH e-nose lung-cancer "performance" (accuracy ≈ 94 %, AUC ≈ 0.86) **disappears under batch-controlled evaluation** (within-week AUC ≈ 0.5).
> * **Not a medical device. No clinical readiness is claimed.**

## 1. Key results

| Experiment (external data, **not** MQ) | Naive / headline | Rigorous result | Verdict |
|---|---|---|---|
| **S-OH** 17-ch MOS e-nose, lung C34 vs rest (n=1234, 8.1 % C34) | acc ≈ 0.94 (baseline 0.919), AUC 0.86 | *recording time alone* AUC 0.89; within-week leave-one-week-out AUC of e-nose response features **0.44–0.50**, best baseline/BME-based sets 0.57–0.60 (n.s. after correction); age+sex **0.83** | **No evidence of breath signal; model not released** |
| **Breast** breath-MS, benign vs malignant (n=238, 77 malignant) | — | nested CV (patient-level): **AUC 0.909, acc 0.797** (baseline 0.676), sens 0.78 / spec 0.80; age-stratified AUC 0.912; permutation null 0.49 ± 0.05 | Real signal, **90 % acc. not met** |
| …by acquisition regime | | Mar–Jun 2022: AUC **0.60**, acc 0.55 (< baseline 0.65) · Jul–Nov 2022: AUC ≈ 1.00, acc 0.997 | **Unexplained heterogeneity — limits any claim** |
| …temporal hold-out (latest 30 %, n=71) | | AUC 0.998, acc 0.986 (CI 0.96–1.0) — but entirely inside the high-separability regime | Not a general estimate |
| **MQ array** | — | — | **Awaiting real data** |
| Compute latency (end-to-end QC→features→compensation→model) | | ≈ 35 ms median, ≈ 140 ms worst (1 vCPU sandbox, *timing placeholder model on synthetic input*); breast model 14 ms | ≪ 9 s budget; re-measure on target hardware |

The "9-second" requirement is met for **post-acquisition compute**; the sensor protocol itself (baseline + exposure + recovery) takes ≈ 5 min plus warm-up, which MQ sensor kinetics do not allow to shrink to 9 s without new validation (notebook 07).

![naive vs controlled](reports/figures/01_soh_naive_vs_controlled.png)
![regime](reports/figures/06_breast_roc_by_regime.png)

## 1b. Try it — interface and real-results notebook
```powershell
streamlit run app\streamlit_app.py          # interactive interface (5 modes)
```
* **Interface:** simulation mode for presentations (always bannered), what-if entry of sensor values, upload of real sessions, the real external breast-MS model, and the real scorecard — see `docs/INTERFACE_AND_PRESENTATION.md`.
* **Notebook 08 `08_results_report_REAL`:** rebuilds a design scorecard (Table 1) and Figures 8/10/11 with **real values only**; MQ-specific cells read **PENDING** until real sessions exist, then `python scripts/make_mq_report.py` fills them. Any scorecard with numbers like "92.6 % accuracy / +43.6 points" that was not produced by this code is a placeholder and must not be presented as a result.

## 2. What was learned that shapes the MQ study
1. **Batch confounding can fully fake a result** (S-OH): classes must be interleaved within every day/device; record a reference exposure every day.
2. **Report within-batch metrics and baselines** (majority, age/sex, time-only, environment-only) next to every headline number.
3. **BME280 is necessary but not sufficient**: it cannot predict a new week's baseline (median leave-week-out R² ≈ 0.06); irreversible drift needs reference exposures (notebook 03).
4. **Acquisition regimes matter** (breast): train/validate across every condition you will deploy in, and report batch-held-out performance.
5. **Calibration of the measurement axis is a QC gate** (a 0.2 amu shift collapses the breast model to chance).

## 3. Architecture

```mermaid
flowchart LR
  A[7×MQ raw ADC + BME280] --> B[QC gates]
  B --> C[Rs, r t = ln Rs0/Rs, Savitzky–Golay]
  C --> D[Transient features + fingerprint]
  D --> E[Environment compensation<br/>fit on blank/reference sessions]
  E --> F[Causal reference-gas drift correction]
  F --> G[Impute · scale · in-fold select]
  G --> H[Logistic / ExtraTrees / HGB]
  H --> I[Probability + abstain band + QC verdict]
  R[(label-free blank & reference sessions)] -.-> E & F
  M[DriftMonitor EWMA/CUSUM/PSI] -.-> B
```
Details and equations: notebooks 02–04.

## 4. Repository layout
```
configs/        default.yaml (external experiments) · mq_array.yaml (hardware, QC, training) · mq_record_schema.json
src/scent_of_cancer/
  validation.py   leakage-aware CV, within-stratum AUC, bootstrap, permutation, sample-size
  modeling.py     model zoo, search spaces, nested-CV engine
  external/       soh.py · breast.py · breast_training.py          (EXTERNAL datasets)
  mq/             hardware · features · environment · drift · qc · collection · pipeline · inference · benchmark · synthetic (tests only)
app/            streamlit_app.py (interface)
notebooks/      00 upstream data prep (yours, unmodified) · 01–08 (executed, with outputs)
scripts/        train_breast.py · train_mq.py · predict.py · collect_data.py · benchmark_latency.py · setup_data.py
tests/          ~31 tests incl. leakage canary, drift/env/QC, collection, guards
models/         breast_ms_benign_vs_malignant/ (external research reference)   [no MQ model — by design]
reports/        figures/ · metrics/ (json/csv of every reported number)
docs/           dataset documentation · model cards · validation & collection protocols · hardware · licensing
firmware/       reference logger sketch (UNTESTED on hardware)
tools/          notebook sources (nb01.py … nb07.py) · `make notebooks`
```

## 5. Quick start
```bash
pip install -r requirements.txt && pip install -e .
python scripts/setup_data.py prepared_data.zip      # unpack + verify checksums (data are not redistributed)
pytest -q                                           # 24 tests
python scripts/train_breast.py --stage nested       # then --stage temporal, --stage final   (~2 min total)
make notebooks                                      # regenerates notebooks 01–07 with outputs
```
Train the MQ model once real data exist (see `docs/DATA_COLLECTION_PROTOCOL.md`):
```bash
python scripts/collect_data.py --port /dev/ttyUSB0 --participant P0001 --session S0001 --device DEV01 --array ARR01 --calibration CAL01 --warmup-min 30
python scripts/train_mq.py --pilot        # small n → output stamped PILOT_NON_INFERENTIAL
python scripts/train_mq.py                # ≥140/class → VALIDATED_CANDIDATE (still not clinical)
python scripts/predict.py data/mq_sensor/raw/S0001.csv
```

## 6. Notebooks
| # | Topic | Highlights |
|---|---|---|
| 00 | Upstream data preparation (provided) | provenance |
| 01 | Dataset exploration & scientific audit | S-OH batch/age/sex confounding, shortcut audit, within-week AUC; breast regime shift |
| 02 | Preprocessing & feature engineering | MQ physics (Rs, ln ratio, AH), transient features, SG-filter error vs ground truth, S-OH drift-robust representations |
| 03 | Environment compensation & drift | real S-OH drift, EWMA/CUSUM calibration, BME280 cannot explain drift, component correction, MQ code checks on synthetic data |
| 04 | Model architecture experiments | 9 model families, replicate leakage demo, ablations |
| 05 | Training, HPO, validation | nested CV, regime split, age control, permutation canary, temporal & cross-regime tests, 90 % target assessment |
| 06 | Explainability, evaluation, robustness | SHAP + stability, calibration, perturbation tests, S-OH XAI audit |
| 07 | Inference & deployment | QC/abstention, latency benchmarks, deployment checklist |
| 08 | **Real results report** | scorecard + Fig 8/10/11 with real values; MQ panels PENDING until data |

## 7. What is still required (cannot be fabricated)
Real, ethically approved MQ+BME280 sessions: ≥ 140 cases + ≥ 140 controls (±5 % CI at 90 % sens/spec), interleaved across days/devices/operators, daily reference and blank sessions, full covariates, ≥ 2 physical arrays, and a locked independent test set. Full list: `docs/DATA_COLLECTION_PROTOCOL.md`; validation rules: `docs/VALIDATION_PROTOCOL.md`.

## 8. Limitations
External results are different sensor technologies and cannot be transferred to MQ sensors; the breast signal is unexplained across regimes and unreplicated; S-OH is summary-level; the firmware is untested; heater cycling for MQ-7/9 is not supported; all latency values come from a 1-vCPU sandbox.

## 9. Licence and data
Code: MIT (`LICENSE`). Data/models: see `docs/LICENSING.md` — confirm source terms before redistribution. Model cards: `docs/MODEL_CARD_*.md`.
