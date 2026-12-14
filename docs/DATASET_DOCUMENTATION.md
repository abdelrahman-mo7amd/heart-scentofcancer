# Dataset documentation and provenance

Prepared tables come from the user-supplied archive via the upstream notebook `notebooks/00_upstream_data_preparation.ipynb` (unmodified). Integrity: `data/external/CHECKSUMS.sha256` (SHA-256 of every prepared file; verified in notebook 01). **Source licences/terms of use must be confirmed by the project owner before any redistribution**; raw data are therefore git-ignored.

| Prepared file | Rows × cols | Platform | Label / unit of independence | Used here for |
|---|---|---|---|---|
| `soh_patient_level_features.csv` | 1234 × 224 | 17-channel MOS e-nose (`enose_R1..R17`) + BME280 + 3 auxiliary gas modules; engineered per-recording summaries | `Diagnosis_Code` (9 groups, C34 = lung cancer); one row = one patient | audit, drift/environment methodology, **negative result** |
| `soh_exposure_phase_features.csv` | 1234 × 104 | same cohort, phase summaries | same | not used (duplicate representation) |
| `soh_metadata.csv` | 1234 × 9 | metadata | — | joined (age, sex, site, week, datetime) |
| `breast_breath_replicates.csv` | 476 × 1513 | breath mass spectra, 1500 m/z bins (20.0–319.8, step 0.2) | Benign/Malignant breast lesion; **group by `Patient_ID`** (2 replicates each) | replicate-level experiments |
| `breast_breath_patient_median.csv` | 238 × 1504 | median of replicates | same; one row = one patient | **model training/evaluation** |
| `breast_clinical_metadata.csv` | 238 × 17 | clinical | age, BMI, test date, … | confounder analysis only (never a predictor) |
| `clinical_breathomics_obstructive_disease.csv` | 121 × 191 | GC-MS peak tables | asthma/bronchiectasis/COPD, **no cancer, no controls** | audit only |
| `ibd_hc_breath_vocs_sheet_1.csv` | 236 × 73 | VOC concentrations | IBD vs HC | audit only |
| `dss_een_hc_breath_vocs_sheet_{1,2}.csv` | 41/43 × 35 | VOC concentrations | HC/DSS/EEN | audit only |
| `gastric_cancer_supplementary_document_extracted.txt` | text | PTR-TOF-MS summary tables (26 cancer / 17 control) | document, **not a patient matrix** | context only |
| `our_prototype_sensor_schema.json` → `configs/mq_record_schema.json` | — | **our** MQ+BME280 record schema | — | data-collection contract |

## Hard rules enforced in code
1. `enose_R1..R17` are never renamed or mapped to MQ sensors. No cross-platform pooling (MOS e-nose ↔ MS ↔ GC-MS).
2. S-OH `enose_temperature_*` (≡ 10000) and `enose_humidity_*` (≡ 44) are placeholders → excluded.
3. S-OH `PatientSensorData.xlsx` is a *derived* view of the same cohort; counted once.
4. Replicates share a patient: all splits are by `Patient_ID`.
5. IDs, filenames, dates, site/week and diagnosis-derived metadata are never classifier inputs (dates/weeks are used only as strata/audit variables).
6. Structural missingness (clinical breathomics) means "not in panel", not zero.

## Findings that constrain use (details in notebooks 01, 03, 05)
* **S-OH:** C34 prevalence 8.1 % (majority accuracy 91.9 %); diagnosis strongly confounded with recording week (week 11 is 100 % C34), age (C34 mean 66.7 y) and sex. Recording time alone: naive AUC 0.89. Batch-controlled (within-week, leave-one-week-out) AUC of e-nose features ≈ 0.45–0.60 versus 0.82–0.83 for age + sex.
* **Breast MS:** malignant patients ~12 years older (age AUC 0.81). Acquisition regime changes mid-study (from Aug 2022 fewer populated bins); separability is AUC ≈ 0.60 in Mar–Jun 2022 and ≈ 1.00 in Jul–Nov 2022 under identical leakage-free CV. Unexplained; needs the original acquisition log.
