# Hardware notes (MQ-2/3/5/7/8/9/135 + BME280)

Circuit model and equations: notebook 02 §A. Nominal datasheet targets (orientation only; **cross-sensitivity is large**):
MQ-2 LPG/propane/H₂/methane/alcohol/smoke · MQ-3 alcohol/benzene · MQ-5 LPG/natural gas · MQ-7 CO · MQ-8 H₂ · MQ-9 CO + combustibles · MQ-135 NH₃/NOx/alcohol/benzene/CO₂. None is selective for cancer-related VOCs; usefulness is an empirical question.

## Decisions and cautions
* **Raw ADC, not datasheet ppm.** The pipeline works from ln(Rs0/Rs) with a per-session baseline; do not use the vendor ppm formulas.
* **ADC:** 16-bit ADS1115 (or better) is strongly preferred over ESP32's internal ADC (non-linear, noisy). Keep V_out < full scale (gain 1 ⇒ 4.096 V); saturation is a QC failure.
* **Load resistors:** measure the trimmer on every module and enter it in `configs/mq_array.yaml`; changing it changes sensitivity.
* **Heater:** constant voltage supported. MQ-7 and MQ-9 datasheets prescribe heater-voltage cycling for CO selectivity; cycling is **not implemented** (it needs phase-locked sampling and would change feature definitions). Re-evaluate only with data.
* **Warm-up/burn-in:** new MQ sensors need long pre-heating (datasheets: ≥ 24 h) and every session needs minutes of warm-up. The QC gate enforces a minimum only.
* **Power/thermal:** MQ heaters draw ~150 mA each (≈ 1 A for seven) and warm the chamber; place the BME280 where it sees the *sample* air, away from heater convection, and record its response time.
* **Firmware:** `firmware/scent_of_cancer_logger` is a reference sketch **untested on hardware**.
