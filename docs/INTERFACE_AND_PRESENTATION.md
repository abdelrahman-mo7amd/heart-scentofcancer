# Interface and presentation guide

```powershell
pip install streamlit
streamlit run app\streamlit_app.py
```
Opens at http://localhost:8501.

## Modes
| Mode | What it does | Is the score meaningful? |
|---|---|---|
| 1 Presentation (simulation) | Pick a *simulated* person/situation; the simulator generates 7-sensor + BME280 signals; the real pipeline (QC → features → compensation → drift → classifier) computes the score | **No** — shows the software works. Banner always visible. |
| 2 Enter sensor values | You type plateau responses r = ln(Rs0/Rs) per sensor and the chamber T/RH; a waveform is generated and scored | Only as a what-if; uses the real MQ model if one exists, else the sandbox |
| 3 Upload a real session CSV | QC + curves + features; **score only if a real MQ model exists** | Yes, once trained on real data |
| 4 External breast-MS model | Real model, real spectra; shows in-sample score, out-of-fold score and the biopsy label; sliders for gain/noise/m/z shift | Real, but different instrument and task |
| 5 Real results & scorecard | Table 1 and figures from notebook 08 | Real; MQ rows read PENDING until data exist |

## How the simulation presets work (and what they cannot do)
* The **scenario** only sets simulator inputs: chemistry strength (label/effect), humidity, sensor ageing, faults. The **score is computed** from the generated signal.
* *Healthy-looking result:* choose **Control-like**. *Cancer-like result:* choose **Cancer-like**. *Borderline / uncertain:* **Borderline**, or lower "Effect strength ×".
* *Cool failure demos for the audience:* **Sensor fault** (QC refuses to score), **Aged sensors** (score drops but stays high), **Humidity 2.5× beyond calibration** (a healthy profile can be scored as high — why blank sessions are mandatory), breast tab **m/z shift = 1** (model collapses to chance).
* There is deliberately **no hidden switch that forces a fixed answer regardless of input**, and the SIMULATION banner cannot be turned off in modes 1–2.

## Presenting honestly (important for a science fair / ISEF-style evaluation)
1. Say clearly: *"This screen is a simulation of the software; the real results are on the next slide."* Keep the yellow banner in view.
2. Put the **real** numbers on the results slide: external breast-MS nested CV ≈ 80 % accuracy / AUC 0.91; S-OH shortcut finding; MQ results **pending** until you collect data.
3. Never describe simulated outputs, the placeholder scorecard image (92.6 %, +43.6 pts, 14 s, 52 s, $36) or the sandbox model as measured results. Fabricated or misrepresented data is a disqualifying offence in science-fair rules and will not survive a judge's question ("where is the raw data?").
4. Your strongest honest story: *a rigorous framework that detected a hidden confound in a published-style dataset, a hardware pipeline ready for data, and a pre-registered plan to test the claim.*

## When real MQ data exist
`python scripts\train_mq.py` → `models\mq\mq_model.joblib`; the interface then automatically uses it in modes 2–3 (green "REAL model" banner) and `python scripts\make_mq_report.py` fills Table 1 / Figures 8, 10, 11 with real values.
