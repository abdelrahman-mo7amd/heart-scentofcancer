from nbkit import build
C = []
a = lambda k, t: C.append((k, t))
a("md", r"""
# 07 · Final inference pipeline and deployment preparation

**Notebook 7 of 7.** What ships, what does not, and what the latency really is.

## 1. What is deployable today — and what is not
| Component | Status |
|---|---|
| `MQPredictor` (QC → features → compensation → drift correction → classifier → abstain band) | **Implemented and unit-tested** on synthetic signals |
| MQ trained model | **Does not exist** — needs real participants (`scripts/train_mq.py`) |
| Serial data-collection interface, schema validation, firmware reference | Implemented (firmware **untested on hardware**) |
| Breast breath-MS model | Saved, **external modality, research reference only, heterogeneous performance (see model card)** |
| S-OH lung model | Deliberately **not saved** (fails controlled validation) |

## 2. The "≈ 9 seconds" requirement: three different clocks
1. **Compute latency** (features → probability), measured below.
2. **Acquisition time** — set by the sensor physics and protocol (`configs/mq_array.yaml`): baseline 90 s + exposure 90 s + recovery 120 s = **300 s**, preceded by heater warm-up (QC demands ≥ 10 min; MQ datasheets recommend far longer for a fresh sensor).
3. **Time-to-result after exposure ends**: with recovery features switched off this is ≈ 90 s of breath exposure plus compute.

MQ sensors have first-order response times of tens of seconds; a full breath→answer cycle of 9 s is **not physically supported by the sensor kinetics** unless a much shorter exposure/early-slope feature set is validated on real data. The ≤ 9 s budget is therefore applied to **post-acquisition compute**, which is what software can control.

## 3. Real latency #1 — the saved breast model (real model, real spectra)
""")
a("code", r"""
import time, joblib
from scent_of_cancer.external.breast import load_breast
B = load_breast()
t0 = time.perf_counter(); bundle = joblib.load(MODELS_DIR / "breast_ms_benign_vs_malignant" / "model.joblib"); load_s = time.perf_counter() - t0
model = bundle["model"]; rows = B.X.iloc[:1]
model.predict_proba(rows)                                   # warm-up call
lat = []
for i in range(300):
    r = B.X.iloc[[i % len(B.X)]]; t = time.perf_counter(); model.predict_proba(r); lat.append((time.perf_counter() - t) * 1e3)
print(f"model load: {load_s*1e3:.0f} ms (once) | single-patient predict: median {np.median(lat):.1f} ms, p95 {np.quantile(lat,.95):.1f} ms, max {np.max(lat):.1f} ms")
""")
a("md", "## 4. Real latency #2 — the MQ compute path (timing placeholder on SYNTHETIC data)\nA throw-away pilot model is trained on synthetic sessions only so the *shape and cost* of the pipeline are right (`mq.benchmark`). Its predictions mean nothing; only the timings do.")
a("code", r"""
import tempfile, json
from pathlib import Path
from scent_of_cancer.mq.benchmark import build_timing_placeholder, benchmark_predictor
from scent_of_cancer.mq.inference import MQPredictor
tmp = Path(tempfile.mkdtemp())
res, frames, hw = build_timing_placeholder(tmp)
pred = MQPredictor.load(res.model_path)
pred.predict_session(frames[0])                             # warm-up
bench = benchmark_predictor(pred, frames, n=150)
st = pd.DataFrame(bench["stages"]).T; st.loc["END-TO-END"] = bench["end_to_end"]; display(st.round(2))
budget_ms = load_config("mq_array")["inference"]["latency_budget_s"] * 1e3
print(f"worst observed end-to-end compute: {bench['end_to_end']['max_ms']:.1f} ms  vs budget {budget_ms:.0f} ms  ->  {budget_ms/bench['end_to_end']['max_ms']:.0f}x headroom on this machine")
save_json({"timing_placeholder_on_synthetic": bench, "breast_real_model_predict_ms": {"median": float(np.median(lat)), "p95": float(np.quantile(lat, .95))}, "machine_note": "1 vCPU sandbox; re-measure on target hardware"}, METRICS_DIR / "latency_benchmark.json")
""")
a("md", r"""
End-to-end compute is ≈ 35 ms median (worst observed ≈ 140 ms, a single-vCPU sandbox), i.e. > 60× inside the 9 s budget; it would remain inside it even if a Raspberry-Pi-class target were 20–50× slower — **to be verified on that device** with `python scripts/benchmark_latency.py`. The largest share is the 'model' stage (≈ 23 ms), which includes the pandas-based environment compensation, drift correction and imputation/scaling around the classifier; feature extraction is ≈ 8 ms and QC ≈ 2 ms.

## 5. What the inference engine does for every session
* **QC before prediction:** missing columns/NaN, warm-up too short, short phases, sampling gaps, ADC saturation, BME280 missing/out-of-range, no usable response (SNR). A failing session returns `QC_REJECTED` with reasons — never a probability.
* **Abstention:** probabilities inside `[0.35, 0.65]` return `UNCERTAIN`.
* **Provenance and disclaimer:** every result carries the model status (`PILOT_NON_INFERENTIAL` vs `VALIDATED_CANDIDATE`) and the research-use-only disclaimer.
""")
a("code", r"""
from scent_of_cancer.mq.inference import MQPredictor, ModelNotAvailableError
ok = pred.predict_session(frames[0]); print("normal session   ->", ok.status, "| model status:", ok.model_status, "|", ok.disclaimer[:46], "...")
bad = frames[0].copy(); bad["raw_MQ5"] = hw.adc_max; r = pred.predict_session(bad); print("saturated MQ5    ->", r.status, r.qc_failures)
short = frames[1][~((frames[1].phase == "baseline") & (frames[1].elapsed_seconds > 30))]; short = short.assign(elapsed_seconds=np.arange(len(short)) * 1.0)
r = pred.predict_session(short); print("short baseline   ->", r.status, r.qc_failures)
try: MQPredictor.load(MODELS_DIR / "mq" / "mq_model.joblib")
except ModelNotAvailableError as e: print("no shipped MQ model ->", str(e)[:120], "...")
""")
a("md", r"""
## 6. Deployment checklist (once a real MQ model exists)
1. Fix hardware: sensor lot, load resistors measured, heater supply regulated, chamber sealed, BME280 **inside** the sample chamber; record all in `configs/mq_array.yaml`.
2. Collect data per `docs/DATA_COLLECTION_PROTOCOL.md` (classes interleaved within every day/device; blank + reference session every day; ≥ 140 participants per class for inferential claims).
3. `python scripts/train_mq.py` → read `mq_metrics.json`; if `confounded: true` the headline is the within-batch AUC.
4. Freeze: `models/mq/mq_model.joblib` + `mq_metrics.json` + config + data checksums → model card.
5. Run `DriftMonitor` on the daily reference session; **do not classify** when it reports `DRIFT` until re-calibrated.
6. Prospective, blinded, multi-device validation before any claim beyond "research prototype". Regulatory/ethics approval is separate and outside this repository.

## 7. Packaging
`Dockerfile` (CPU), `scripts/predict.py` (CLI), `requirements.txt`, `environment.yml`, `pyproject.toml` (`pip install -e .`). Models are `joblib` pickles: load only files you trust and pin the scikit-learn version recorded in `metadata.json`.

*End of the notebook series. See `README.md` for the project overview and `docs/` for model cards, protocols and licensing notes.*
""")
build("07_inference_deployment", C)
