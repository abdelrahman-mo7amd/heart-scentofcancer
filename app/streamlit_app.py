"""Scent of Cancer — interactive interface.   Run:  streamlit run app/streamlit_app.py

Modes
  1  Presentation / simulation sandbox   (SIMULATED signals, always bannered)
  2  Enter sensor values (what-if)       (your numbers -> simulated waveform -> real pipeline code)
  3  Upload a real session CSV           (real MQ model if trained; otherwise QC + features only, no score)
  4  External breast-MS model            (real model + real spectra, different modality)
  5  Real results and scorecard
"""
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from scent_of_cancer import app_support as A
from scent_of_cancer.config import FIGURES_DIR, METRICS_DIR, MODELS_DIR
from scent_of_cancer.mq.hardware import SENSOR_NAMES, raw_to_rs
from scent_of_cancer.utils import load_json

st.set_page_config(page_title="Scent of Cancer", page_icon="🫁", layout="wide")
st.markdown("""<style>
.sim-banner{background:#fff3cd;border-left:8px solid #e0a800;padding:.7rem 1rem;border-radius:6px;font-weight:600;color:#664d03}
.ext-banner{background:#e7f1ff;border-left:8px solid #0d6efd;padding:.7rem 1rem;border-radius:6px;font-weight:600;color:#052c65}
.real-banner{background:#e8f5e9;border-left:8px solid #2e7d32;padding:.7rem 1rem;border-radius:6px;font-weight:600;color:#14401a}
.big{font-size:1.6rem;font-weight:700}
</style>""", unsafe_allow_html=True)
hw, fcfg, qccfg, cfg = A.hw_cfgs()


@st.cache_resource(show_spinner="Preparing the simulation sandbox model (one-off, ~5 s)…")
def sandbox(): return A.load_sandbox()
@st.cache_resource
def real_mq(): return A.load_real_mq()
@st.cache_resource(show_spinner="Loading breast-MS data and model…")
def breast():
    from scent_of_cancer.external.breast import load_breast
    b = joblib.load(MODELS_DIR / "breast_ms_benign_vs_malignant" / "model.joblib")
    oof = pd.read_csv(METRICS_DIR / "breast_oof.csv").groupby("index").proba.mean().sort_index().values
    return load_breast(), b, oof


def banner(kind, text): st.markdown(f'<div class="{kind}-banner">{text}</div>', unsafe_allow_html=True)


def response_curves(df, upto=None, ax=None):
    t = df.elapsed_seconds.values; b = (df.phase == "baseline").values
    ax = ax or plt.subplots(figsize=(8, 3.4))[1]
    for s in SENSOR_NAMES:
        rs = raw_to_rs(df[f"raw_{s}"].values, s, hw); rs0 = np.median(rs[b][-20:]); r = np.log(rs0 / rs)
        n = len(t) if upto is None else upto
        ax.plot(t[:n], r[:n], lw=1.2, label=s)
    ax.set_xlim(0, t[-1]); ax.axvspan(90, 180, color="orange", alpha=.08); ax.text(95, ax.get_ylim()[1] * .9, "breath exposure", fontsize=8)
    ax.set(xlabel="time (s)", ylabel="response ln(Rs0/Rs)"); ax.legend(ncol=7, fontsize=6, loc="upper left", frameon=False); return ax.figure


def show_result(df, pred, animate=False, source_note=""):
    if animate:
        ph = st.empty(); prog = st.progress(0, text="Recording…")
        for k in range(1, 31):
            fig = response_curves(df, upto=int(len(df) * k / 30)); ph.pyplot(fig); plt.close(fig); prog.progress(k / 30, text=f"Recording… {int(300*k/30)} s"); time.sleep(0.04)
        prog.empty()
    else:
        fig = response_curves(df); st.pyplot(fig); plt.close(fig)
    out = A.explain_session(df, pred)
    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.markdown("**Pipeline stages**")
        q = out["qc"]; st.write(("✅" if q.passed else "❌") + " 1. Raw quality control", "" if q.passed else "— " + "; ".join(q.failures))
        if out.get("features") is not None:
            q2 = out["qc_features"]; st.write(("✅" if q2.passed else "❌") + " 2. Feature extraction (7 sensors × ~20 features) + response check")
            st.write("✅ 3. Environmental compensation (BME280) → drift correction → classifier")
        st.caption("compute time (ms): " + ", ".join(f"{k} {v:.1f}" for k, v in out["timings_ms"].items()))
    with c2:
        fig = A.gauge_figure(out.get("probability")); st.pyplot(fig); plt.close(fig)
        lvl, txt = A.verdict_text(out["status"], out.get("probability"), out.get("label"))
        getattr(st, lvl)(txt)
    if out.get("features") is not None:
        with st.expander("Extracted features (key ones)"):
            f = out["features"]
            tab = pd.DataFrame({s: {k: f[f"{s}__{k}"] for k in ("r_max", "t_peak", "slope_init", "area", "rec_frac", "snr")} for s in SENSOR_NAMES}).T
            st.dataframe(tab.round(3)); st.caption("BME280 during breath: ΔT = %.1f °C, ΔAH = %.1f g/m³" % (f["ENV__dT"], f["ENV__dAH"]))
    if source_note: st.caption(source_note)
    return out


mode = st.sidebar.radio("Mode", ["1 · Presentation (simulation)", "2 · Enter sensor values (what-if)", "3 · Upload a real session CSV",
                                 "4 · External breast-MS model", "5 · Real results & scorecard"])
st.sidebar.markdown("---")
st.sidebar.caption("Research prototype. Not a medical device. No clinical claims.")
st.title("🫁 Scent of Cancer")

# ------------------------------------------------------------------ 1
if mode.startswith("1"):
    banner("sim", A.SIM_BANNER)
    st.write("")
    st.markdown("Choose a **simulated** person/situation. The simulator only sets physical inputs (breath chemistry strength, humidity, sensor ageing, faults); "
                "the answer is **computed** by the same QC → features → compensation → drift → classifier code used for real data.")
    c1, c2, c3, c4 = st.columns([2.2, 1, 1, 1])
    name = c1.selectbox("Scenario", list(A.PRESETS))
    scale = c2.slider("Effect strength ×", 0.0, 1.5, 1.0, 0.05, help="Scales the simulated cancer-related chemistry (1.0 = what the sandbox model was trained on).")
    noise = c3.slider("Sensor noise", 0.001, 0.03, 0.004, 0.001)
    if "seed" not in st.session_state: st.session_state.seed = 1
    if c4.button("🎲 New simulated person"): st.session_state.seed += 1
    preset = dict(A.PRESETS[name]); df = A.simulate_profile(preset, st.session_state.seed, noise, scale)
    if "FAILURE MODE" in name:
        st.warning("Deliberate failure-mode demo: humidity far outside the range the compensation was calibrated on can fake a high score. This is why real deployments need blank/humidified reference sessions.")
    if scale < 1.0 and preset.get("label") == 1: st.info("Effect strength < 1: the simulated disease signal is weaker than the model was trained on — scores move toward the uncertain zone.")
    go = st.button("▶ Run measurement", type="primary")
    show_result(df, sandbox(), animate=go, source_note=f"Simulated person #{st.session_state.seed}. Model = simulation sandbox (trained only on simulator output).")

# ------------------------------------------------------------------ 2
elif mode.startswith("2"):
    real = real_mq(); pred = real or sandbox()
    banner("real" if real else "sim", ("Using the REAL trained MQ model. " if real else "") + "Your numbers drive a SIMULATED waveform (first-order sensor kinetics); the pipeline code is real. " +
           ("" if real else "No real MQ model exists yet → the SIMULATION sandbox model scores it; the score is not meaningful for real people."))
    st.write("")
    st.markdown("**Type the plateau response of each sensor** during breath exposure, r = ln(Rs0/Rs) (0 = no change, positive = resistance fell, typical sensors 0.02–0.3).")
    cols = st.columns(7); defaults = [0.08, 0.06, 0.07, 0.05, 0.05, 0.06, 0.09]
    r = [cols[i].number_input(s, -0.3, 1.5, defaults[i], 0.01, key=f"r{s}") for i, s in enumerate(SENSOR_NAMES)]
    e1, e2, e3, e4, e5 = st.columns(5)
    T0 = e1.number_input("Chamber T before breath (°C)", 10.0, 40.0, 23.0, 0.5); RH0 = e2.number_input("RH before (%)", 5.0, 90.0, 45.0, 1.0)
    dT = e3.number_input("T rise from breath (°C)", 0.0, 15.0, 8.0, 0.5); dRH = e4.number_input("RH rise from breath (%)", 0.0, 60.0, 35.0, 1.0)
    noise = e5.number_input("Noise", 0.001, 0.05, 0.004, 0.001, format="%.3f")
    if st.button("▶ Score these values", type="primary"):
        df = A.session_from_values(r, T0, RH0, dT, dRH, noise); show_result(df, pred)
    st.caption("Tip: raise only MQ-3/MQ-135 and set RH rise to 0 to see what 'alcohol-like' input does; set RH rise high with zero responses to watch environmental compensation at work.")

# ------------------------------------------------------------------ 3
elif mode.startswith("3"):
    real = real_mq()
    banner("real" if real else "ext", "Real MQ model loaded — scoring REAL recordings (research use only)." if real else
           "No trained MQ model exists yet (none can before real participants are measured). You can still check a recording: QC, curves and features are shown, but NO score is produced.")
    st.write("")
    up = st.file_uploader("Session CSV (schema: configs/mq_record_schema.json; created by scripts/collect_data.py)", type="csv")
    if up:
        df = pd.read_csv(up, parse_dates=["timestamp_utc"])
        if real: show_result(df, real)
        else:
            q = A.check_raw_session(df, hw, qccfg); st.write("QC:", "✅ passed" if q.passed else "❌ " + "; ".join(q.failures)); [st.warning(w) for w in q.warnings]
            fig = response_curves(df); st.pyplot(fig); plt.close(fig)
            if q.passed:
                f = A.extract_session_features(df, hw, fcfg); st.dataframe(pd.DataFrame({s: {k: f[f"{s}__{k}"] for k in ("r_max", "t_peak", "slope_init", "area", "rec_frac", "snr")} for s in SENSOR_NAMES}).T.round(3))
            st.info("Score withheld: no model has been trained on real data.")

# ------------------------------------------------------------------ 4
elif mode.startswith("4"):
    banner("ext", "EXTERNAL breast-cancer breath mass-spectrometry data — real model, real spectra, but a different instrument and task (benign vs malignant breast lesion). Not the MQ array. Research reference only.")
    st.write("")
    B, bundle, oof = breast(); model = bundle["model"]; P = B.patients
    pid = st.selectbox("Patient (anonymised ID)", P.Patient_ID.tolist()); i = int(P.index[P.Patient_ID == pid][0])
    x = B.X.iloc[[i]].values.copy(); sd = B.X.values.std(0)
    s1, s2, s3 = st.columns(3)
    gain = s1.slider("Gain error σ (log)", 0.0, 0.8, 0.0, 0.05); add = s2.slider("Additive noise (× per-bin SD)", 0.0, 1.0, 0.0, 0.05); shift = s3.slider("m/z axis shift (bins of 0.2)", 0, 3, 0)
    rng = np.random.default_rng(0); xp = x * np.exp(rng.normal(0, gain)) if gain else x
    xp = np.maximum(0, xp + rng.normal(0, 1, xp.shape) * add * sd) if add else xp
    xp = np.roll(xp, shift, axis=1) if shift else xp
    p_in = float(model.predict_proba(pd.DataFrame(xp, columns=B.mz_cols))[:, 1][0]); thr = bundle["threshold"]
    c1, c2 = st.columns(2)
    with c1:
        fig = A.gauge_figure(p_in, band=(thr - 0.1, thr + 0.1), title="final model score (trained on all 238 patients: IN-SAMPLE)"); st.pyplot(fig); plt.close(fig)
    with c2:
        st.metric("Out-of-fold score (patient never seen by the model)", f"{oof[i]:.2f}")
        st.metric("Biopsy-based ground truth", P.Diagnosis.iloc[i]); st.caption(f"Decision threshold {thr:.2f}; test date {P.date.iloc[i].date()}. Early-2022 patients are essentially unpredictable (AUC≈0.6).")
    fig, ax = plt.subplots(figsize=(10, 2.6)); mz = np.array([float(c[3:]) for c in B.mz_cols]); ax.plot(mz, x[0], lw=.7, label="original"); ax.plot(mz, xp[0], lw=.7, alpha=.7, label="perturbed")
    ax.set(xlabel="m/z", ylabel="intensity", xlim=(20, 320)); ax.legend(frameon=False); st.pyplot(fig); plt.close(fig)
    st.caption("Try m/z shift = 1: a 0.2-amu calibration error collapses the model to chance (notebook 06).")

# ------------------------------------------------------------------ 5
else:
    banner("real", "REAL results only. Where MQ data are required and do not exist, the value is shown as PENDING.")
    sc = METRICS_DIR / "scorecard.json"
    if sc.exists():
        S = pd.DataFrame(load_json(sc)); st.dataframe(S, hide_index=True, use_container_width=True)
    else:
        st.info("Run notebook 08 (or `python scripts/make_mq_report.py`) to generate the scorecard.")
    for f in ("08_figure8_stability_REAL.png", "08_figure10_fusion_REAL.png", "08_figure11_importance_REAL.png"):
        if (FIGURES_DIR / f).exists(): st.image(str(FIGURES_DIR / f))
