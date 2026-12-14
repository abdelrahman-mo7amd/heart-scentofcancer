import numpy as np
import pandas as pd

from conftest import make_cohort
from scent_of_cancer.mq.drift import DriftMonitor, ReferenceDriftCorrector, cusum, ewma_chart, first_alarm, population_stability_index, ks_drift
from scent_of_cancer.mq.environment import EnvironmentalCompensator
from scent_of_cancer.mq.qc import check_raw_session
from scent_of_cancer.mq.synthetic import synthetic_session


def test_environment_compensation_reduces_humidity_dependence(hw, fcfg):
    rng = np.random.default_rng(0)
    # humidity-only variation, no analyte effect -> compensated features must decorrelate from AH
    frames = [synthetic_session(hw, rng, 0, 0.0, participant=f"R{i}", session_id=f"R{i}", sensitivity_scale=0.0) for i in range(60)]
    from scent_of_cancer.mq.features import extract_session_features
    tab = pd.DataFrame([extract_session_features(f, hw, fcfg) for f in frames])
    tab["meta__is_reference"] = 1
    comp = EnvironmentalCompensator(min_reference=12).fit(tab, None)
    out = comp.transform(tab)
    col = "MQ135__ln_Rs0"
    before = abs(np.corrcoef(tab["ENV__AH_exp"], tab["MQ135__r_end"])[0, 1])
    after = abs(np.corrcoef(tab["ENV__AH_exp"], out["MQ135__r_end"])[0, 1])
    assert after < before * 0.5 and not any(c.startswith("ENV__") for c in out.columns)


def test_cusum_ewma_detect_step_and_ignore_stationary():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 100); x[60:] += 2.5
    assert 60 <= first_alarm(cusum(x)) <= 70 and first_alarm(ewma_chart(x)) is not None
    stat = rng.normal(0, 1, 100)
    assert first_alarm(cusum(stat)) is None


def test_psi_ks():
    rng = np.random.default_rng(0); a = rng.normal(0, 1, 2000)
    assert population_stability_index(a, rng.normal(0, 1, 2000)) < 0.05
    assert population_stability_index(a, rng.normal(1.5, 1, 2000)) > 0.25
    assert ks_drift(a, rng.normal(1.5, 1, 2000))[1] < 1e-6


def test_drift_monitor_flags_after_learning():
    rng = np.random.default_rng(1); mon = DriftMonitor(n0=15, cusum_h=8)
    status = None
    for i in range(45):
        v = rng.normal(0, 0.1) + (0.8 if i > 25 else 0)
        status = mon.update({"MQ3__ln_Rs0": v})["MQ3__ln_Rs0"]["status"]
    assert status == "DRIFT"


def test_reference_drift_corrector_removes_baseline_walk():
    n = 40
    t = np.arange(n) * 12.0
    walk = 0.002 * t                                        # injected baseline drift in ln Rs0
    rows = pd.DataFrame({"MQ2__ln_Rs0": 8.0 + walk, "MQ2__r_max": 0.1 * np.exp(-0.001 * t),
                         "meta__t_hours": t, "meta__device_id": "D1", "meta__is_reference": 1})
    corr = ReferenceDriftCorrector(n_init=3, halflife_hours=24).fit(rows)
    out = corr.transform(rows)
    assert out["MQ2__ln_Rs0"].iloc[-1] - out["MQ2__ln_Rs0"].iloc[5] < 0.3 * (rows["MQ2__ln_Rs0"].iloc[-1] - rows["MQ2__ln_Rs0"].iloc[5])
    # causality: first rows (fewer than n_init past references) are untouched
    assert out["MQ2__ln_Rs0"].iloc[0] == rows["MQ2__ln_Rs0"].iloc[0]


def test_qc_flags_saturation_and_short_baseline(hw, qccfg):
    rng = np.random.default_rng(0)
    df = synthetic_session(hw, rng)
    assert check_raw_session(df, hw, qccfg).passed
    sat = df.copy(); sat["raw_MQ3"] = hw.adc_max
    r = check_raw_session(sat, hw, qccfg)
    assert not r.passed and any("MQ3" in m for m in r.failures)
    short = df[~((df.phase == "baseline") & (df.elapsed_seconds > 30))]
    short = short.assign(elapsed_seconds=np.arange(len(short)) * 1.0)
    assert not check_raw_session(short, hw, qccfg).passed
