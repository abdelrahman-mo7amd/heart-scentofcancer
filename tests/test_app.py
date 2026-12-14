import numpy as np
import pytest

from scent_of_cancer import app_support as A


@pytest.fixture(scope="module")
def pred():
    return A.load_sandbox(rebuild=True)


def test_presets_are_computed_not_hardcoded(pred):
    """Presets only set simulator inputs; outputs must follow the signal (SYNTHETIC software check)."""
    med = lambda name: np.median([A.explain_session(A.simulate_profile(A.PRESETS[name], s), pred)["probability"] for s in range(12)])
    assert med("Control-like (simulated healthy profile)") < 0.15
    assert med("Cancer-like (simulated lung-cancer profile)") > 0.85
    # weakening the simulated effect must move the score (proves no fixed override)
    weak = np.median([A.explain_session(A.simulate_profile(A.PRESETS["Cancer-like (simulated lung-cancer profile)"], s, effect_scale=0.0), pred)["probability"] for s in range(12)])
    assert weak < med("Cancer-like (simulated lung-cancer profile)") - 0.2


def test_sensor_fault_is_rejected_by_qc(pred):
    out = A.explain_session(A.simulate_profile(A.PRESETS["Sensor fault (MQ5 at ADC rail) -> QC reject"], 0), pred)
    assert out["status"] == "QC_REJECTED" and out["probability"] is None


def test_verdict_wording_never_claims_diagnosis():
    for st, p in (("OK", 0.99), ("OK", 0.01), ("UNCERTAIN", 0.5), ("QC_REJECTED", None)):
        txt = A.verdict_text(st, p, None)[1].lower()
        assert "you have cancer" not in txt and "cancer-free" not in txt.replace("not mean 'cancer-free'", "")


def test_streamlit_app_runs_in_every_mode():
    at_mod = pytest.importorskip("streamlit.testing.v1")
    from scent_of_cancer.config import PROJECT_ROOT
    at = at_mod.AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=240).run()
    assert not at.exception
    assert any("SIMULATION" in m.value for m in at.markdown)          # banner cannot be missing in mode 1
    for mode in at.sidebar.radio[0].options:
        at.sidebar.radio[0].set_value(mode).run()
        assert not at.exception, mode
