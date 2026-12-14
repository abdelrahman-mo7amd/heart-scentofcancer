import numpy as np
from scent_of_cancer.mq.hardware import absolute_humidity_gm3, raw_to_rs, voltage_to_rs
from scent_of_cancer.mq.features import extract_session_features
from scent_of_cancer.mq.synthetic import synthetic_session


def test_divider_roundtrip(hw):
    rs_true = 25_000.0
    v = hw.vcc * hw.rl_ohm["MQ2"] / (rs_true + hw.rl_ohm["MQ2"])
    counts = round(v / hw.vref * hw.adc_max)
    assert abs(raw_to_rs(np.array([counts]), "MQ2", hw)[0] - rs_true) / rs_true < 5e-3


def test_absolute_humidity_reference_value():
    # 20 C, 50 % RH  ->  ~8.65 g/m3 (psychrometric tables)
    assert abs(float(absolute_humidity_gm3(20.0, 50.0)) - 8.65) < 0.15


def test_features_recover_known_response(hw, fcfg):
    rng = np.random.default_rng(3)
    df = synthetic_session(hw, rng, 0, 0.0, noise=0.002, humidity_gain=0.0, temperature_gain=0.0)   # isolate the analyte response
    f = extract_session_features(df, hw, fcfg)
    for s in fcfg.sensors:
        assert f[f"{s}__r_max"] > 0 and f[f"{s}__snr"] > 5
        assert 0 < f[f"{s}__t_peak"] <= 90
        assert f[f"{s}__rec_frac"] > 0.2
    fp = np.array([f[f"{s}__fingerprint"] for s in fcfg.sensors])
    assert abs(np.abs(fp).sum() - 1) < 1e-9
    assert f["ENV__dAH"] > 0     # breath adds water vapour


def test_session_without_exposure_raises(hw, fcfg):
    import pytest
    df = synthetic_session(hw, np.random.default_rng(0))
    with pytest.raises(ValueError):
        extract_session_features(df[df.phase != "exposure"], hw, fcfg)
