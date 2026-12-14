import numpy as np
import pandas as pd

from conftest import make_cohort
from scent_of_cancer.mq import report as R


def test_report_functions_run_and_fusion_beats_single_on_planted_effect(hw, fcfg):
    """SYNTHETIC data, software check only: with a planted multi-sensor effect, fusion >= best single sensor."""
    _, tab = make_cohort(hw, fcfg, n_per_class=40, effect=0.25, seed=11)
    fus = R.per_sensor_vs_fused(tab)
    assert {"Fused (7 sensors)", "BME280", "MQ2"} <= set(fus.feature_set)
    assert fus.loc[fus.feature_set.str.startswith("Fused"), "accuracy_mean"].iloc[0] >= fus[~fus.feature_set.str.startswith(("Fused", "BME"))].accuracy_mean.max() - 0.02
    imp = R.sensor_importance(tab, n_perm=3)
    assert "BME280" in imp.index and (abs(imp.sum() - 100) < 1e-6 or imp.sum() == 0)
    d = R.drift_stability(tab, n_blocks=4)
    assert set(d.variant) == {"Without compensation", "With drift compensation"} and (d.block >= 1).all()
    assert np.isfinite(R.recovery_time_s(tab))


def test_label_independent_data_gives_chance_accuracy(hw, fcfg):
    _, tab = make_cohort(hw, fcfg, n_per_class=40, effect=0.0, seed=12)
    fus = R.per_sensor_vs_fused(tab)
    assert fus.accuracy_mean.max() < 0.68          # nothing to find -> nothing found


def test_scorecard_marks_missing_mq_as_pending_never_invents():
    sc = R.build_scorecard(None, {"accuracy": 0.798, "sensitivity": 0.779, "specificity": 0.807}, {"compute_median_ms": 35.0}, None)
    assert (sc[sc.Criterion.isin(["Accuracy", "Sensitivity", "Specificity", "Recovery time (s, to 50 % of peak)", "Materials cost ($)"])]["Measured (MQ array)"] == "PENDING").all()
    assert sc.loc[sc.Criterion == "Accuracy", "Status"].iloc[0].startswith("PENDING")
