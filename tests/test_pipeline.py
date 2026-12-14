import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from conftest import make_cohort
from scent_of_cancer.config import load_config
from scent_of_cancer.mq.inference import MQPredictor, ModelNotAvailableError
from scent_of_cancer.mq.pipeline import InsufficientDataError, MQClassifier, confounding_report, load_session_table, train_mq
from scent_of_cancer.modeling import nested_cv
from scent_of_cancer.validation import repeated_cv_oof


def _xy(tab):
    s = tab[(tab.meta__is_reference == 0)].reset_index(drop=True)
    refs = tab[tab.meta__is_reference == 1].reset_index(drop=True)
    cols = [c for c in s.columns if "__" in c]
    return s[cols], s["y"].astype(int).to_numpy(), s["meta__participant"].to_numpy(), refs[cols]


def test_leakage_canary_label_independent_of_signal(hw, fcfg):
    """Label is unrelated to the signal => grouped-CV AUC must hover around 0.5."""
    _, tab = make_cohort(hw, fcfg, n_per_class=30, effect=0.0, seed=1)
    X, y, g, refs = _xy(tab)
    fp = lambda Xtr, ytr, Xte, tr: MQClassifier("logreg", {"C": 0.05}, "reference", True, refs).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    aucs = [roc_auc_score(y, o) for o in repeated_cv_oof(fp, X, y, g, 5, 3)]
    assert 0.3 < np.mean(aucs) < 0.7, aucs


def test_pipeline_finds_planted_effect(hw, fcfg):
    """Software sanity only: a planted synthetic effect must be recoverable."""
    _, tab = make_cohort(hw, fcfg, n_per_class=30, effect=1.5, seed=2)
    X, y, g, refs = _xy(tab)
    fp = lambda Xtr, ytr, Xte, tr: MQClassifier("logreg", {"C": 0.05}, "reference", True, refs).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    assert np.mean([roc_auc_score(y, o) for o in repeated_cv_oof(fp, X, y, g, 5, 2)]) > 0.8


def test_confounding_report_flags_batch_label_confound(hw, fcfg):
    _, tab = make_cohort(hw, fcfg, n_per_class=30, effect=0.0, seed=3, balanced_days=False)
    rep = confounding_report(tab)
    assert bool(rep.loc[rep.batch_variable == "meta__date", "confounded"].iloc[0])
    _, ok = make_cohort(hw, fcfg, n_per_class=30, effect=0.0, seed=3, balanced_days=True)
    rep2 = confounding_report(ok)
    assert not bool(rep2.loc[rep2.batch_variable == "meta__date", "confounded"].iloc[0])


def test_training_refuses_without_data(tmp_path, hw, fcfg, qccfg):
    with pytest.raises(InsufficientDataError):
        load_session_table(tmp_path / "raw", tmp_path / "s.csv", tmp_path / "p.csv", hw, fcfg, qccfg)


def test_training_guards_small_n_and_pilot_stamp(hw, fcfg, tmp_path):
    cfg = load_config("mq_array"); cfg["training"].update(n_trials=2, outer_repeats=1, families=["logreg"])
    _, small = make_cohort(hw, fcfg, n_per_class=5, effect=1.0, seed=4)
    with pytest.raises(InsufficientDataError):
        train_mq(small, cfg, tmp_path)
    _, pilot = make_cohort(hw, fcfg, n_per_class=14, effect=1.0, seed=5)
    with pytest.raises(InsufficientDataError):           # below inferential threshold without --pilot
        train_mq(pilot, cfg, tmp_path)
    res = train_mq(pilot, cfg, tmp_path, pilot=True, quick=True)
    assert res.status == "PILOT_NON_INFERENTIAL" and res.model_path.exists()


def test_predictor_end_to_end_and_qc_rejection(hw, fcfg, tmp_path):
    cfg = load_config("mq_array"); cfg["training"].update(n_trials=2, outer_repeats=1, families=["logreg"])
    frames, tab = make_cohort(hw, fcfg, n_per_class=14, effect=1.0, seed=6)
    res = train_mq(tab, cfg, tmp_path, pilot=True, quick=True)
    pred = MQPredictor.load(res.model_path)
    out = pred.predict_session(frames[0])
    assert out.status in ("OK", "UNCERTAIN") and 0 <= out.probability <= 1 and "RESEARCH USE ONLY" in out.disclaimer
    bad = frames[0].copy(); bad["raw_MQ5"] = hw.adc_max
    assert pred.predict_session(bad).status == "QC_REJECTED"
    with pytest.raises(ModelNotAvailableError):
        MQPredictor.load(tmp_path / "nope.joblib")
