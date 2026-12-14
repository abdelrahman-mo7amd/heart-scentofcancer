import numpy as np
from scent_of_cancer.validation import (binary_metrics, hanley_mcneil_se, n_for_auc_ci, n_for_proportion,
                                        wilson_ci, within_stratum_auc, within_stratum_permutation_null)


def test_batch_only_score_gives_half():
    rng = np.random.default_rng(0)
    strata = np.repeat(np.arange(6), 50)
    y = (rng.random(300) < np.where(strata >= 3, 0.8, 0.1)).astype(int)   # label confounded with batch
    score = strata.astype(float)                                           # shortcut: batch id only
    auc, pairs = within_stratum_auc(y, score, strata)
    assert abs(auc - 0.5) < 1e-9 and pairs > 0


def test_perfect_within_batch():
    y = np.array([1, 0, 1, 0]); s = np.array([.9, .1, .8, .2]); b = np.array([0, 0, 1, 1])
    assert within_stratum_auc(y, s, b)[0] == 1.0


def test_null_distribution_centered():
    rng = np.random.default_rng(1)
    b = np.repeat(np.arange(4), 40); y = rng.integers(0, 2, 160); s = rng.random(160)
    null = within_stratum_permutation_null(y, s, b, 200)
    assert abs(null.mean() - 0.5) < 0.03


def test_sample_size_helpers():
    assert n_for_proportion(0.9, 0.05) == 139
    n_pos, n_neg = n_for_auc_ci(0.9, 0.05)
    assert 1.96 * hanley_mcneil_se(0.9, n_pos, n_neg) <= 0.05 < 1.96 * hanley_mcneil_se(0.9, n_pos - 1, n_neg - 1) + 1e-9


def test_metrics_and_wilson():
    y = np.array([0, 0, 0, 1]); p = np.array([.1, .2, .3, .9])
    m = binary_metrics(y, p)
    assert m["accuracy"] == 1.0 and m["majority_baseline_accuracy"] == 0.75
    lo, hi = wilson_ci(9, 10)
    assert 0.55 < lo < 0.9 < hi <= 1.0
