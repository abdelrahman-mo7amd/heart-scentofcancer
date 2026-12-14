"""Leakage-aware validation toolkit.

Design rules (see docs/VALIDATION_PROTOCOL.md):

1. The *unit of independence* is the participant. Replicates, repeated
   recordings and derived tables are always split by participant.
2. Anything fitted (imputer, scaler, feature selector, drift/environment
   compensator, threshold) is fitted on the training fold only.
3. Where a recording *batch* (week, day, device) is confounded with the label,
   headline accuracy is meaningless. We therefore also report **within-stratum
   AUC**, which only compares participants from the same batch, so any
   batch-only shortcut scores exactly 0.5.
4. Accuracy is always reported next to the majority-class baseline.
"""
from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import (
    LeaveOneGroupOut,
    StratifiedGroupKFold,
    StratifiedKFold,
)

FitPredict = Callable[[object, np.ndarray, object], np.ndarray]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def take(X, idx):
    """Positional row selection for DataFrame / ndarray."""
    return X.iloc[idx] if hasattr(X, "iloc") else X[idx]


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (centre - half, centre + half)


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    y = np.asarray(y)
    p = np.asarray(p)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def binary_metrics(y, proba, threshold: float = 0.5) -> dict[str, float]:
    """Comprehensive binary metrics (positive class = 1 = disease)."""
    y = np.asarray(y).astype(int)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) else float("nan")
    npv = tn / (tn + fn) if (tn + fn) else float("nan")
    out = {
        "n": int(len(y)),
        "n_pos": int(y.sum()),
        "prevalence": float(y.mean()),
        "majority_baseline_accuracy": float(max(y.mean(), 1 - y.mean())),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "ppv": float(ppv),
        "npv": float(npv),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }
    if len(np.unique(y)) == 2:
        out["roc_auc"] = float(roc_auc_score(y, proba))
        out["pr_auc"] = float(average_precision_score(y, proba))
        out["brier"] = float(brier_score_loss(y, np.clip(proba, 0, 1)))
        out["ece"] = expected_calibration_error(y, np.clip(proba, 0, 1))
    return out


def best_threshold(y, proba, criterion: str = "balanced_accuracy") -> float:
    """Pick a threshold on *training/inner* predictions only."""
    y = np.asarray(y)
    cand = np.unique(np.quantile(proba, np.linspace(0.02, 0.98, 97)))
    best_t, best_v = 0.5, -np.inf
    for t in cand:
        pred = (proba >= t).astype(int)
        if criterion == "balanced_accuracy":
            v = balanced_accuracy_score(y, pred)
        elif criterion == "mcc":
            v = matthews_corrcoef(y, pred)
        elif criterion == "youden":
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
            v = tp / max(tp + fn, 1) + tn / max(tn + fp, 1) - 1
        else:
            raise ValueError(criterion)
        if v > best_v:
            best_t, best_v = float(t), v
    return best_t


# --------------------------------------------------------------------------- #
# within-stratum (batch-controlled) AUC
# --------------------------------------------------------------------------- #
def within_stratum_auc(y, score, strata) -> tuple[float, int]:
    """AUC computed only over (positive, negative) pairs from the same stratum.

    ``AUC_w = sum_s C_s / sum_s (n1_s * n0_s)`` where ``C_s`` counts concordant
    pairs (ties = 1/2) inside stratum ``s``. A score that depends only on the
    stratum (e.g. recording week) gets exactly 0.5. Strata lacking either class
    contribute no pairs (they carry no controlled information).
    """
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    strata = np.asarray(strata)
    conc, tot = 0.0, 0
    for s in np.unique(strata):
        m = strata == s
        pos, neg = score[m & (y == 1)], score[m & (y == 0)]
        if len(pos) == 0 or len(neg) == 0:
            continue
        d = pos[:, None] - neg[None, :]
        conc += float((d > 0).sum() + 0.5 * (d == 0).sum())
        tot += d.size
    return (conc / tot if tot else float("nan"), int(tot))


def per_stratum_table(y, score, strata, min_pos: int = 1, min_neg: int = 1) -> pd.DataFrame:
    rows = []
    y, score, strata = map(np.asarray, (y, score, strata))
    for s in pd.unique(strata):
        m = strata == s
        n1, n0 = int((y[m] == 1).sum()), int((y[m] == 0).sum())
        auc = np.nan
        if n1 >= min_pos and n0 >= min_neg:
            auc = roc_auc_score(y[m], score[m])
        rows.append({"stratum": s, "n_pos": n1, "n_neg": n0, "auc": auc, "pairs": n1 * n0})
    return pd.DataFrame(rows).sort_values("stratum").reset_index(drop=True)


def cluster_bootstrap(
    metric: Callable[..., float],
    arrays: Sequence[np.ndarray],
    groups: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Percentile bootstrap that resamples whole groups (e.g. patients)."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    arrays = [np.asarray(a) for a in arrays]
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    point = metric(*arrays)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        try:
            v = metric(*[a[idx] for a in arrays])
        except ValueError:
            continue
        if np.isfinite(v):
            vals.append(v)
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)


# --------------------------------------------------------------------------- #
# cross-validation drivers
# --------------------------------------------------------------------------- #
def repeated_cv_oof(
    fit_predict: Callable,
    X,
    y,
    groups=None,
    n_splits: int = 5,
    n_repeats: int = 3,
    seed: int = 0,
) -> np.ndarray:
    """Repeated stratified (group-aware) K-fold. Returns (n_repeats, n) OOF scores.

    ``fit_predict(Xtr, ytr, Xte, tr_idx)`` must fit on the training fold only
    and return positive-class probabilities for ``Xte``. If ``groups`` is given
    no group is ever split across train/test.
    """
    y = np.asarray(y)
    out = np.zeros((n_repeats, len(y)))
    for r in range(n_repeats):
        if groups is None:
            splitter = StratifiedKFold(n_splits, shuffle=True, random_state=seed + r)
            splits = splitter.split(np.zeros(len(y)), y)
        else:
            splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed + r)
            splits = splitter.split(np.zeros(len(y)), y, groups)
        for tr, te in splits:
            out[r, te] = fit_predict(take(X, tr), y[tr], take(X, te), tr)
    return out


def leave_one_group_out_oof(
    fit_predict: Callable,
    X,
    y,
    groups,
    min_pos_train: int = 3,
) -> np.ndarray:
    """Leave-one-batch-out out-of-fold scores (e.g. leave-one-week-out).

    Folds whose training set has too few positives (or a single class) receive
    a constant score of 0.5 and therefore contribute nothing to AUC.
    """
    y = np.asarray(y)
    oof = np.full(len(y), 0.5)
    for tr, te in LeaveOneGroupOut().split(np.zeros(len(y)), y, groups):
        if y[tr].sum() < min_pos_train or y[tr].sum() == len(tr):
            continue
        oof[te] = fit_predict(take(X, tr), y[tr], take(X, te), tr)
    return oof


def permutation_pvalue(observed: float, null: Iterable[float], greater: bool = True) -> float:
    null = np.asarray(list(null))
    k = (null >= observed).sum() if greater else (null <= observed).sum()
    return float((k + 1) / (len(null) + 1))


def within_stratum_permutation_null(
    y, score, strata, n_perm: int = 500, seed: int = 0
) -> np.ndarray:
    """Null distribution of within-stratum AUC: permute labels inside strata."""
    rng = np.random.default_rng(seed)
    y, score, strata = map(np.asarray, (y, score, strata))
    idx_by = [np.where(strata == s)[0] for s in np.unique(strata)]
    null = np.empty(n_perm)
    for b in range(n_perm):
        yp = y.copy()
        for idx in idx_by:
            yp[idx] = rng.permutation(y[idx])
        null[b] = within_stratum_auc(yp, score, strata)[0]
    return null


# --------------------------------------------------------------------------- #
# shortcut / confound audit
# --------------------------------------------------------------------------- #
def shortcut_audit(
    feature_sets: dict[str, pd.DataFrame],
    y,
    make_model: Callable,
    n_splits: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """Naive stratified-CV AUC / accuracy of *non-biological* feature sets.

    If recording time, environment or demographics alone reproduce the headline
    performance, the headline performance is not evidence of breath chemistry.
    """
    y = np.asarray(y)
    rows = []
    for name, X in feature_sets.items():
        oof = np.zeros(len(y))
        for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y):
            m = make_model()
            m.fit(X.iloc[tr], y[tr])
            oof[te] = m.predict_proba(X.iloc[te])[:, 1]
        rows.append(
            {
                "feature_set": name,
                "n_features": X.shape[1],
                "roc_auc": roc_auc_score(y, oof),
                "accuracy@0.5": accuracy_score(y, oof >= 0.5),
                "balanced_accuracy@0.5": balanced_accuracy_score(y, oof >= 0.5),
            }
        )
    return pd.DataFrame(rows)


def adversarial_domain_auc(X, domain, make_model: Callable, n_splits: int = 5, seed: int = 0) -> float:
    """How well can features identify the recording batch? (macro one-vs-rest AUC)

    High values mean the features encode batch/drift; any label signal learned
    from them may be a batch artefact.
    """
    domain = np.asarray(domain)
    classes = np.unique(domain)
    # keep only domains with at least n_splits members
    keep = np.isin(domain, [c for c in classes if (domain == c).sum() >= n_splits])
    Xk, dk = take(X, np.where(keep)[0]), domain[keep]
    cls = np.unique(dk)
    oof = np.zeros((len(dk), len(cls)))
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(dk)), dk):
        m = make_model()
        m.fit(take(Xk, tr), dk[tr])
        oof[te] = m.predict_proba(take(Xk, te))
    return float(roc_auc_score(dk, oof, multi_class="ovr", average="macro", labels=cls))


# --------------------------------------------------------------------------- #
# sample-size planning (used by the MQ data-collection protocol)
# --------------------------------------------------------------------------- #
def n_for_proportion(p: float, half_width: float, z: float = 1.96) -> int:
    """Participants per class so a Wilson/normal CI for sensitivity or
    specificity has the given half-width: ``n = z^2 p (1-p) / d^2``."""
    return int(np.ceil(z**2 * p * (1 - p) / half_width**2))


def hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    """Hanley & McNeil (1982) standard error of an AUC estimate."""
    q1, q2 = auc / (2 - auc), 2 * auc**2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2)) / (n_pos * n_neg)
    return float(np.sqrt(var))


def n_for_auc_ci(auc: float, half_width: float, ratio: float = 1.0, z: float = 1.96) -> tuple[int, int]:
    """Smallest (n_pos, n_neg) with Hanley-McNeil CI half-width <= ``half_width``."""
    for n_pos in range(10, 5000):
        n_neg = int(np.ceil(n_pos * ratio))
        if z * hanley_mcneil_se(auc, n_pos, n_neg) <= half_width:
            return n_pos, n_neg
    raise RuntimeError("no solution below 5000")


def delong_free_auc_pvalue_vs_half(auc: float, n_pos: int, n_neg: int) -> float:
    """Approximate one-sided p-value for AUC > 0.5 via Hanley-McNeil SE."""
    se = hanley_mcneil_se(auc, n_pos, n_neg)
    return float(1 - stats.norm.cdf((auc - 0.5) / se))
