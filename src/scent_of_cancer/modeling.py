"""Model zoo, Optuna search spaces and a leakage-free *nested* cross-validation engine."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .validation import best_threshold, take

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="invalid value encountered in divide", category=RuntimeWarning)


def _reg_kw(C: float) -> dict:
    """Regularisation strength for LogisticRegression across scikit-learn versions.

    scikit-learn >= 1.10 renames ``C`` to ``alpha`` (alpha = 1/C, identical results); ``C`` is removed in 1.14.
    """
    import inspect
    return {"alpha": 1.0 / C} if "alpha" in inspect.signature(LogisticRegression.__init__).parameters else {"C": C}


class PLSDAClassifier(ClassifierMixin, BaseEstimator):
    """PLS-DA: PLS regression onto the 0/1 label; scores clipped to [0, 1].

    The standard chemometrics baseline for spectral data. ``predict_proba`` is a
    *score* (not calibrated) and is meant for ranking / threshold selection.
    """

    def __init__(self, n_components: int = 3):
        self.n_components = n_components

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.pls_ = PLSRegression(n_components=min(self.n_components, X.shape[1], X.shape[0] - 1), scale=False)
        self.pls_.fit(X, np.asarray(y, dtype=float))
        return self

    def predict_proba(self, X):
        s = np.clip(self.pls_.predict(X).ravel(), 0, 1)
        return np.column_stack([1 - s, s])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_classifier(family: str, params: dict | None = None, seed: int = 0):
    """Instantiate the *final estimator* of a family."""
    p = dict(params or {})
    if family == "logreg":
        return LogisticRegression(**_reg_kw(p.get("C", 0.01)), max_iter=5000, class_weight="balanced", random_state=seed)
    if family == "logreg_enet":
        kw = dict(**_reg_kw(p.get("C", 0.1)), solver="saga", l1_ratio=p.get("l1_ratio", 0.5), max_iter=5000,
                  class_weight="balanced", random_state=seed)
        try:                                   # scikit-learn < 1.8 needs penalty="elasticnet"
            return LogisticRegression(penalty="elasticnet", **kw)
        except TypeError:                      # newer versions removed `penalty`; l1_ratio alone selects elastic net
            return LogisticRegression(**kw)
    if family == "svm_rbf":
        return CalibratedClassifierCV(SVC(C=p.get("C", 1.0), gamma=p.get("gamma", "scale"),
                                          class_weight="balanced", random_state=seed), method="sigmoid", cv=3)
    if family == "extra_trees":
        return ExtraTreesClassifier(n_estimators=p.get("n_estimators", 300), min_samples_leaf=p.get("min_samples_leaf", 2),
                                    max_features=p.get("max_features", "sqrt"), class_weight="balanced",
                                    random_state=seed, n_jobs=1)
    if family == "random_forest":
        return RandomForestClassifier(n_estimators=p.get("n_estimators", 300), min_samples_leaf=p.get("min_samples_leaf", 2),
                                      max_features=p.get("max_features", "sqrt"), class_weight="balanced",
                                      random_state=seed, n_jobs=1)
    if family == "hgb":
        return HistGradientBoostingClassifier(max_iter=p.get("max_iter", 150), learning_rate=p.get("learning_rate", 0.05),
                                              max_depth=p.get("max_depth", 3), l2_regularization=p.get("l2", 1.0),
                                              class_weight="balanced", random_state=seed)
    if family == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=p.get("n_estimators", 200), learning_rate=p.get("learning_rate", 0.05),
                             max_depth=p.get("max_depth", 3), subsample=0.8, colsample_bytree=0.5,
                             reg_lambda=p.get("reg_lambda", 5.0), eval_metric="logloss", random_state=seed,
                             n_jobs=1, verbosity=0)
    if family == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=p.get("n_estimators", 200), learning_rate=p.get("learning_rate", 0.05),
                              num_leaves=p.get("num_leaves", 8), min_child_samples=5, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.5, reg_lambda=5.0, class_weight="balanced",
                              random_state=seed, n_jobs=1, verbose=-1)
    if family == "plsda":
        return PLSDAClassifier(n_components=p.get("n_components", 3))
    raise ValueError(f"unknown family {family}")


def build_pipeline(front: list[tuple[str, object]], family: str, params: dict | None = None,
                   seed: int = 0, scale: bool = True) -> Pipeline:
    """``front`` (domain preprocessing) -> [scaler] -> [SelectKBest] -> classifier."""
    p = dict(params or {})
    steps = list(front)
    if scale and family not in ("extra_trees", "random_forest", "hgb", "xgb", "lgbm"):
        steps.append(("scaler", StandardScaler()))
    if p.get("k_best"):
        steps.append(("select", SelectKBest(f_classif, k=int(p["k_best"]))))
    steps.append(("clf", make_classifier(family, p, seed)))
    return Pipeline(steps)


def suggest_params(trial, family: str) -> dict:
    """Optuna search spaces (kept deliberately small for n ~ 10^2 samples)."""
    p: dict = {}
    if family in ("logreg", "logreg_enet", "svm_rbf", "plsda"):
        p["k_best"] = trial.suggest_categorical("k_best", [0, 30, 60, 120])
    if family == "logreg":
        p["C"] = trial.suggest_float("C", 1e-4, 1e-1, log=True)
    elif family == "logreg_enet":
        p["C"] = trial.suggest_float("C", 1e-3, 1.0, log=True)
        p["l1_ratio"] = trial.suggest_float("l1_ratio", 0.1, 0.9)
    elif family == "svm_rbf":
        p["C"] = trial.suggest_float("C", 0.1, 100, log=True)
        p["gamma"] = trial.suggest_float("gamma", 1e-5, 1e-2, log=True)
    elif family in ("extra_trees", "random_forest"):
        p["n_estimators"] = 300
        p["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 6)
        p["max_features"] = trial.suggest_categorical("max_features", ["sqrt", "log2", 0.1])
    elif family == "plsda":
        p["n_components"] = trial.suggest_int("n_components", 1, 8)
    elif family in ("hgb", "xgb", "lgbm"):
        p["learning_rate"] = trial.suggest_float("learning_rate", 0.02, 0.2, log=True)
        p["max_depth"] = trial.suggest_int("max_depth", 2, 4)
    return p


@dataclass
class NestedResult:
    oof: pd.DataFrame            # columns: repeat, index, proba, threshold, family
    params: pd.DataFrame         # chosen hyper-parameters per outer fold
    inner_scores: list[float] = field(default_factory=list)


def _cv_splits(y, groups, n_splits, seed):
    if groups is None:
        return list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    return list(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))


def nested_cv(
    X,
    y,
    groups,
    make_pipeline_fn: Callable[[str, dict], Pipeline],
    families: list[str],
    outer_splits: int = 5,
    outer_repeats: int = 2,
    inner_splits: int = 3,
    n_trials: int = 12,
    threshold_criterion: str = "balanced_accuracy",
    seed: int = 0,
    verbose: bool = True,
) -> NestedResult:
    """Nested CV where **model family, hyper-parameters and decision threshold**
    are all chosen using the outer-training data only.

    Inner loop: Optuna (TPE) maximises mean inner-fold ROC-AUC over the joint
    (family, params) space. The threshold is chosen on the inner out-of-fold
    predictions of the winning configuration (maximising balanced accuracy), so
    the outer test fold is touched exactly once.
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    y = np.asarray(y)
    rows, plist = [], []
    for r in range(outer_repeats):
        for fold, (tr, te) in enumerate(_cv_splits(y, groups, outer_splits, seed + r)):
            Xtr, ytr = take(X, tr), y[tr]
            gtr = None if groups is None else np.asarray(groups)[tr]
            inner = _cv_splits(ytr, gtr, inner_splits, seed + 100 + r)

            def objective(trial):
                fam = trial.suggest_categorical("family", families)
                prm = suggest_params(trial, fam)
                aucs = []
                for itr, ite in inner:
                    m = make_pipeline_fn(fam, prm)
                    m.fit(take(Xtr, itr), ytr[itr])
                    aucs.append(roc_auc_score(ytr[ite], m.predict_proba(take(Xtr, ite))[:, 1]))
                return float(np.mean(aucs))

            study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed + r * 10 + fold))
            study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
            fam = study.best_params["family"]
            prm = {k: v for k, v in study.best_params.items() if k != "family"}
            # re-derive the full param dict (including fixed values) via a frozen trial
            prm = suggest_params(optuna.trial.FixedTrial(study.best_params), fam)

            inner_oof = np.zeros(len(ytr))
            for itr, ite in inner:
                m = make_pipeline_fn(fam, prm)
                m.fit(take(Xtr, itr), ytr[itr])
                inner_oof[ite] = m.predict_proba(take(Xtr, ite))[:, 1]
            thr = best_threshold(ytr, inner_oof, threshold_criterion)

            final = make_pipeline_fn(fam, prm)
            final.fit(Xtr, ytr)
            proba = final.predict_proba(take(X, te))[:, 1]
            for i, pr in zip(te, proba):
                rows.append({"repeat": r, "fold": fold, "index": int(i), "proba": float(pr), "threshold": thr, "family": fam})
            plist.append({"repeat": r, "fold": fold, "family": fam, "inner_auc": study.best_value, **prm})
            if verbose:
                print(f"repeat {r} fold {fold}: {fam:12s} inner AUC={study.best_value:.3f} thr={thr:.2f}")
    oof = pd.DataFrame(rows)
    return NestedResult(oof=oof, params=pd.DataFrame(plist))
