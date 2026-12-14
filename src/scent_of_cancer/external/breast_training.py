"""Training / evaluation procedures for the breast breath-MS task (shared by script + notebooks)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ..modeling import NestedResult, build_pipeline, nested_cv, suggest_params
from ..validation import best_threshold, binary_metrics, cluster_bootstrap, take
from .breast import BreastData, breast_front


def make_breast_pipeline(family: str, params: dict | None = None, seed: int = 0):
    return build_pipeline(breast_front(), family, params, seed)


def run_nested(data: BreastData, cfg: dict, seed: int = 42, verbose: bool = True) -> NestedResult:
    c = cfg["external"]["breast"]
    return nested_cv(
        data.X, data.y, data.patients["Patient_ID"].to_numpy(),
        lambda fam, prm: make_breast_pipeline(fam, prm, seed),
        c["families"], c["outer_splits"], c["outer_repeats"], c["inner_splits"], c["n_trials"],
        threshold_criterion=c["threshold_criterion"], seed=seed, verbose=verbose,
    )


def summarize_nested(res: NestedResult, y: np.ndarray, groups: np.ndarray) -> dict:
    """Per-repeat metrics (each patient predicted once per repeat, using fold-specific thresholds)."""
    per_rep, pooled_scores = [], []
    for r, g in res.oof.groupby("repeat"):
        g = g.sort_values("index")
        yy, pp, thr = y[g["index"].to_numpy()], g["proba"].to_numpy(), g["threshold"].to_numpy()
        m = binary_metrics(yy, pp, 0.5)
        pred = (pp >= thr).astype(int)
        # recompute threshold-dependent metrics with the fold-specific (inner-chosen) thresholds
        tn = int(((pred == 0) & (yy == 0)).sum()); tp = int(((pred == 1) & (yy == 1)).sum())
        fp = int(((pred == 1) & (yy == 0)).sum()); fn = int(((pred == 0) & (yy == 1)).sum())
        sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
        m.update(accuracy=(tp + tn) / len(yy), sensitivity=sens, specificity=spec, balanced_accuracy=(sens + spec) / 2,
                 ppv=tp / max(tp + fp, 1), npv=tn / max(tn + fn, 1), tp=tp, fp=fp, tn=tn, fn=fn,
                 threshold="inner-selected per fold", repeat=int(r))
        per_rep.append(m)
        pooled_scores.append(pd.Series(pp, index=g["index"].to_numpy()))
    df = pd.DataFrame(per_rep)
    keys = ["roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "ppv", "npv", "f1", "mcc", "brier", "ece"]
    keys = [k for k in keys if k in df.columns]
    # f1/mcc computed at 0.5 above; keep them but flag in notebook. recompute f1/mcc at inner thresholds:
    f1s, mccs = [], []
    for r, g in res.oof.groupby("repeat"):
        g = g.sort_values("index"); yy = y[g["index"].to_numpy()]; pred = (g["proba"].to_numpy() >= g["threshold"].to_numpy()).astype(int)
        tp = ((pred == 1) & (yy == 1)).sum(); fp = ((pred == 1) & (yy == 0)).sum(); fn = ((pred == 0) & (yy == 1)).sum(); tn = ((pred == 0) & (yy == 0)).sum()
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
        den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)); mccs.append((tp * tn - fp * fn) / den if den else 0.0)
    df["f1"], df["mcc"] = f1s, mccs
    mean_score = pd.concat(pooled_scores, axis=1).mean(axis=1).sort_index().to_numpy()
    point, lo, hi = cluster_bootstrap(lambda a, b: roc_auc_score(a, b), [y, mean_score], groups, n_boot=2000, seed=1)
    return {"per_repeat": df, "mean": df[keys].mean().to_dict(), "sd": df[keys].std().to_dict(),
            "auc_pooled_ci95": (point, lo, hi), "mean_oof_score": mean_score}


def fit_final(X, y, groups, families, n_trials: int, inner_splits: int = 5, seed: int = 42,
              criterion: str = "balanced_accuracy"):
    """Hyper-parameter search + threshold on the given data, then refit. Returns (pipeline, info)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    y = np.asarray(y)
    splits = list(StratifiedKFold(inner_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))

    def objective(trial):
        fam = trial.suggest_categorical("family", families)
        prm = suggest_params(trial, fam)
        a = []
        for tr, te in splits:
            m = make_breast_pipeline(fam, prm, seed).fit(take(X, tr), y[tr])
            a.append(roc_auc_score(y[te], m.predict_proba(take(X, te))[:, 1]))
        return float(np.mean(a))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    fam = study.best_params["family"]
    prm = suggest_params(optuna.trial.FixedTrial(study.best_params), fam)
    oof = np.zeros(len(y))
    for tr, te in splits:
        oof[te] = make_breast_pipeline(fam, prm, seed).fit(take(X, tr), y[tr]).predict_proba(take(X, te))[:, 1]
    thr = best_threshold(y, oof, criterion)
    model = make_breast_pipeline(fam, prm, seed).fit(X, y)
    return model, {"family": fam, "params": prm, "threshold": thr, "inner_cv_auc": study.best_value}


def temporal_holdout(data: BreastData, cfg: dict, seed: int = 42, n_trials: int | None = None) -> dict:
    """Train on the earliest (1-f) of patients by test date, evaluate once on the latest f."""
    c = cfg["external"]["breast"]
    pat = data.patients.sort_values("date").reset_index(drop=True)
    cut = int(round((1 - c["temporal_holdout_fraction"]) * len(pat)))
    tr, te = pat.iloc[:cut], pat.iloc[cut:]
    model, info = fit_final(tr[data.mz_cols], tr["y"].to_numpy(), tr["Patient_ID"].to_numpy(), c["families"],
                            n_trials or c["n_trials"], 3, seed, c["threshold_criterion"])
    p = model.predict_proba(te[data.mz_cols])[:, 1]
    yt = te["y"].to_numpy()
    out = {"train_dates": (str(tr["date"].min().date()), str(tr["date"].max().date())),
           "test_dates": (str(te["date"].min().date()), str(te["date"].max().date())),
           "n_train": int(len(tr)), "n_test": int(len(te)), "n_test_pos": int(yt.sum()), "model": info,
           "metrics": binary_metrics(yt, p, info["threshold"]), "scores": p, "y": yt}
    out["auc_ci95"] = cluster_bootstrap(lambda a, b: roc_auc_score(a, b), [yt, p], te["Patient_ID"].to_numpy(), 2000, 3)
    out["acc_ci95"] = cluster_bootstrap(lambda a, b: float(((b >= info["threshold"]) == a).mean()), [yt, p], te["Patient_ID"].to_numpy(), 2000, 4)
    return out
