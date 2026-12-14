"""Real-data report for the MQ array: fusion vs single sensors, sensor importance, drift stability, scorecard.

Every function takes a *feature table of real sessions* (``pipeline.load_session_table``). Nothing here
produces numbers without data. Unit tests exercise the code on SYNTHETIC tables for correctness only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..modeling import _reg_kw
from .hardware import SENSOR_NAMES

RESPONSE_SUFFIXES = ("r_max", "r_mean", "r_end", "t_peak", "area", "slope_init", "slope_max", "rise_time_10_90",
                     "r_at_10s", "r_at_20s", "r_at_40s", "rec_frac", "rec_t50", "fingerprint")


def subjects(tab: pd.DataFrame) -> pd.DataFrame:
    return tab[(tab["meta__is_reference"] == 0) & (tab["meta__is_blank"] == 0) & tab["y"].notna()].reset_index(drop=True)


def sensor_cols(tab: pd.DataFrame, sensor: str) -> list[str]:
    return [f"{sensor}__{s}" for s in RESPONSE_SUFFIXES if f"{sensor}__{s}" in tab.columns]


def env_cols(tab: pd.DataFrame) -> list[str]:
    return [c for c in tab.columns if c.startswith("ENV__")]


def _lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(**_reg_kw(0.1), max_iter=3000, class_weight="balanced"))


def cv_scores(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, n_splits=5, n_repeats=3, seed=0) -> dict:
    """Participant-grouped repeated CV with one FIXED model (no tuning => comparisons are fair)."""
    accs, aucs = [], []
    for r in range(n_repeats):
        for tr, te in StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed + r).split(X, y, groups):
            m = _lr().fit(X.iloc[tr], y[tr]); p = m.predict_proba(X.iloc[te])[:, 1]
            accs.append(accuracy_score(y[te], p >= 0.5)); aucs.append(roc_auc_score(y[te], p) if len(set(y[te])) == 2 else np.nan)
    return {"accuracy_mean": float(np.mean(accs)), "accuracy_sd": float(np.std(accs)), "auc_mean": float(np.nanmean(aucs))}


def per_sensor_vs_fused(tab: pd.DataFrame, sensors=SENSOR_NAMES) -> pd.DataFrame:
    """Each sensor alone, the BME280 alone, and all sensors fused (same model, same folds)."""
    s = subjects(tab); y = s["y"].astype(int).to_numpy(); g = s["meta__participant"].to_numpy()
    rows = []
    for name, cols in [(x, sensor_cols(s, x)) for x in sensors] + [("BME280", env_cols(s))] + [("Fused (7 sensors)", [c for x in sensors for c in sensor_cols(s, x)])]:
        if cols:
            rows.append({"feature_set": name, "n_features": len(cols), **cv_scores(s[cols], y, g)})
    out = pd.DataFrame(rows)
    singles = out[~out.feature_set.str.startswith(("Fused", "BME"))]
    out.attrs["fusion_gain_points"] = 100 * float(out.loc[out.feature_set.str.startswith("Fused"), "accuracy_mean"].iloc[0] - singles["accuracy_mean"].max())
    return out.sort_values("accuracy_mean", ascending=False).reset_index(drop=True)


def sensor_importance(tab: pd.DataFrame, sensors=SENSOR_NAMES, n_perm: int = 10, seed: int = 0) -> pd.Series:
    """Share (%) of total AUC drop when a sensor's feature group (or the BME280) is permuted on held-out folds.

    CAVEAT: if sensors are redundant (each alone is already sufficient) permuting one group costs nothing
    and every share is 0 — the function then returns zeros rather than inventing a ranking. Always read it
    together with ``per_sensor_vs_fused``.
    """
    s = subjects(tab); y = s["y"].astype(int).to_numpy(); g = s["meta__participant"].to_numpy()
    groups = {x: sensor_cols(s, x) for x in sensors}; groups["BME280"] = env_cols(s)
    cols = [c for v in groups.values() for c in v]; rng = np.random.default_rng(seed)
    drops = {k: [] for k in groups if groups[k]}
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(s[cols], y, g):
        m = _lr().fit(s[cols].iloc[tr], y[tr]); Xt = s[cols].iloc[te]; a0 = roc_auc_score(y[te], m.predict_proba(Xt)[:, 1])
        for k in drops:
            d = []
            for _ in range(n_perm):
                Xp = Xt.copy(); Xp[groups[k]] = Xp[groups[k]].to_numpy()[rng.permutation(len(Xp))]
                d.append(a0 - roc_auc_score(y[te], m.predict_proba(Xp)[:, 1]))
            drops[k].append(np.mean(d))
    imp = pd.Series({k: max(np.mean(v), 0.0) for k, v in drops.items()})
    return (100 * imp / imp.sum() if imp.sum() > 0 else imp).sort_values(ascending=False)


def drift_stability(tab: pd.DataFrame, n_blocks: int = 5, seed: int = 0) -> pd.DataFrame:
    """Train on the earliest time block, test on each later block: raw features vs env+drift compensation."""
    from .pipeline import MQClassifier
    s = subjects(tab); refs = tab[(tab["meta__is_reference"] == 1) | (tab["meta__is_blank"] == 1)].reset_index(drop=True)
    first = s.groupby("meta__participant")["meta__t_hours"].transform("min")
    s = s.assign(_block=pd.qcut(first.rank(method="first"), n_blocks, labels=False))
    cols = [c for c in s.columns if "__" in c]
    tr = s[s._block == 0]; y_tr = tr["y"].astype(int).to_numpy()
    rows = []
    for name, kw in (("Without compensation", dict(drift="none", use_env=False)), ("With drift compensation", dict(drift="reference", use_env=True))):
        m = MQClassifier("logreg", {"C": 0.05}, references=refs[cols] if len(refs) else None, seed=seed, **kw).fit(tr[cols], y_tr)
        for b in range(n_blocks):
            te = s[s._block == b]
            if b == 0:
                continue                       # block 0 is training data; never evaluated
            rows.append({"variant": name, "block": b, "accuracy": accuracy_score(te["y"].astype(int), m.predict_proba(te[cols])[:, 1] >= 0.5),
                         "n": len(te), "t_hours_median": float(te["meta__t_hours"].median())})
    return pd.DataFrame(rows)


def recovery_time_s(tab: pd.DataFrame, sensors=SENSOR_NAMES) -> float:
    """Median over sessions and sensors of the time for the response to fall to 50 % of its peak (rec_t50)."""
    s = subjects(tab)
    v = np.concatenate([s[f"{x}__rec_t50"].dropna().to_numpy() for x in sensors if f"{x}__rec_t50" in s.columns])
    return float(np.median(v)) if len(v) else float("nan")


def status(measured, target, kind: str) -> str:
    if measured is None or (isinstance(measured, float) and not np.isfinite(measured)):
        return "PENDING (needs real MQ data)"
    ok = measured >= target if kind == "ge" else measured > target if kind == "gt" else measured < target
    return "MET" if ok else "NOT MET"


def build_scorecard(mq: dict | None, external: dict, latency: dict, bom_total: float | None) -> pd.DataFrame:
    """Table-1-style scorecard. ``mq`` holds REAL MQ numbers (or None); ``external`` holds the real breast-MS reference."""
    mq = mq or {}
    g = lambda k: mq.get(k)
    rows = [
        ("Accuracy", "≥ 85 %", g("accuracy"), "ge", 0.85, external.get("accuracy"), "MQ: nested participant-grouped CV. External: breast-MS nested CV (pooled)."),
        ("Sensitivity", "> 80 %", g("sensitivity"), "gt", 0.80, external.get("sensitivity"), ""),
        ("Specificity", "> 80 %", g("specificity"), "gt", 0.80, external.get("specificity"), ""),
        ("Fusion vs best single sensor (points)", "higher", g("fusion_gain_points"), "gt", 0.0, None, "Fixed-model feature-set ablation (cv_scores)."),
        ("Recovery time (s, to 50 % of peak)", "< 60 s", g("recovery_s"), "lt", 60.0, None, "Median rec_t50 over sensors/sessions."),
        ("Materials cost ($)", "< $40", bom_total, "lt", 40.0, None, "Sum of configs/bill_of_materials.csv (fill unit prices)."),
    ]
    out = []
    for crit, tgt, val, kind, thr, ext, note in rows:
        fmt = (lambda v: "—" if v is None else (f"{100*v:.1f} %" if crit in ("Accuracy", "Sensitivity", "Specificity") else f"{v:.1f}"))
        out.append({"Criterion": crit, "Target": tgt, "Measured (MQ array)": fmt(val) if val is not None else "PENDING",
                    "Status": status(val, thr, kind), "External reference (NOT MQ)": fmt(ext) if ext is not None else "—", "Note": note})
    c = latency.get("compute_median_ms")
    out.append({"Criterion": "Classification time (s)", "Target": "≈ 15 s",
                "Measured (MQ array)": f"compute {c/1e3:.3f} s (timing placeholder) | protocol {latency.get('protocol_s', 300):.0f} s" if c is not None else "PENDING",
                "Status": "compute: MET · whole test: NOT MET with the 300 s protocol" if c is not None else "PENDING", "External reference (NOT MQ)": "—",
                "Note": "Compute time is measured; the physical measurement window is set by the protocol (configs/mq_array.yaml)."})
    return pd.DataFrame(out)
