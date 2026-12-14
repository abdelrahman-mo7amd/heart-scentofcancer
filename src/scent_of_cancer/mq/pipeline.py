"""End-to-end MQ pipeline: data loading, confound audit, model, nested validation, training.

HARD GUARDS (scientific validity)
---------------------------------
* No real data  -> ``InsufficientDataError`` (this repo ships *no* MQ model).
* Few participants -> training refused unless ``pilot=True``; pilot results are
  stamped ``PILOT_NON_INFERENTIAL`` and must not be quoted as performance.
* Label/batch confounding (date, device, operator, site) is audited first; if any
  batch variable is significantly associated with the label the headline metric
  becomes the **within-batch AUC** and the report says so.
* Participants (not sessions) are the CV grouping unit.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from ..modeling import build_pipeline, nested_cv
from ..utils import environment_info, save_json, sha256_file
from ..validation import (
    binary_metrics, cluster_bootstrap, leave_one_group_out_oof,
    within_stratum_auc, within_stratum_permutation_null, permutation_pvalue,
)
from sklearn.metrics import roc_auc_score
from .collection import validate_session_frame
from .drift import ComponentCorrector, ReferenceDriftCorrector
from .environment import EnvironmentalCompensator
from .features import FeatureConfig, extract_session_features
from .hardware import HardwareConfig
from .qc import QCConfig, check_features, check_raw_session


class InsufficientDataError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# data loading
# --------------------------------------------------------------------------- #
def load_session_table(raw_dir: Path, sessions_csv: Path, participants_csv: Path,
                       hw: HardwareConfig, fcfg: FeatureConfig, qc: QCConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (feature table, qc log). One row per session that passes QC."""
    raw_dir = Path(raw_dir)
    files = sorted(raw_dir.glob("*.csv"))
    if not files or not Path(sessions_csv).exists() or not Path(participants_csv).exists():
        raise InsufficientDataError(
            "No real MQ measurements found. Expected data/mq_sensor/raw/*.csv, sessions.csv and participants.csv "
            "(see data/mq_sensor/README.md and docs/DATA_COLLECTION_PROTOCOL.md). "
            "This repository intentionally ships no MQ model because none can be validly trained without them."
        )
    sess = pd.read_csv(sessions_csv)
    part = pd.read_csv(participants_csv)
    rows, log = [], []
    for f in files:
        df = pd.read_csv(f, parse_dates=["timestamp_utc"])
        errs = validate_session_frame(df)
        sid = str(df["session_id"].iloc[0]) if "session_id" in df else f.stem
        if errs:
            log.append({"session_id": sid, "status": "SCHEMA_FAIL", "detail": "; ".join(errs)}); continue
        q = check_raw_session(df, hw, qc)
        if not q.passed:
            log.append({"session_id": sid, "status": "QC_FAIL_RAW", "detail": "; ".join(q.failures)}); continue
        feats = extract_session_features(df, hw, fcfg)
        q2 = check_features(feats, fcfg.sensors, qc)
        if not q2.passed:
            log.append({"session_id": sid, "status": "QC_FAIL_FEATURES", "detail": "; ".join(q2.failures)}); continue
        feats.update({"meta__session_id": sid, "meta__participant": df["participant_code_pseudonymous"].iloc[0],
                      "meta__device_id": df["device_id"].iloc[0], "meta__timestamp": df["timestamp_utc"].iloc[0]})
        rows.append(feats)
        log.append({"session_id": sid, "status": "OK", "detail": "; ".join(q.warnings + q2.warnings)})
    tab = pd.DataFrame(rows)
    tab = tab.merge(sess, left_on="meta__session_id", right_on="session_id", how="left", suffixes=("", "_man"))
    tab["meta__is_reference"] = tab["session_type"].isin(["reference"]).astype(int)
    tab["meta__is_blank"] = tab["session_type"].isin(["blank"]).astype(int)
    tab["meta__t_hours"] = (pd.to_datetime(tab["meta__timestamp"]) - pd.to_datetime(tab["meta__timestamp"]).min()).dt.total_seconds() / 3600
    tab["meta__date"] = pd.to_datetime(tab["meta__timestamp"]).dt.date.astype(str)
    for c in ("operator", "site"):
        tab[f"meta__{c}"] = tab[c] if c in tab.columns else "NA"
    tab = tab.merge(part[["participant_code_pseudonymous", "label"]], left_on="meta__participant",
                    right_on="participant_code_pseudonymous", how="left")
    tab["y"] = tab["label"]
    return tab, pd.DataFrame(log)


# --------------------------------------------------------------------------- #
# confounding audit
# --------------------------------------------------------------------------- #
def confounding_report(tab: pd.DataFrame, batch_cols=("meta__date", "meta__device_id", "meta__operator", "meta__site"),
                       alpha: float = 0.01) -> pd.DataFrame:
    """Association between the label and each batch variable (subjects only)."""
    s = tab[(tab["meta__is_reference"] == 0) & (tab["meta__is_blank"] == 0) & tab["y"].notna()]
    rows = []
    for c in batch_cols:
        if c not in s.columns or s[c].nunique() < 2:
            continue
        ct = pd.crosstab(s[c], s["y"])
        if ct.shape[1] < 2:
            continue
        chi2, p, _, _ = stats.chi2_contingency(ct)
        v = float(np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))))
        pure = int(((ct > 0).sum(axis=1) == 1).sum())
        rows.append({"batch_variable": c, "n_batches": ct.shape[0], "chi2_p": p, "cramers_v": v,
                     "single_class_batches": pure, "confounded": bool(p < alpha or v > 0.3)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# estimator
# --------------------------------------------------------------------------- #
class MetaDropper(BaseEstimator, TransformerMixin):
    """Remove bookkeeping (``meta__``) and any remaining environment columns."""

    def fit(self, X, y=None):
        self.cols_ = [c for c in X.columns if not c.startswith(("meta__", "ENV__"))]
        return self

    def transform(self, X):
        return X[self.cols_]


class MQClassifier(BaseEstimator, ClassifierMixin):
    """Environmental compensation -> drift correction -> classifier, all fit in-fold.

    ``references`` (label-free blank/reference sessions) are used to fit the
    compensators; they are never used as training examples for the classifier.
    """

    def __init__(self, family="logreg", params=None, drift="reference", use_env=True, references=None, seed=0):
        self.family, self.params, self.drift, self.use_env, self.references, self.seed = \
            family, params, drift, use_env, references, seed

    def _stage_a(self, Xfit, yfit):
        self.env_ = EnvironmentalCompensator().fit(Xfit, yfit) if self.use_env else None
        Xc = self.env_.transform(Xfit) if self.env_ else Xfit
        if self.drift == "reference":
            self.drift_ = ReferenceDriftCorrector().fit(Xc)
            Xc = self.drift_.transform(Xc)
        elif self.drift == "component":
            self.drift_ = ComponentCorrector().fit(Xc)
            Xc = self.drift_.transform(Xc)
        else:
            self.drift_ = None
        return Xc

    def _apply_a(self, X):
        Xc = self.env_.transform(X) if self.env_ else X
        return self.drift_.transform(Xc) if self.drift_ else Xc

    def fit(self, X, y):
        X = pd.DataFrame(X).reset_index(drop=True)
        y = np.asarray(y)
        if self.references is not None and len(self.references):
            refs = self.references.reset_index(drop=True)
            Xfit = pd.concat([X, refs], ignore_index=True)
            yfit = np.concatenate([y, np.zeros(len(refs), int)])
        else:
            Xfit, yfit = X, y
        Xc = self._stage_a(Xfit, yfit).iloc[: len(X)]
        self.pipe_ = build_pipeline([("meta", MetaDropper()), ("imp", SimpleImputer(strategy="median"))],
                                    self.family, self.params, self.seed)
        self.pipe_.fit(Xc, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        X = pd.DataFrame(X).reset_index(drop=True)
        return self.pipe_.predict_proba(self._apply_a(X))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# --------------------------------------------------------------------------- #
# training driver
# --------------------------------------------------------------------------- #
@dataclass
class TrainResult:
    status: str
    metrics: dict
    model_path: Path | None


def train_mq(table: pd.DataFrame, cfg: dict, out_dir: Path, pilot: bool = False, quick: bool = False) -> TrainResult:
    """Validate and train the MQ model. See module docstring for guards."""
    tcfg = cfg["training"]
    subj = table[(table["meta__is_reference"] == 0) & (table["meta__is_blank"] == 0) & table["y"].notna()].reset_index(drop=True)
    refs = table[(table["meta__is_reference"] == 1) | (table["meta__is_blank"] == 1)].reset_index(drop=True)
    per_class = subj.groupby("y")["meta__participant"].nunique()
    n_min = int(per_class.min()) if len(per_class) == 2 else 0
    if n_min < tcfg["min_participants_per_class_pilot"]:
        raise InsufficientDataError(f"only {n_min} participants in the smallest class "
                                    f"(< {tcfg['min_participants_per_class_pilot']}); collect more data")
    status = "VALIDATED_CANDIDATE" if n_min >= tcfg["min_participants_per_class_inferential"] else "PILOT_NON_INFERENTIAL"
    if status == "PILOT_NON_INFERENTIAL" and not pilot:
        raise InsufficientDataError(
            f"{n_min} participants/class < {tcfg['min_participants_per_class_inferential']} required for inferential "
            "validation. Re-run with --pilot to obtain explicitly non-inferential pilot output.")
    conf = confounding_report(subj)
    confounded = bool(len(conf) and conf["confounded"].any())
    y = subj["y"].astype(int).to_numpy()
    groups = subj["meta__participant"].to_numpy()
    feature_cols = [c for c in subj.columns if "__" in c and not c.startswith(("meta__",))]
    X = subj[feature_cols + [c for c in subj.columns if c.startswith("meta__")]]
    refs_X = refs[X.columns] if len(refs) else None

    def make(fam, prm):
        return MQClassifier(fam, prm, drift=tcfg["drift_correction"], use_env=tcfg["use_environment_compensation"],
                            references=refs_X, seed=tcfg["seed"])

    res = nested_cv(X, y, groups, make, tcfg["families"], tcfg["outer_splits"], 1 if quick else tcfg["outer_repeats"],
                    tcfg["inner_splits"], 4 if quick else tcfg["n_trials"], seed=tcfg["seed"], verbose=False)
    oof = res.oof.groupby("index").agg(proba=("proba", "mean"), threshold=("threshold", "median"))
    p = oof.loc[np.arange(len(y)), "proba"].to_numpy()
    thr = float(oof["threshold"].median())
    metrics = {"status": status, "n_subjects": int(len(y)), "n_participants": int(len(set(groups))),
               "n_per_class": per_class.to_dict(), "confounding": conf.to_dict("records"), "confounded": confounded,
               "nested_cv_overall": binary_metrics(y, p, thr)}
    point, lo, hi = cluster_bootstrap(lambda a, b: roc_auc_score(a, b), [y, p], groups, n_boot=500)
    metrics["roc_auc_ci95"] = [point, lo, hi]
    if confounded:
        batch = subj[conf.loc[conf["confounded"], "batch_variable"].iloc[0]].to_numpy()
        w, pairs = within_stratum_auc(y, p, batch)
        null = within_stratum_permutation_null(y, p, batch, 300)
        metrics["within_batch_auc"] = {"auc": w, "pairs": pairs, "perm_p": permutation_pvalue(w, null)}
        metrics["headline"] = "within_batch_auc"
    else:
        metrics["headline"] = "roc_auc"
    # batch-held-out generalisation (day / device) when available
    for col in ("meta__date", "meta__device_id"):
        if subj[col].nunique() >= 3:
            def fp(Xtr, ytr, Xte, tr, _fam=res.params["family"].mode()[0]):
                return make(_fam, {}).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
            o = leave_one_group_out_oof(fp, X, y, subj[col].to_numpy())
            metrics[f"leave_one_{col[6:]}_out_auc"] = float(roc_auc_score(y, o))
    final_family = res.params["family"].mode()[0]
    final = make(final_family, {}).fit(X, y)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    bundle = {"model": final, "threshold": thr, "feature_columns": list(X.columns), "hw": cfg["hardware"],
              "feature_cfg": cfg["features"], "qc_cfg": cfg["qc"], "t0_timestamp": str(table["meta__timestamp"].min()),
              "status": status, "family": final_family}
    path = out_dir / "mq_model.joblib"
    joblib.dump(bundle, path)
    metrics["environment"] = environment_info()
    save_json(metrics, out_dir / "mq_metrics.json")
    return TrainResult(status, metrics, path)


def table_from_frames(frames: list[pd.DataFrame], meta: pd.DataFrame, hw: HardwareConfig, fcfg: FeatureConfig) -> pd.DataFrame:
    """Feature table from in-memory session frames (tests, simulations, replay).

    ``meta`` columns: session_id, session_type {subject, blank, reference}, label (subjects), site, operator.
    """
    rows = []
    for df in frames:
        f = extract_session_features(df, hw, fcfg)
        f.update({"meta__session_id": df["session_id"].iloc[0], "meta__participant": df["participant_code_pseudonymous"].iloc[0],
                  "meta__device_id": df["device_id"].iloc[0], "meta__timestamp": df["timestamp_utc"].iloc[0]})
        rows.append(f)
    tab = pd.DataFrame(rows).merge(meta, left_on="meta__session_id", right_on="session_id", how="left")
    tab["meta__is_reference"] = (tab["session_type"] == "reference").astype(int)
    tab["meta__is_blank"] = (tab["session_type"] == "blank").astype(int)
    ts = pd.to_datetime(tab["meta__timestamp"])
    tab["meta__t_hours"] = (ts - ts.min()).dt.total_seconds() / 3600
    tab["meta__date"] = ts.dt.date.astype(str)
    tab["meta__site"] = tab.get("site", "NA")
    tab["meta__operator"] = tab.get("operator", "NA")
    tab["y"] = tab["label"]
    return tab
