"""Breast-cancer breath mass-spectrum task (benign vs malignant breast lesion).

IMPORTANT SCOPE NOTE
--------------------
This is a *different analytical platform* (mass spectrometry, m/z bins), a
benign-vs-malignant *lesion* task (not healthy-vs-cancer) and NOT the project's
MQ sensor array. Results here are scientific evidence that exhaled-breath
signatures exist for breast lesions; they are not transferable to MQ sensors.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from ..config import DATA_EXTERNAL

MZ_PREFIX = "mz_"


@dataclass
class BreastData:
    patients: pd.DataFrame      # one row/patient: ids, label y, metadata, median spectrum
    replicates: pd.DataFrame    # one row/replicate with Patient_ID and y
    mz_cols: list[str]

    @property
    def y(self) -> np.ndarray:
        return self.patients["y"].to_numpy()

    @property
    def X(self) -> pd.DataFrame:
        return self.patients[self.mz_cols]


def load_breast(data_dir: str | Path = DATA_EXTERNAL) -> BreastData:
    d = Path(data_dir)
    med = pd.read_csv(d / "breast_breath_patient_median.csv")
    rep = pd.read_csv(d / "breast_breath_replicates.csv")
    meta = pd.read_csv(d / "breast_clinical_metadata.csv")
    mz = [c for c in med.columns if c.startswith(MZ_PREFIX)]
    meta = meta.drop(columns=["Diagnosis", "Diagnosis_Code", "Diagnosis_CN"], errors="ignore")
    pat = med.merge(meta, on="Patient_ID", how="left", validate="one_to_one")
    pat["y"] = (pat["Diagnosis"] == "Malignant").astype(int)
    pat["date"] = pd.to_datetime(pat["Test_Date"].astype(str), format="%Y%m%d")
    rep["y"] = (rep["Diagnosis"] == "Malignant").astype(int)
    # integrity checks -- fail loudly rather than silently mis-train
    assert pat["Patient_ID"].is_unique
    assert set(rep["Patient_ID"]) == set(pat["Patient_ID"])
    lab_per_patient = rep.groupby("Patient_ID")["y"].nunique()
    assert (lab_per_patient == 1).all(), "a patient has conflicting labels"
    return BreastData(patients=pat, replicates=rep, mz_cols=mz)


def mz_value(col: str) -> float:
    return float(col[len(MZ_PREFIX):])


class SpectralPreprocessor(BaseEstimator, TransformerMixin):
    """Fold-safe spectral preprocessing.

    ``fit`` learns (from the training fold only) which m/z bins are populated in
    at least ``min_prevalence`` of spectra and the median total-ion-current (TIC).
    ``transform`` optionally scales each spectrum to the training median TIC
    (removes shot-to-shot gain differences) and applies ``log1p(scale * x)``
    (variance stabilisation for zero-inflated, heavy-tailed intensities).
    """

    def __init__(self, min_prevalence: float = 0.05, log_scale: float = 10.0, tic_normalize: bool = False):
        self.min_prevalence = min_prevalence
        self.log_scale = log_scale
        self.tic_normalize = tic_normalize

    def fit(self, X, y=None):
        A = np.asarray(X, dtype=float)
        self.keep_ = (A > 0).mean(axis=0) > self.min_prevalence
        self.median_tic_ = float(np.median(A.sum(axis=1)))
        self.n_features_in_ = A.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns)
        return self

    def transform(self, X):
        A = np.asarray(X, dtype=float)
        if self.tic_normalize:
            tic = A.sum(axis=1, keepdims=True)
            A = A / np.maximum(tic, 1e-12) * self.median_tic_
        return np.log1p(self.log_scale * A[:, self.keep_])

    def get_feature_names_out(self, input_features=None):
        names = np.asarray(input_features if input_features is not None else self.feature_names_in_)
        return names[self.keep_]


def breast_front() -> list[tuple[str, object]]:
    return [("spec", SpectralPreprocessor())]


def aggregate_replicates(scores: pd.Series, patient_ids: pd.Series, how: str = "mean") -> pd.Series:
    """Combine replicate-level scores into one patient-level score."""
    return scores.groupby(patient_ids.to_numpy()).agg(how)


def group_mz_bins(cols: list[str], importance: np.ndarray, top: int = 40, gap: float = 0.25) -> pd.DataFrame:
    """Merge adjacent important m/z bins into peak windows (for readable XAI)."""
    mz = np.array([mz_value(c) for c in cols])
    order = np.argsort(-importance)[:top]
    sel = sorted(order, key=lambda i: mz[i])
    windows, cur = [], [sel[0]]
    for i in sel[1:]:
        if mz[i] - mz[cur[-1]] <= gap:
            cur.append(i)
        else:
            windows.append(cur); cur = [i]
    windows.append(cur)
    out = [{"mz_from": mz[w[0]], "mz_to": mz[w[-1]], "n_bins": len(w), "sum_importance": float(importance[w].sum())} for w in windows]
    return pd.DataFrame(out).sort_values("sum_importance", ascending=False).reset_index(drop=True)
