"""Drift detection and correction for a metal-oxide sensor array.

Why BME280 alone is not enough
------------------------------
Temperature / humidity explain *reversible* environmental shifts. Sensor drift
(ageing of the SnO2 surface, heater/contact changes, poisoning) is irreversible
and needs repeated **reference measurements** over time. We implement:

Detection (statistical process control on a reference stream)
    * EWMA chart            ``z_t = λ x_t + (1−λ) z_{t−1}``, limits ``μ0 ± L σ0 √(λ/(2−λ))``
    * two-sided CUSUM       ``S⁺_t = max(0, S⁺_{t−1} + (x_t−μ0)/σ0 − k)``
    * Population Stability Index and two-sample KS on feature distributions

Correction
    * ``ReferenceDriftCorrector`` – causal, per-device sensitivity/baseline correction
      from repeated reference sessions (multiplicative for responses, additive for ln Rs0)
    * ``ComponentCorrector``      – Component Correction (Artursson et al., 2000):
      remove the leading principal components of the reference-sample covariance
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA


# --------------------------------------------------------------------------- #
# detectors
# --------------------------------------------------------------------------- #
def ewma_chart(x, lam: float = 0.2, L: float = 4.5, n0: int = 30) -> pd.DataFrame:
    """EWMA control chart; in-control mean/sd come from the first ``n0`` points."""
    x = np.asarray(x, dtype=float)
    mu0, sd0 = np.nanmean(x[:n0]), np.nanstd(x[:n0], ddof=1) + 1e-12
    z = np.empty_like(x)
    prev = mu0
    for i, v in enumerate(x):
        prev = lam * v + (1 - lam) * prev
        z[i] = prev
    k = np.arange(1, len(x) + 1)
    width = L * sd0 * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * k)))
    return pd.DataFrame({"x": x, "ewma": z, "lcl": mu0 - width, "ucl": mu0 + width,
                         "alarm": (z > mu0 + width) | (z < mu0 - width)})


def cusum(x, k: float = 0.5, h: float = 10.0, n0: int = 30) -> pd.DataFrame:
    """Two-sided standardised CUSUM; first alarm marks a mean shift."""
    x = np.asarray(x, dtype=float)
    mu0, sd0 = np.nanmean(x[:n0]), np.nanstd(x[:n0], ddof=1) + 1e-12
    zs = (x - mu0) / sd0
    sp, sn = np.zeros_like(zs), np.zeros_like(zs)
    for i in range(1, len(zs)):
        sp[i] = max(0.0, sp[i - 1] + zs[i] - k)
        sn[i] = max(0.0, sn[i - 1] - zs[i] - k)
    return pd.DataFrame({"x": x, "s_pos": sp, "s_neg": sn, "alarm": (sp > h) | (sn > h)})


def first_alarm(df: pd.DataFrame) -> int | None:
    idx = np.where(df["alarm"].to_numpy())[0]
    return int(idx[0]) if len(idx) else None


def population_stability_index(ref, cur, n_bins: int = 10, eps: float = 1e-4) -> float:
    """PSI with reference-quantile bins. Rule of thumb: <0.1 stable, 0.1-0.25 moderate, >0.25 major shift."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref) + eps
    q = np.histogram(cur, edges)[0] / len(cur) + eps
    return float(np.sum((q - p) * np.log(q / p)))


def ks_drift(ref, cur) -> tuple[float, float]:
    r = stats.ks_2samp(np.asarray(ref, float), np.asarray(cur, float))
    return float(r.statistic), float(r.pvalue)


@dataclass
class DriftMonitor:
    """Streaming monitor over reference-session features (one value per session).

    Defaults (n0=30, EWMA L=4.5, CUSUM h=10) were calibrated by Monte-Carlo (notebook 03):
    with parameters *estimated* from a short in-control window the textbook values
    (L=3, h=5) give 28-40 % false alarms per 100 samples; these give <= 3 %.

    Feed it the *reference* feature stream of each device (e.g. ``ln_Rs0`` and
    ``r_max`` of a standard ethanol exposure). It raises EWMA/CUSUM alarms and
    tells the operator when re-calibration / sensor replacement is required.
    """

    n0: int = 30
    lam: float = 0.2
    ewma_L: float = 4.5
    cusum_k: float = 0.5
    cusum_h: float = 10.0
    history: dict[str, list[float]] = field(default_factory=dict)

    def update(self, values: dict[str, float]) -> dict[str, dict]:
        out = {}
        for name, v in values.items():
            self.history.setdefault(name, []).append(float(v))
            h = self.history[name]
            if len(h) <= self.n0:
                out[name] = {"status": "learning", "n": len(h)}
                continue
            e = ewma_chart(h, self.lam, self.ewma_L, self.n0).iloc[-1]
            c = cusum(h, self.cusum_k, self.cusum_h, self.n0).iloc[-1]
            out[name] = {"status": "DRIFT" if (e["alarm"] or c["alarm"]) else "ok",
                         "ewma_alarm": bool(e["alarm"]), "cusum_alarm": bool(c["alarm"]), "n": len(h)}
        return out


# --------------------------------------------------------------------------- #
# correctors
# --------------------------------------------------------------------------- #
class ReferenceDriftCorrector(BaseEstimator, TransformerMixin):
    """Causal per-device correction from repeated reference sessions.

    Requires columns ``meta__t_hours``, ``meta__device_id`` and ``meta__is_reference``.

    For each device the reference rows (sorted by time) give a trajectory of
    ``ln_Rs0`` and of the reference peak response. At transform time, a row at
    time *t* is corrected with the EWMA of **past** reference rows only
    (no look-ahead), relative to the mean of the first ``n_init`` references:

        ln_Rs0'  = ln_Rs0 − (b_t − b_init)                     (additive)
        r_*'     = r_* / (s_t / s_init)                         (multiplicative sensitivity)
    """

    def __init__(self, response_suffixes=("__r_max", "__r_mean", "__r_end", "__area", "__slope_init",
                                          "__slope_max", "__r_at_10s", "__r_at_20s", "__r_at_40s"),
                 baseline_suffix="__ln_Rs0", n_init: int = 3, halflife_hours: float = 24.0):
        self.response_suffixes = response_suffixes
        self.baseline_suffix = baseline_suffix
        self.n_init = n_init
        self.halflife_hours = halflife_hours

    def fit(self, X: pd.DataFrame, y=None):
        X = pd.DataFrame(X)
        ref = X[X["meta__is_reference"] == 1]
        self.sens_ = sorted({c.split("__")[0] for c in X.columns if c.endswith(self.baseline_suffix)})
        self.traj_ = {}
        for dev, g in ref.groupby("meta__device_id"):
            g = g.sort_values("meta__t_hours")
            if len(g) >= self.n_init:
                self.traj_[dev] = g
        return self

    def _factors(self, dev, t):
        g = self.traj_.get(dev)
        if g is None:
            return None
        past = g[g["meta__t_hours"] <= t]
        if len(past) < self.n_init:
            return None
        init = g.iloc[: self.n_init]
        w = 0.5 ** ((t - past["meta__t_hours"].to_numpy()) / self.halflife_hours)
        w = w / w.sum()
        fac = {}
        for s in self.sens_:
            b_t = float((past[f"{s}{self.baseline_suffix}"].to_numpy() * w).sum())
            b_0 = float(init[f"{s}{self.baseline_suffix}"].mean())
            sc_t = float((past[f"{s}__r_max"].to_numpy() * w).sum())
            sc_0 = float(init[f"{s}__r_max"].mean())
            fac[s] = (b_t - b_0, sc_t / sc_0 if abs(sc_0) > 1e-9 and sc_t / sc_0 > 0.2 else 1.0)
        return fac

    def transform(self, X: pd.DataFrame):
        X = pd.DataFrame(X).copy()
        for i, (dev, t) in enumerate(zip(X["meta__device_id"], X["meta__t_hours"])):
            fac = self._factors(dev, t)
            if fac is None:
                continue
            for s, (db, ds) in fac.items():
                bc = f"{s}{self.baseline_suffix}"
                if bc in X.columns:
                    X.iloc[i, X.columns.get_loc(bc)] -= db
                for suf in self.response_suffixes:
                    c = f"{s}{suf}"
                    if c in X.columns:
                        X.iloc[i, X.columns.get_loc(c)] /= ds
        return X


class ComponentCorrector(BaseEstimator, TransformerMixin):
    """Component Correction: project out the top-``k`` PCs of the reference covariance.

    Fit on reference rows when available (``meta__is_reference``), otherwise on
    all training rows (documented weaker fallback). Leaves ``meta__``/``ENV__`` columns untouched.
    """

    def __init__(self, n_components: int = 1, reference_col: str = "meta__is_reference", min_reference: int = 12):
        self.n_components = n_components
        self.reference_col = reference_col
        self.min_reference = min_reference

    def _cols(self, X):
        return [c for c in X.columns if not c.startswith(("meta__", "ENV__"))]

    def fit(self, X: pd.DataFrame, y=None):
        X = pd.DataFrame(X)
        self.cols_ = self._cols(X)
        ref = X[self.reference_col].to_numpy() == 1 if self.reference_col in X.columns else np.zeros(len(X), bool)
        rows = ref if ref.sum() >= self.min_reference else np.ones(len(X), bool)
        self.used_reference_ = bool(ref.sum() >= self.min_reference)
        A = X.loc[rows, self.cols_].astype(float)
        self.med_ = A.median()
        A = A.fillna(self.med_)
        self.mu_ = A.mean().to_numpy()
        self.sd_ = A.std().replace(0, 1).to_numpy()
        k = min(self.n_components, A.shape[1], A.shape[0] - 1)
        self.pca_ = PCA(n_components=k).fit((A.to_numpy() - self.mu_) / self.sd_)
        return self

    def transform(self, X: pd.DataFrame):
        X = pd.DataFrame(X).copy()
        A = (X[self.cols_].astype(float).fillna(self.med_).to_numpy() - self.mu_) / self.sd_
        V = self.pca_.components_
        A = A - (A @ V.T) @ V
        X[self.cols_] = A * self.sd_ + self.mu_
        return X
