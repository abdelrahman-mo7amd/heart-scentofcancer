"""BME280-based environmental compensation (fold-safe sklearn transformer).

Model
-----
For every sensor feature ``f_j`` (e.g. ``MQ135__r_max``, ``MQ135__ln_Rs0``)::

    f_j = a_j + b_j · z + ε ,       z = [ΔT, ΔAH, ΔRH·ΔT?, ΔP]   (centred at the reference environment)

and the compensated feature is  ``f_j' = f_j − b_j · (z − z_ref)``.

Two ways to estimate ``b_j`` (both use *training data only*):

``reference`` (preferred)
    fit on reference rows only (blank / humidified clean air / calibration
    exposures). These rows contain **no disease signal**, so the environmental
    response cannot absorb it.
``ancova`` (fallback when no reference sessions exist)
    fit on all training rows with the class label as an additional regressor
    (partial regression); the class column is *not* subtracted. Valid only if
    the label is not perfectly confounded with the environment -- which
    ``mq.pipeline.confounding_report`` checks.

Environment columns are dropped from the output by default (``drop_env=True``).
The S-OH analysis (notebook 03) shows environment alone can reproduce a
headline result via batch confounding, so they must not be free predictors.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge


class EnvironmentalCompensator(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        env_cols=("ENV__T_exp", "ENV__AH_exp", "ENV__P_exp"),
        target_prefix_exclude=("ENV__", "meta__"),
        reference_col: str = "meta__is_reference",
        mode: str = "auto",           # auto | reference | ancova
        min_reference: int = 12,
        alpha: float = 1.0,
        interactions: bool = True,
        drop_env: bool = True,
    ):
        self.env_cols = env_cols
        self.target_prefix_exclude = target_prefix_exclude
        self.reference_col = reference_col
        self.mode = mode
        self.min_reference = min_reference
        self.alpha = alpha
        self.interactions = interactions
        self.drop_env = drop_env

    # -- design matrix ----------------------------------------------------- #
    def _z(self, X: pd.DataFrame) -> np.ndarray:
        cols = [c for c in self.env_cols_used_]
        Z = X[cols].to_numpy(float)
        Z = (Z - self.z_mu_) / self.z_sd_
        if self.interactions and Z.shape[1] >= 2:
            Z = np.column_stack([Z, Z[:, 0] * Z[:, 1]])
        return Z

    def fit(self, X: pd.DataFrame, y=None):
        X = pd.DataFrame(X).copy()
        self.env_cols_used_ = [c for c in self.env_cols if c in X.columns and X[c].notna().all()]
        self.target_cols_ = [
            c for c in X.columns
            if not any(c.startswith(p) for p in self.target_prefix_exclude)
        ]
        if not self.env_cols_used_:
            self.mode_ = "none"
            warnings.warn("EnvironmentalCompensator: no usable BME280 columns; passing data through.")
            return self
        ref = X[self.reference_col].to_numpy() == 1 if self.reference_col in X.columns else np.zeros(len(X), bool)
        if self.mode == "reference" or (self.mode == "auto" and ref.sum() >= self.min_reference):
            if ref.sum() < self.min_reference:
                raise ValueError(f"need >= {self.min_reference} reference rows, got {int(ref.sum())}")
            self.mode_ = "reference"
            fit_rows = ref
        else:
            if y is None:
                raise ValueError("ancova mode needs y")
            self.mode_ = "ancova"
            fit_rows = np.ones(len(X), bool)
        E = X.loc[fit_rows, self.env_cols_used_].to_numpy(float)
        self.z_mu_ = E.mean(0)
        self.z_sd_ = E.std(0) + 1e-9
        self.z_ref_ = np.zeros(len(self.env_cols_used_))  # centred reference environment
        Z = self._z(X.loc[fit_rows])
        self.n_z_ = Z.shape[1]
        coefs = {}
        for c in self.target_cols_:
            yv = X.loc[fit_rows, c].to_numpy(float)
            ok = np.isfinite(yv)
            if ok.sum() < Z.shape[1] + 3:
                coefs[c] = np.zeros(Z.shape[1]); continue
            D = Z[ok]
            if self.mode_ == "ancova":
                D = np.column_stack([D, np.asarray(y)[fit_rows][ok]])
            m = Ridge(alpha=self.alpha).fit(D, yv[ok])
            coefs[c] = m.coef_[: Z.shape[1]]
        self.coef_ = pd.DataFrame(coefs, index=[f"z{i}" for i in range(Z.shape[1])]).T
        return self

    def transform(self, X: pd.DataFrame):
        X = pd.DataFrame(X).copy()
        if self.mode_ == "none":
            return X
        Z = self._z(X)
        for c in self.target_cols_:
            X[c] = X[c].to_numpy(float) - Z @ self.coef_.loc[c].to_numpy()
        if self.drop_env:
            X = X.drop(columns=[c for c in X.columns if c.startswith("ENV__")])
        return X

    def explained_variance(self, X: pd.DataFrame) -> pd.Series:
        """Fraction of each feature's variance explained by the environment model on ``X``."""
        Z = self._z(X)
        out = {}
        for c in self.target_cols_:
            pred = Z @ self.coef_.loc[c].to_numpy()
            v = np.nanvar(X[c].to_numpy(float))
            out[c] = float(np.nanvar(pred) / v) if v > 0 else 0.0
        return pd.Series(out)
