"""S-OH public dataset: 17-channel MOS e-nose + auxiliary sensors (NOT the MQ array).

``enose_R1..R17`` are the source dataset's own sensor channels and are never
relabelled as MQ sensors. ``enose_temperature_*`` (constant 10000) and
``enose_humidity_*`` (constant 44) are placeholders and are excluded.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATA_EXTERNAL

R_CHANNELS = [f"enose_R{i}" for i in range(1, 18)]
SUMMARY_SUFFIXES = ["Mean", "Std", "Min", "Max", "Base_Mean", "Exp_Mean", "Rec_Mean", "Delta_Exp_Base"]
BME_VARS = ["bme280_temperature", "bme280_humidity", "bme280_pressure"]
AUX_VARS = ["ZE03", "MHZ14", "ZE08"]   # target gases are NOT documented in the supplied files


def load_soh(data_dir: str | Path = DATA_EXTERNAL) -> pd.DataFrame:
    df = pd.read_csv(Path(data_dir) / "soh_patient_level_features.csv")
    df["y_c34"] = (df["Diagnosis_Code"] == "C34").astype(int)
    df["week"] = df["Metadata_Week"].astype(int)
    df["site"] = df["Metadata_Site"]
    df["male"] = (df["Gender_metadata"] == "male").astype(int)
    df["datetime"] = pd.to_datetime(df["Metadata_Datetime"])
    df["t_days"] = (df["datetime"] - df["datetime"].min()).dt.total_seconds() / 86400.0
    df["hour_of_day"] = df["datetime"].dt.hour + df["datetime"].dt.minute / 60
    assert df["Patient_ID"].is_unique and not df["diagnosis_conflict"].any()
    return df


def _cols(vars_: list[str], suffixes: list[str], df: pd.DataFrame) -> list[str]:
    return [f"{v}_{s}" for v in vars_ for s in suffixes if f"{v}_{s}" in df.columns]


def fractional_response(df: pd.DataFrame, eps_quantile: float = 0.5) -> pd.DataFrame:
    """Drift-robust relative response ``(Exp-Base)/(Base+k)``.

    S-OH channels are clipped at zero (many baselines are 0), so a plain ratio is
    undefined. ``k`` is the per-channel median baseline of the *whole table*; this
    is a fixed unsupervised constant (no labels) and mild, documented, leakage-free.
    """
    out = {}
    for r in R_CHANNELS:
        base, exp = df[f"{r}_Base_Mean"], df[f"{r}_Exp_Mean"]
        k = max(float(base.quantile(eps_quantile)), 1.0)
        out[f"{r}_frac"] = (exp - base) / (base + k)
    return pd.DataFrame(out, index=df.index)


def feature_sets(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    fs = {
        "R: all 8 summaries (136)": df[_cols(R_CHANNELS, SUMMARY_SUFFIXES, df)],
        "R: clean-air baseline only": df[_cols(R_CHANNELS, ["Base_Mean"], df)],
        "R: exposure mean": df[_cols(R_CHANNELS, ["Exp_Mean"], df)],
        "R: delta (Exp-Base)": pd.DataFrame({f"{r}_delta": df[f"{r}_Exp_Mean"] - df[f"{r}_Base_Mean"] for r in R_CHANNELS}),
        "R: fractional response": fractional_response(df),
        "BME280 (T, RH, P) only": df[_cols(BME_VARS, ["Mean", "Base_Mean", "Exp_Mean", "Rec_Mean"], df)],
        "aux gas modules only": df[_cols(AUX_VARS, SUMMARY_SUFFIXES, df)],
        "age + sex only": df[["Age_metadata", "male"]],
        "recording time only": df[["t_days"]],
        "week + site only": pd.DataFrame({"week": df["week"], "site": (df["site"] == "SiteB").astype(int)}),
    }
    return fs


def batch_center(X: pd.DataFrame, batch: np.ndarray) -> pd.DataFrame:
    """Unsupervised per-batch robust centring: (x - median_b) / IQR_b.

    NOTE: if a batch contains a single class (e.g. S-OH week 11 is 100 % C34) the
    batch effect is not identifiable and centring removes the class signal too.
    """
    X = X.astype(float).copy()
    batch = np.asarray(batch)
    for b in np.unique(batch):
        m = batch == b
        med = X[m].median()
        iqr = (X[m].quantile(0.75) - X[m].quantile(0.25)).replace(0, 1.0)
        X.loc[m] = ((X[m] - med) / iqr).to_numpy()
    return X


def confound_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-week class composition (shows where batch and label are confounded)."""
    t = df.groupby("week")["y_c34"].agg(n="count", n_c34="sum")
    t["c34_fraction"] = t["n_c34"] / t["n"]
    t["has_both_classes"] = (t["n_c34"] > 0) & (t["n_c34"] < t["n"])
    return t


def controlled_lowo_eval(X: pd.DataFrame, y, week, make_model, n_boot: int = 500, seed: int = 0) -> dict:
    """Leave-one-week-out training; evaluation ONLY on same-week (positive, negative) pairs.

    Returns the within-week AUC with a bootstrap CI and the within-week
    permutation-null mean/sd, so a value indistinguishable from the null can be
    called what it is.
    """
    from ..validation import (cluster_bootstrap, leave_one_group_out_oof, permutation_pvalue,
                              within_stratum_auc, within_stratum_permutation_null)
    y, week = np.asarray(y), np.asarray(week)
    fp = lambda Xtr, ytr, Xte, tr: make_model().fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    oof = leave_one_group_out_oof(fp, X, y, week)
    auc, pairs = within_stratum_auc(y, oof, week)
    ids = np.arange(len(y))
    _, lo, hi = cluster_bootstrap(lambda a, b, c: within_stratum_auc(a, b, c)[0], [y, oof, week], ids, n_boot, seed)
    null = within_stratum_permutation_null(y, oof, week, 300, seed)
    return {"within_week_auc": auc, "ci_lo": lo, "ci_hi": hi, "pairs": pairs, "null_mean": float(null.mean()),
            "null_sd": float(null.std()), "perm_p": permutation_pvalue(auc, null), "oof": oof}
