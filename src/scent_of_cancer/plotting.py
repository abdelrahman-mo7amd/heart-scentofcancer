"""Consistent figure style and saving."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

from .config import FIGURES_DIR


def setup() -> None:
    sns.set_theme(style="whitegrid", context="notebook", palette="colorblind")
    plt.rcParams.update({"figure.dpi": 100, "axes.titleweight": "bold", "figure.autolayout": True})


def savefig(name: str, fig=None) -> str:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    (fig or plt.gcf()).savefig(FIGURES_DIR / f"{name}.png", dpi=140, bbox_inches="tight")
    return str(FIGURES_DIR / f"{name}.png")


def roc_pr_panel(y, score, title: str = "", name: str | None = None):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    fpr, tpr, _ = roc_curve(y, score)
    from sklearn.metrics import roc_auc_score, average_precision_score
    ax[0].plot(fpr, tpr, lw=2, label=f"AUC={roc_auc_score(y, score):.3f}")
    ax[0].plot([0, 1], [0, 1], "k--", lw=1); ax[0].set(xlabel="1 - specificity", ylabel="sensitivity", title=f"ROC {title}"); ax[0].legend()
    p, r, _ = precision_recall_curve(y, score)
    ax[1].plot(r, p, lw=2, label=f"AP={average_precision_score(y, score):.3f}")
    ax[1].axhline(np.mean(y), color="k", ls="--", lw=1, label="prevalence")
    ax[1].set(xlabel="recall", ylabel="precision", title=f"Precision-recall {title}"); ax[1].legend()
    if name:
        savefig(name, fig)
    return fig


def confusion_panel(y, pred, labels=("benign", "malignant"), title: str = "", name: str | None = None):
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=labels, ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(title)
    if name:
        savefig(name, fig)
    return fig


def calibration_panel(y, p, title: str = "", name: str | None = None, n_bins: int = 6):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    fp, mp = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    ax.plot(mp, fp, "o-"); ax.plot([0, 1], [0, 1], "k--")
    ax.set(xlabel="mean predicted probability", ylabel="observed fraction positive", title=f"Calibration {title}")
    if name:
        savefig(name, fig)
    return fig
