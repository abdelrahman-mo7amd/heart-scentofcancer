"""Tiny helper to author notebooks as Python and execute them reproducibly."""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
SETUP = '''import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display, Markdown
from scent_of_cancer.config import DATA_EXTERNAL, METRICS_DIR, MODELS_DIR, FIGURES_DIR, load_config
from scent_of_cancer.plotting import setup, savefig
from scent_of_cancer.utils import seed_everything, save_json, load_json
setup(); seed_everything(42); pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30)
CFG = load_config("default")'''


def build(name: str, cells: list[tuple[str, str]], execute: bool = True, timeout: int = 1500) -> Path:
    nb = nbf.v4.new_notebook()
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    if cells and cells[0][0] == 'md':
        nb.cells.append(nbf.v4.new_markdown_cell(cells[0][1].strip('\n'))); cells = cells[1:]
    nb.cells.append(nbf.v4.new_code_cell(SETUP))
    for kind, src in cells:
        src = src.strip("\n")
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    path = ROOT / "notebooks" / f"{name}.ipynb"
    if execute:
        ExecutePreprocessor(timeout=timeout, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ROOT / "notebooks")}})
    nbf.write(nb, path)
    print("wrote", path, "cells:", len(nb.cells))
    return path
