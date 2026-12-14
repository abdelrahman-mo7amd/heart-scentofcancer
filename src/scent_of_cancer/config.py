"""Project paths and YAML configuration loading."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _find_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "pyproject.toml").exists() and (parent / "configs").exists():
            return parent
    return Path.cwd()


PROJECT_ROOT: Path = _find_root()
DATA_EXTERNAL: Path = PROJECT_ROOT / "data" / "external"
DATA_MQ: Path = PROJECT_ROOT / "data" / "mq_sensor"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
METRICS_DIR: Path = REPORTS_DIR / "metrics"


def load_config(name: str = "default") -> dict[str, Any]:
    """Load ``configs/<name>.yaml`` (or an explicit path)."""
    path = Path(name)
    if not path.suffix:
        path = PROJECT_ROOT / "configs" / f"{name}.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
