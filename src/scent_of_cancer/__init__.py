"""Scent of Cancer: breath-VOC analysis research framework.

Two clearly separated tracks live in this package:

* ``scent_of_cancer.external``  -- experiments on *public external datasets*
  (S-OH 17-channel MOS e-nose, breast-cancer breath mass spectra). These are
  NOT measurements from the project's MQ sensor array.
* ``scent_of_cancer.mq``        -- the hardware-specific pipeline for the
  project's MQ-2/3/5/7/8/9/135 + BME280 array. It trains only on real, ethically
  approved measurements collected with the physical device.
"""
__version__ = "0.1.0"

from .config import PROJECT_ROOT, load_config  # noqa: F401

import warnings as _w
import pandas as _pd

_w.filterwarnings("ignore", category=_pd.errors.PerformanceWarning)

_w.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)
