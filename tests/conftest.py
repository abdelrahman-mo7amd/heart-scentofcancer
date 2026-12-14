import numpy as np
import pandas as pd
import pytest

from scent_of_cancer.mq.features import FeatureConfig
from scent_of_cancer.mq.hardware import HardwareConfig
from scent_of_cancer.mq.pipeline import table_from_frames
from scent_of_cancer.mq.synthetic import synthetic_session
from scent_of_cancer.mq.qc import QCConfig
from scent_of_cancer.config import load_config


@pytest.fixture(scope="session")
def hw():
    return HardwareConfig.from_yaml()


@pytest.fixture(scope="session")
def fcfg():
    return FeatureConfig.from_dict(load_config("mq_array")["features"])


@pytest.fixture(scope="session")
def qccfg():
    return QCConfig.from_dict(load_config("mq_array")["qc"])


def make_cohort(hw, fcfg, n_per_class=25, effect=0.0, n_ref=16, seed=0, balanced_days=True):
    """SYNTHETIC cohort for software tests only (see synthetic.py)."""
    rng = np.random.default_rng(seed)
    frames, meta = [], []
    k = 0
    for i in range(2 * n_per_class):
        label = i % 2
        day = (i // 2) % 5 if balanced_days else (0 if label == 0 else 4)
        sid = f"S{k:04d}"; k += 1
        frames.append(synthetic_session(hw, rng, label, effect, f"P{i:03d}", sid, t0_hours=day * 24 + rng.uniform(0, 8)))
        meta.append({"session_id": sid, "session_type": "subject", "label": label, "site": "A", "operator": "op1"})
    for j in range(n_ref):
        sid = f"S{k:04d}"; k += 1
        frames.append(synthetic_session(hw, rng, 0, 0.0, f"REF{j:03d}", sid, t0_hours=(j % 5) * 24 + rng.uniform(0, 8)))
        meta.append({"session_id": sid, "session_type": "reference", "label": np.nan, "site": "A", "operator": "op1"})
    return frames, table_from_frames(frames, pd.DataFrame(meta), hw, fcfg)
