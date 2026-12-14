import pandas as pd
from scent_of_cancer.mq.collection import SessionRecorder, parse_data_line, run_timeline, validate_session_frame
from scent_of_cancer.mq.synthetic import synthetic_session
import numpy as np


def _lines(df):
    for _, r in df.iterrows():
        yield ("DATA,%d,%s,%.2f,%.2f,%.1f" % (r.elapsed_seconds * 1000,
               ",".join(str(int(r[f"raw_{s}"])) for s in ["MQ2","MQ3","MQ5","MQ7","MQ8","MQ9","MQ135"]),
               r.ambient_temperature_C, r.ambient_relative_humidity_pct, r.ambient_pressure_Pa_optional))


def test_parse_rejects_corrupt_lines():
    assert parse_data_line("garbage") is None
    assert parse_data_line("DATA,1,2,3") is None
    assert parse_data_line("DATA,1,a,3,4,5,6,7,8,9,10,11") is None
    assert parse_data_line("DATA,1000,1,2,3,4,5,6,7,23.5,40.1,101300")["T_C"] == 23.5


def test_record_replay_roundtrip(hw, tmp_path):
    df = synthetic_session(hw, np.random.default_rng(0))
    stream = list(_lines(df)); stream.insert(10, "#META,fw=1"); stream.insert(20, "DATA,broken")
    rec = SessionRecorder("PSEUDO_001", "SESS_001", "DEV1", "ARR1", "CAL1", 30.0)
    run_timeline(stream, rec, [("baseline", 90), ("exposure", 90), ("recovery", 120)])
    out = rec.to_frame()
    assert len(out) == 300 and rec.n_dropped == 2
    assert out["phase"].value_counts().to_dict() == {"baseline": 90, "exposure": 90, "recovery": 120}
    assert validate_session_frame(out) == []
    assert rec.save(tmp_path).exists()


def test_schema_rejects_identifiable_code(hw):
    df = synthetic_session(hw, np.random.default_rng(0), participant="John Smith")
    assert any("pseudonymous" in e for e in validate_session_frame(df))
