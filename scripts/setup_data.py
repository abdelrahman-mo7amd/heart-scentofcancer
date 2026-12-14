#!/usr/bin/env python
"""Unpack prepared_data.zip into data/external and verify SHA-256 checksums."""
import argparse
import hashlib
import zipfile
from pathlib import Path

from scent_of_cancer.config import DATA_EXTERNAL

ap = argparse.ArgumentParser(); ap.add_argument("zip_path"); a = ap.parse_args()
DATA_EXTERNAL.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(a.zip_path) as z:
    for m in z.infolist():
        if m.is_dir() or m.filename.endswith(".ipynb"): continue
        (DATA_EXTERNAL / Path(m.filename).name).write_bytes(z.read(m))
bad = 0
for line in open(DATA_EXTERNAL / "CHECKSUMS.sha256"):
    d, f = line.split()
    ok = hashlib.sha256((DATA_EXTERNAL / f).read_bytes()).hexdigest() == d
    bad += not ok; print(("OK   " if ok else "FAIL ") + f)
raise SystemExit(1 if bad else 0)
