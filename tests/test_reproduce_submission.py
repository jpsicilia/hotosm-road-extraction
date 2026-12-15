import hashlib
import os
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from conftest import ROOT
from roadseg.predict import save_probs

sys.path.insert(0, os.path.join(ROOT, "scripts"))
import reproduce_submission  # noqa: E402


@pytest.fixture
def config(tmp_path, monkeypatch):
    """Two "models" and three tiles: a road, a road too faint for the empty-tile rule, and nothing."""
    monkeypatch.setattr(os, "cpu_count", lambda: 1)  # no worker processes: forking after torch has threads can hang
    ids = ["ID_1", "ID_2", "ID_3"]
    probs = np.zeros((3, 256, 256), np.float32)
    probs[0, 100:105], probs[1, 100:105] = 0.9, 0.3
    paths = [str(tmp_path / f"model{k}.npz") for k in range(2)]
    for path in paths:
        save_probs(path, ids, [0.2953] * 3, probs)
    pd.DataFrame({"ID": ids}).to_csv(tmp_path / "Test.csv", index=False)
    cfg = {"probs": paths, "threshold": 0.15, "empty_if_max_below": 0.4, "out": str(tmp_path / "out" / "sub.csv")}

    def run(**changes):
        (tmp_path / "config.yaml").write_text(yaml.safe_dump({**cfg, "sha256": "0", **changes}))
        reproduce_submission.main(["--config", str(tmp_path / "config.yaml"), "--test-csv", str(tmp_path / "Test.csv")])

    return cfg, run


def test_writes_submission_and_checks_sha256(config):
    cfg, run = config
    with pytest.raises(SystemExit, match="SHA-256 DIFFERS"):
        run()
    sub = pd.read_csv(cfg["out"]).set_index("ID")["geometry"]
    assert sub["ID_1"] != "MULTILINESTRING EMPTY"
    assert (sub[["ID_2", "ID_3"]] == "MULTILINESTRING EMPTY").all()
    with open(cfg["out"], "rb") as f:
        run(sha256=hashlib.sha256(f.read()).hexdigest())  # same inputs, same file: no error


def test_missing_probabilities_are_listed(config):
    _, run = config
    with pytest.raises(SystemExit, match="nowhere.npz"):
        run(probs=["outputs/nowhere.npz"])
