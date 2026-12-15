#!/usr/bin/env python3
"""Rebuild a submission with one command, on CPU, from the saved test probabilities and a config in configs/.

    .venv/bin/python scripts/reproduce_submission.py --config configs/sub_i.yaml      # or: make submission

Averages the probability files (ensemble_probs.py), writes the CSV (submission_from_probs.py) and compares its SHA-256
with the one in the config. Exits with an error if they differ. Paths in the config are relative to the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import os

import ensemble_probs
import submission_from_probs
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--test-csv", default=os.path.join(ROOT, "data", "zindi", "Test.csv"))
    a = ap.parse_args(argv)
    with open(a.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    probs = [os.path.join(ROOT, p) for p in cfg["probs"]]
    missing = [p for p in [*probs, a.test_csv] if not os.path.exists(p)]
    if missing:
        raise SystemExit("Missing files (see 'Rebuild a submission' in the README):\n" + "\n".join(missing))

    out = os.path.join(ROOT, cfg["out"])
    mean = os.path.join(os.path.dirname(out), "mean_probs.npz")
    ensemble_probs.main([*probs, "--out", mean])
    options = ["--threshold", str(cfg["threshold"]), "--empty-if-max-below", str(cfg["empty_if_max_below"])]
    submission_from_probs.main(["--probs", mean, *options, "--test-csv", a.test_csv, "--out", out])

    with open(out, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()
    if sha256 != cfg["sha256"]:
        raise SystemExit(f"SHA-256 DIFFERS from the config: {sha256}, expected {cfg['sha256']}")
    print(f"SHA-256 matches the config: {sha256}")


if __name__ == "__main__":
    main()
