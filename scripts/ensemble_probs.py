#!/usr/bin/env python3
"""Average saved probability maps of several models (aligned by tile ID) into one .npz.

    .venv/bin/python scripts/ensemble_probs.py --out outputs/ens_e04_e07/val_probs.npz \
        outputs/probs_e04/val_probs.npz outputs/e07/val_probs.npz

All inputs must hold the same tile IDs (any order); the output keeps the order of the first input.
Score the result with scripts/tune_offline.py like any single model.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from roadseg.predict import load_probs, save_probs  # noqa: E402


def average(paths: list[str]):
    ids, mpps, acc = load_probs(paths[0])
    acc = acc.astype(np.float32)
    for path in paths[1:]:
        other_ids, _, probs = load_probs(path)
        index = {t: i for i, t in enumerate(other_ids)}
        if set(index) != set(ids):
            raise SystemExit(f"{path} does not hold the same tile IDs as {paths[0]}")
        order = np.array([index[t] for t in ids])
        for start in range(0, len(ids), 256):  # in blocks: no full-size float32 temporary copy
            acc[start : start + 256] += probs[order[start : start + 256]].astype(np.float32)
        del probs
    acc /= len(paths)
    return ids, mpps, acc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="probability .npz files (roadseg --save-probs)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if len(a.inputs) < 2:
        raise SystemExit("need at least two inputs")
    ids, mpps, probs = average(a.inputs)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    save_probs(a.out, ids, mpps, list(probs))
    print(f"Wrote {a.out}: {len(ids)} tiles, mean of {len(a.inputs)} models")


if __name__ == "__main__":
    main()
