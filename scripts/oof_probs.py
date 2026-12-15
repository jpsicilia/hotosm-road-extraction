#!/usr/bin/env python3
"""Join the validation probabilities of several folds into one out-of-fold (OOF) .npz.

    .venv/bin/python scripts/oof_probs.py --out outputs/oof/resnet34_5f.npz \
        outputs/probs_e04/val_probs.npz outputs/folds_resnet34/fold{1,2,3,4}/val_probs.npz

The folds must be disjoint; with --train-csv (default data/zindi/Train.csv) they must also cover every
training tile exactly once. Score the result with scripts/tune_offline.py.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from roadseg.predict import load_probs, save_probs  # noqa: E402


def join(paths: list[str]):
    ids, mpps, probs = [], [], []
    for path in paths:
        i, m, p = load_probs(path)
        ids += list(i)
        mpps += list(m)
        probs.append(p)
    if len(set(ids)) != len(ids):
        raise SystemExit("folds overlap: some tile IDs appear in more than one input")
    return ids, mpps, np.concatenate(probs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="val_probs.npz of each fold")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-csv", default=os.path.join(ROOT, "data", "zindi", "Train.csv"))
    ap.add_argument("--no-coverage-check", action="store_true", help="allow a subset of the training tiles")
    a = ap.parse_args(argv)
    ids, mpps, probs = join(a.inputs)
    if not a.no_coverage_check:
        train_ids = set(pd.read_csv(a.train_csv)["ID"])
        if set(ids) != train_ids:
            raise SystemExit(
                f"OOF covers {len(set(ids) & train_ids)} of {len(train_ids)} training tiles "
                f"({len(set(ids) - train_ids)} unknown)"
            )
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    save_probs(a.out, ids, mpps, list(probs))
    print(f"Wrote {a.out}: {len(ids)} tiles from {len(a.inputs)} folds")


if __name__ == "__main__":
    main()
