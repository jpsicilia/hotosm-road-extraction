#!/usr/bin/env python3
"""Write a submission on CPU from saved test probabilities (roadseg.predict --save-probs).

    .venv/bin/python scripts/submission_from_probs.py --probs outputs/probs_e04/test_probs.npz \
        --threshold 0.05 --out outputs/e04_t005/submission.csv [--close-gaps-m X --prune-spurs-m Y]
        [--compare outputs/full1/submission.csv]

Validates the file against Test.csv. --compare reports the share of tiles with identical geometry.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from roadseg.predict import load_probs, vectorize_many  # noqa: E402
from roadseg.submission import check_submission, write_submission  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True)
    ap.add_argument("--threshold", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-csv", default=os.path.join(ROOT, "data", "zindi", "Test.csv"))
    ap.add_argument("--close-gaps-m", type=float, default=0.0)
    ap.add_argument("--prune-spurs-m", type=float, default=0.0)
    ap.add_argument(
        "--empty-if-max-below",
        type=float,
        default=0.0,
        help="declare a tile empty if its maximum probability is below this (0 = off)",
    )
    ap.add_argument("--workers", type=int, default=min(8, (os.cpu_count() or 2) - 1))
    ap.add_argument("--compare", default=None, help="another submission to compare geometries with")
    a = ap.parse_args(argv)

    test_ids = pd.read_csv(a.test_csv)["ID"].tolist()
    ids, mpps, probs = load_probs(a.probs)
    if sorted(ids) != sorted(test_ids):
        raise SystemExit(f"{a.probs} IDs do not match {a.test_csv}")
    t0 = time.time()
    geoms = vectorize_many(list(probs), a.threshold, a.workers, mpps, a.close_gaps_m, a.prune_spurs_m)
    if a.empty_if_max_below > 0:
        from shapely.geometry import MultiLineString

        pmax = probs.reshape(len(probs), -1).max(axis=1)
        geoms = [MultiLineString() if m < a.empty_if_max_below else g for g, m in zip(geoms, pmax)]
        print(f"empty-if-max-below {a.empty_if_max_below}: {(pmax < a.empty_if_max_below).sum()} tiles below")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    write_submission(a.out, ids, geoms, expected_ids=test_ids)
    errors = check_submission(a.out, test_ids)
    sub = pd.read_csv(a.out, keep_default_na=False).set_index("ID")
    print(
        f"{a.out}: threshold {a.threshold}, close_gaps_m {a.close_gaps_m}, prune_spurs_m {a.prune_spurs_m} | "
        f"{time.time() - t0:.0f}s | errors {len(errors)} | rows {len(sub)} | "
        f"empty_if_max_below {a.empty_if_max_below} | non-empty {(sub.geometry != 'MULTILINESTRING EMPTY').mean():.1%}"
    )
    if errors:
        raise SystemExit(f"INVALID submission: {errors[:5]}")
    if a.compare:
        ref = pd.read_csv(a.compare, keep_default_na=False).set_index("ID")
        same = (ref.loc[sub.index, "geometry"] == sub["geometry"]).mean()
        print(f"identical geometry to {a.compare}: {same:.2%}")


if __name__ == "__main__":
    main()
