#!/usr/bin/env python3
"""Coarse grid of ensemble weights (steps of 0.1, summing to 1) on out-of-fold probabilities.

    .venv/bin/python scripts/weight_search.py --threshold 0.05 --out-csv outputs/oof/weights_t005.csv \
        resnet34=outputs/oof/resnet34_5f.npz convnext=outputs/oof/convnext_5f.npz dinov2=outputs/oof/dinov2_5f.npz

Each combination is scored with the APPROXIMATE combined score (0.5 F1 + 0.3 APLS~ + 0.2 TOPO~) weighted
to the test city mix, at one fixed threshold. Inputs are aligned by tile ID.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from roadseg.predict import load_probs, load_truths, score_threshold, truths_for  # noqa: E402


def weight_grid(n: int, step: float = 0.1) -> list[tuple[float, ...]]:
    """All weight vectors of length n on a grid of `step` that sum to 1 (zeros allowed)."""
    k = round(1 / step)
    return [tuple(c / k for c in combo) for combo in itertools.product(range(k + 1), repeat=n) if sum(combo) == k]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="name=path.npz")
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument(
        "--thresholds", default=None, help="comma list: score every weight vector at each (overrides --threshold)"
    )
    ap.add_argument(
        "--with-equal",
        action="store_true",
        help="also score the exact equal weights (1/n each, not on the grid for n = 3) as reference",
    )
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--train-csv", default=os.path.join(ROOT, "data", "zindi", "Train.csv"))
    ap.add_argument("--workers", type=int, default=min(8, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    names, arrays = [], []
    ids0 = mpps0 = None
    for spec in a.models:
        name, path = spec.split("=", 1)
        ids, mpps, probs = load_probs(path)
        if ids0 is None:
            ids0, mpps0 = list(ids), list(mpps)
            arrays.append(probs)
        else:
            pos = {t: i for i, t in enumerate(ids)}
            if set(pos) != set(ids0):
                raise SystemExit(f"{name}: tile IDs differ from {names[0]}")
            arrays.append(probs[[pos[t] for t in ids0]])
        names.append(name)
    labels, _ = load_truths(a.train_csv)
    truths = truths_for(ids0, labels)
    thresholds = [float(t) for t in a.thresholds.split(",")] if a.thresholds else [a.threshold]
    grid = weight_grid(len(names), a.step)
    if a.with_equal:
        grid = [tuple(1 / len(names) for _ in names)] + grid
    rows = []
    for w in grid:
        probs = [sum(wi * arr[j].astype(np.float32) for wi, arr in zip(w, arrays) if wi) for j in range(len(ids0))]
        for thr in thresholds:
            t0 = time.time()
            r = score_threshold(probs, truths, mpps0, thr, workers=a.workers, topology=True)
            row = {
                **{f"w_{n}": wi for n, wi in zip(names, w)},
                "threshold": thr,
                "combined_mix": r["combined_test_mix"],
                "f1_mix": r["f1_test_mix"],
                "apls_approx": r["apls_approx"],
                "topo_approx": r["topo_approx"],
            }
            rows.append(row)
            print(
                " ".join(f"{n}={wi:.2f}" for n, wi in zip(names, w)),
                f"thr {thr:.3f}",
                f"comb {row['combined_mix']:.4f} F1 {row['f1_mix']:.4f} ({time.time() - t0:.0f}s)",
                flush=True,
            )
        del probs
        pd.DataFrame(rows).to_csv(a.out_csv, index=False)
    df = pd.DataFrame(rows).sort_values("combined_mix", ascending=False)
    print(df.head(10).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
