#!/usr/bin/env python3
"""Tune threshold x gap closing x spur pruning offline (CPU) on saved validation probabilities.

    .venv/bin/python scripts/tune_offline.py --val-probs outputs/full2/val_probs.npz
    .venv/bin/python scripts/tune_offline.py --val-probs ... --thresholds 0.3,0.35,0.4 \
        --close-gaps-m 0,2,4,6 --prune-spurs-m 0,2,4 --workers 8 --out-csv outputs/tune.csv

The .npz comes from `roadseg.train --save-val-probs` (fold 0, best checkpoint). Reports buffered F1
(the challenge's F1 at 1 m) and the APPROXIMATE APLS~ / TOPO~ / combined~ (metric.py: the official
parameters are not published), per city and weighted to the test mix (92.0 / 4.5 / 3.5).
Fold 0 holds only ~30 Nairobi and ~28 Stellenbosch tiles: their columns are noisy.

The skeleton depends only on the threshold, so each tile is traced once per threshold and every
post-processing combination reuses those traces.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from roadseg.config import CITIES, city_of  # noqa: E402
from roadseg.geometry import parse_wkt  # noqa: E402
from roadseg.metric import apls_tile, tile_counts, topo_tile  # noqa: E402
from roadseg.predict import DEFAULT_THRESHOLDS as TRAIN_THRESHOLDS  # noqa: E402
from roadseg.predict import load_probs, load_truths, summarise_tiles  # noqa: E402
from roadseg.vectorize import finalise, postprocess_lines, trace_lines  # noqa: E402

# The training grid up to 0.60 (0.01-0.04, then steps of 0.05); E04 vs E06 are compared on this grid.
DEFAULT_THRESHOLDS = ",".join(f"{t:.2f}" for t in TRAIN_THRESHOLDS if t <= 0.60 + 1e-9)
DEFAULT_GAPS_M = "0,2,4,6"
DEFAULT_SPURS_M = "0,2,4"


def floats(text: str) -> list[float]:
    return [float(v) for v in text.split(",") if v.strip()]


def score_tile(args):
    """One tile: trace once per threshold, then score every (gap, spur) combination."""
    prob, truth_wkt, mpp, thresholds, combos, topology = args
    prob = prob.astype(np.float32)
    truth = parse_wkt(truth_wkt)
    out = {}
    for thr in thresholds:
        lines = trace_lines(prob >= thr, field=prob)
        for gap, spur in combos:
            pred = finalise(postprocess_lines(lines, mpp, gap, spur))
            r = {"counts": tile_counts(pred, truth, mpp)}
            if topology:
                r["apls"] = apls_tile(pred, truth, mpp)
                r["topo"] = topo_tile(pred, truth, mpp)
            out[thr, gap, spur] = r
    return out


def run_grid(probs, truths, mpps, thresholds, gaps, spurs, topology=True, workers=0) -> pd.DataFrame:
    combos = list(itertools.product(gaps, spurs))
    jobs = [(p, t, m, thresholds, combos, topology) for p, t, m in zip(probs, truths, mpps)]
    if workers and workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            per_tile = list(ex.map(score_tile, jobs, chunksize=4))
    else:
        per_tile = [score_tile(j) for j in jobs]
    rows = []
    for key in per_tile[0] if per_tile else []:
        s = summarise_tiles([t[key] for t in per_tile], mpps, topology)
        row = {
            "threshold": key[0],
            "close_gaps_m": key[1],
            "prune_spurs_m": key[2],
            "f1": s["f1"],
            "precision": s["precision"],
            "recall": s["recall"],
            "f1_mix": s["f1_test_mix"],
        }
        for c in CITIES:
            row[f"f1_{c}"] = s["f1_by_city"].get(c, np.nan)
        if topology:
            row.update(
                apls_approx=s["apls_approx"],
                topo_approx=s["topo_approx"],
                combined_approx=s["combined_approx"],
                combined_mix=s["combined_test_mix"],
            )
            for c in CITIES:
                row[f"apls_{c}"] = s["apls_by_city"].get(c, np.nan)
                row[f"topo_{c}"] = s["topo_by_city"].get(c, np.nan)
                row[f"combined_{c}"] = s["combined_by_city"].get(c, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def report(df: pd.DataFrame, topology: bool, top: int = 15) -> str:
    key = "combined_mix" if topology else "f1_mix"
    cols = ["threshold", "close_gaps_m", "prune_spurs_m", "f1_Freetown", "f1_Nairobi", "f1_Stellenbosch", "f1_mix"]
    if topology:
        cols += [
            "apls_approx",
            "topo_approx",
            "combined_Freetown",
            "combined_Nairobi",
            "combined_Stellenbosch",
            "combined_mix",
        ]
    best = df.sort_values(key, ascending=False)
    base = df[(df.close_gaps_m == 0) & (df.prune_spurs_m == 0)].sort_values(key, ascending=False)
    lines = [
        f"Top {top} by {key} (~ = APPROXIMATE APLS/TOPO, not the official metric):",
        best[cols].head(top).round(4).to_string(index=False),
        "",
        "Best without post-processing (baseline):",
        base[cols].head(1).round(4).to_string(index=False),
    ]
    if len(base):
        gain = best.iloc[0][key] - base.iloc[0][key]
        lines.append(f"\nGain of the best combination over the baseline in {key}: {gain:+.4f}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-probs", required=True, help=".npz from roadseg.train --save-val-probs")
    ap.add_argument("--train-csv", default=os.path.join(ROOT, "data", "zindi", "Train.csv"))
    ap.add_argument("--thresholds", default=DEFAULT_THRESHOLDS)
    ap.add_argument("--close-gaps-m", default=DEFAULT_GAPS_M, help="comma list, 0 = off")
    ap.add_argument("--prune-spurs-m", default=DEFAULT_SPURS_M, help="comma list, 0 = off")
    ap.add_argument("--no-topology", action="store_true", help="F1 only (approx APLS/TOPO cost ~20 ms/tile)")
    ap.add_argument("--workers", type=int, default=min(8, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=0, help="debug: first N tiles only")
    ap.add_argument("--out-csv", default=None, help="full grid as CSV")
    a = ap.parse_args(argv)

    ids, mpps, probs = load_probs(a.val_probs)
    if a.limit:
        ids, mpps, probs = ids[: a.limit], mpps[: a.limit], probs[: a.limit]
    labels, _ = load_truths(a.train_csv)
    missing = [i for i in ids if i not in labels]
    if missing:
        raise SystemExit(f"{len(missing)} IDs not in {a.train_csv} (e.g. {missing[:3]}): not validation probs?")
    truths = [labels[i] for i in ids]
    n_city = pd.Series([city_of(m) for m in mpps]).value_counts().to_dict()
    thresholds, gaps, spurs = floats(a.thresholds), floats(a.close_gaps_m), floats(a.prune_spurs_m)
    topology = not a.no_topology
    print(
        f"{len(ids)} tiles {n_city} | {len(thresholds)} thresholds x {len(gaps)} gaps x {len(spurs)} spurs "
        f"= {len(thresholds) * len(gaps) * len(spurs)} combinations | workers {a.workers}",
        flush=True,
    )
    t0 = time.time()
    df = run_grid(list(probs), truths, mpps, thresholds, gaps, spurs, topology, a.workers)
    print(f"done in {time.time() - t0:.0f}s\n")
    print(report(df, topology))
    if a.out_csv:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_csv)), exist_ok=True)
        df.to_csv(a.out_csv, index=False)
        print(f"\nWrote {a.out_csv} ({len(df)} rows)")
    return df


if __name__ == "__main__":
    main()
