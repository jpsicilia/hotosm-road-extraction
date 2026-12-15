#!/usr/bin/env python3
"""Per-city pixel threshold and (dx, dy) shift of the predicted lines, V1, nested out-of-fold (CPU), Pablo 10 Dec.

    .venv/bin/python scripts/experiments/city_tune.py --out-dir outputs/city_tune

Base: OOF TTA trio, empty if max < 0.4, thr 0.15, no shift. Per city, the threshold (0.125-0.20) and a shift of the
vectorised lines (dx, dy in -0.5 .. +1.0 px, then clipped to the tile frame) are chosen on the 4 training folds of each
outer fold and applied to the held-out fold. Cities are independent (combined~ is a weighted sum of per-city scores),
so each city is tuned on its own. Rule (fixed before running): adopted if nested V1 >= base + 0.003.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import shapely
from shapely import affinity

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from joint_tune import Scorer  # noqa: E402
from roadseg.config import city_of  # noqa: E402
from roadseg.metric import apls_tile, tile_counts, topo_tile  # noqa: E402
from roadseg.predict import load_probs, load_truths, truths_for  # noqa: E402
from roadseg.vectorize import vectorize  # noqa: E402

THRESHOLDS = [0.125, 0.15, 0.175, 0.20]
SHIFTS = [-0.5, 0.0, 0.5, 1.0]
PMAX = 0.4
CONFIGS = list(itertools.product(THRESHOLDS, SHIFTS, SHIFTS))
BASE = (0.15, 0.0, 0.0)


def _tile(args):
    prob, truth, mpp = args
    prob = prob.astype(np.float32)
    empty = prob.max() < PMAX
    out = {}
    for thr in THRESHOLDS:
        g0 = shapely.MultiLineString() if empty else vectorize(prob >= thr, field=prob)
        for dx, dy in itertools.product(SHIFTS, SHIFTS):
            g = g0
            if not g.is_empty and (dx or dy):
                g = shapely.clip_by_rect(affinity.translate(g0, dx, dy), 0, 0, 256, 256)
                parts = [p for p in shapely.get_parts(g) if p.geom_type == "LineString" and p.length > 0]
                g = shapely.MultiLineString(parts) if parts else shapely.MultiLineString()
            c = tile_counts(g, truth, mpp)
            a, t = apls_tile(g, truth, mpp), topo_tile(g, truth, mpp)
            out[(thr, dx, dy)] = (
                c.pred_in,
                c.pred_len,
                c.true_in,
                c.true_len,
                0.0 if a is None else a,
                0.0 if t is None else t,
                g.is_empty,
            )
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", default=os.path.join(ROOT, "outputs", "oof", "rcd_5f_tta.npz"))
    ap.add_argument("--fold-files", default="outputs/tta/rc/tta/resnet34_fold{k}_val_tta.npz")
    ap.add_argument("--train-csv", default=os.path.join(ROOT, "data", "zindi", "Train.csv"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    ids, mpps, probs = load_probs(a.probs)
    pos = {t: k for k, t in enumerate(ids)}
    folds = np.full(len(ids), -1)
    for k in range(5):
        for t in np.load(os.path.join(ROOT, a.fold_files.format(k=k)))["ids"]:
            folds[pos[str(t)]] = k
    cache = os.path.join(a.out_dir, "tiles.pkl")  # our own cache, written by this script (trusted)
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            tiles = pickle.load(f)
    else:
        labels, _ = load_truths(a.train_csv)
        truths = truths_for(ids, labels)
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            tiles = list(ex.map(_tile, ((probs[i], truths[i], mpps[i]) for i in range(len(ids))), chunksize=16))
        with open(cache, "wb") as f:
            pickle.dump(tiles, f)
    del probs
    sc = Scorer(mpps, [t[BASE][3] for t in tiles])
    cities = np.array([city_of(m) for m in mpps])

    def arr(cfg_of_city, idx):
        out = [np.zeros(len(ids)) for _ in range(6)] + [np.zeros(len(ids), bool)]
        for i in idx:
            r = tiles[i][cfg_of_city[cities[i]]]
            for k in range(7):
                out[k][i] = r[k]
        return out[0], out[1], out[2], out[4], out[5], out[6]

    def city_v1(c, cfg, idx):
        """V1 combined~ of one city on tiles idx (Scorer with a single-city selection)."""
        sel = idx[cities[idx] == c]
        return sc.v1(*arr({c: cfg}, sel), sel) if len(sel) else 0.0

    all_idx = np.arange(len(ids))
    nested_cfg_per_fold = {}
    for k in range(5):
        tr = np.flatnonzero(folds != k)
        nested_cfg_per_fold[k] = {c: max(CONFIGS, key=lambda cfg: city_v1(c, cfg, tr)) for c in sorted(set(cities))}
    # Assemble the nested OOF arrays fold by fold.
    parts = [np.zeros(len(ids)) for _ in range(5)] + [np.zeros(len(ids), bool)]
    for k in range(5):
        te = np.flatnonzero(folds == k)
        got = arr(nested_cfg_per_fold[k], te)
        for p, g in zip(parts, got):
            p[te] = g[te]
    nested = sc.v1(*parts, all_idx)
    base = sc.v1(*arr({c: BASE for c in set(cities)}, all_idx), all_idx)
    full_best = {c: max(CONFIGS, key=lambda cfg: city_v1(c, cfg, all_idx)) for c in sorted(set(cities))}
    optimistic = sc.v1(*arr(full_best, all_idx), all_idx)
    report = {
        "base_v1": base,
        "nested_v1": nested,
        "gain": nested - base,
        "adopted": bool(nested - base >= 0.003),
        "chosen_per_fold": {str(k): {c: list(v) for c, v in d.items()} for k, d in nested_cfg_per_fold.items()},
        "best_on_full_oof_optimistic": {c: list(v) for c, v in full_best.items()},
        "optimistic_v1": optimistic,
        "per_city_base_vs_best": {
            c: [city_v1(c, BASE, all_idx), city_v1(c, full_best[c], all_idx)] for c in sorted(set(cities))
        },
    }
    with open(os.path.join(a.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
