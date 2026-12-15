#!/usr/bin/env python3
"""Joint re-tuning of the vectoriser post-processing in V1, nested out-of-fold (CPU), Pablo 10 Dec.

    .venv/bin/python scripts/experiments/joint_tune.py --out-dir outputs/joint_tune

Grid: pixel threshold x empty-if-max-below x drop connected parts < L m x empty-if-predicted-length < Lt m x gap closing
(max gap px, minimum probability along the bridge). Every tile is vectorised once per threshold; gap closing and the
component filter are applied to the traced lines and scored once per distinct geometry; the two tile-level rules are
applied afterwards on the cached scores. The configuration is chosen on the 4 training folds of each outer fold and
scored on the held-out fold (no leakage), as in E13.
Rule (fixed before running): adopted if nested OOF V1 beats the base (max < 0.4 rule, thr 0.15) by >= 0.003.
V1: a tile with empty truth and empty prediction scores 1 in APLS and TOPO (APPROXIMATE APLS / TOPO).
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
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import diagnose_empty as de  # noqa: E402
from roadseg.config import city_of  # noqa: E402
from roadseg.metric import apls_tile, combined_score, tile_counts, topo_tile, weighted_total  # noqa: E402
from roadseg.predict import load_probs, load_truths, truths_for  # noqa: E402
from roadseg.vectorize import close_gaps, finalise, trace_lines  # noqa: E402

THRESHOLDS = [0.125, 0.15, 0.175, 0.20]
PMAX = [0.30, 0.35, 0.40, 0.45, 0.50]
MIN_COMP_M = [0.0, 5.0, 10.0]
MIN_LEN_M = [0.0, 5.0, 10.0, 20.0]
GAPS = [(0.0, 0.0)] + [(g, p) for g in (12.0, 20.0) for p in (0.0, 0.05, 0.10)]
GEOM_KEYS = list(itertools.product(THRESHOLDS, GAPS, MIN_COMP_M))
BASE = (0.15, 0.40, 0.0, 0.0, (0.0, 0.0))  # thr, pmax, min_comp_m, min_len_m, gap


def _tile(args):
    prob, truth, mpp = args
    prob = prob.astype(np.float32)
    out = {}
    for thr in THRESHOLDS:
        lines = trace_lines(prob >= thr, field=prob)
        for gap in GAPS:
            ll = close_gaps(lines, gap[0], field=prob, min_bridge_prob=gap[1]) if gap[0] > 0 else lines
            g0 = finalise(ll)
            seen = {}
            for L in MIN_COMP_M:
                g = de.drop_short_components(g0, L / mpp)
                key = g.wkb
                if key not in seen:
                    c = tile_counts(g, truth, mpp)
                    seen[key] = (
                        c.pred_in,
                        c.pred_len,
                        c.true_in,
                        c.true_len,
                        apls_tile(g, truth, mpp),
                        topo_tile(g, truth, mpp),
                        g.is_empty,
                        g.length * mpp,
                    )
                out[(thr, gap, L)] = seen[key]
    return float(prob.max()), out


class Scorer:
    """Fast V1 combined~ (test-mix weighted) from per-tile arrays."""

    def __init__(self, mpps, true_len):
        cities = np.array([city_of(m) for m in mpps])
        self.city_idx = {c: np.flatnonzero(cities == c) for c in sorted(set(cities))}
        self.true_len = np.asarray(true_len, dtype=np.float64)
        self.gt_empty = self.true_len == 0

    def v1(self, pin, plen, tin, apls, topo, pempty, idx):
        a = np.where(self.gt_empty & pempty, 1.0, apls)
        t = np.where(self.gt_empty & pempty, 1.0, topo)
        comb = {}
        sel = np.zeros(len(pin), bool)
        sel[idx] = True
        for c, ci in self.city_idx.items():
            ci = ci[sel[ci]]
            if len(ci) == 0:
                continue
            p_len, t_len = plen[ci].sum(), self.true_len[ci].sum()
            prec = pin[ci].sum() / p_len if p_len > 0 else 0.0
            rec = tin[ci].sum() / t_len if t_len > 0 else 0.0
            f = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
            comb[c] = combined_score(f, float(a[ci].mean()), float(t[ci].mean()))
        return weighted_total(comb)


def arrays(tiles, pmax, cfg):
    thr, pm, L, lt, gap = cfg
    r = np.array([t[(thr, gap, L)] for t in tiles], dtype=object)
    pin, plen, tin = (r[:, k].astype(np.float64) for k in range(3))
    apls = np.array([0.0 if v is None else v for v in r[:, 4]])
    topo = np.array([0.0 if v is None else v for v in r[:, 5]])
    pempty = r[:, 6].astype(bool)
    length = r[:, 7].astype(np.float64)
    drop = (~pempty) & ((pmax < pm) | (length < lt))
    pin, plen, tin = np.where(drop, 0, pin), np.where(drop, 0, plen), np.where(drop, 0, tin)
    apls, topo = np.where(drop, 0.0, apls), np.where(drop, 0.0, topo)
    return pin, plen, tin, apls, topo, pempty | drop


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
    assert (folds >= 0).all()
    cache = os.path.join(a.out_dir, "tiles.pkl")  # our own cache, written by this script (trusted)
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            pmax, tiles = pickle.load(f)
    else:
        labels, _ = load_truths(a.train_csv)
        truths = truths_for(ids, labels)
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            res = list(ex.map(_tile, ((probs[i], truths[i], mpps[i]) for i in range(len(ids))), chunksize=16))
        pmax = np.array([r[0] for r in res])
        tiles = [r[1] for r in res]
        with open(cache, "wb") as f:
            pickle.dump((pmax, tiles), f)
    del probs
    true_len = [t[GEOM_KEYS[0]][3] for t in tiles]
    sc = Scorer(mpps, true_len)
    configs = list(itertools.product(THRESHOLDS, PMAX, MIN_COMP_M, MIN_LEN_M, GAPS))
    fold_idx = {k: np.flatnonzero(folds == k) for k in range(5)}
    all_idx = np.arange(len(ids))
    table = np.zeros((len(configs), 6))  # V1 on the full OOF, then per fold
    for n, cfg in enumerate(configs):
        arr = arrays(tiles, pmax, cfg)
        table[n, 0] = sc.v1(*arr, all_idx)
        for k in range(5):
            table[n, 1 + k] = sc.v1(*arr, np.flatnonzero(folds != k))  # training folds of outer fold k
    grid = pd.DataFrame(
        [
            {
                "threshold": c[0],
                "pmax": c[1],
                "min_comp_m": c[2],
                "min_len_m": c[3],
                "gap_px": c[4][0],
                "gap_prob": c[4][1],
            }
            for c in configs
        ]
    )
    grid["v1_oof"] = table[:, 0]
    for k in range(5):
        grid[f"v1_train_excl_fold{k}"] = table[:, 1 + k]
    grid.to_csv(os.path.join(a.out_dir, "grid.csv"), index=False)
    # Nested: per outer fold, choose on its training folds, apply to the held-out fold.
    chosen = []
    pin, plen, tin, apls, topo, pempty = (np.zeros(len(ids)) for _ in range(6))
    pempty = pempty.astype(bool)
    for k in range(5):
        n = int(np.argmax(table[:, 1 + k]))
        cfg = configs[n]
        chosen.append(
            {
                "fold": k,
                **grid.iloc[n][["threshold", "pmax", "min_comp_m", "min_len_m", "gap_px", "gap_prob"]].to_dict(),
                "train_v1": float(table[n, 1 + k]),
            }
        )
        arr = arrays(tiles, pmax, cfg)
        te = fold_idx[k]
        for dst, src in zip((pin, plen, tin, apls, topo, pempty), arr):
            dst[te] = src[te]
    nested = sc.v1(pin, plen, tin, apls, topo, pempty, all_idx)
    base = sc.v1(*arrays(tiles, pmax, BASE), all_idx)
    best = grid.iloc[int(np.argmax(table[:, 0]))]
    report = {
        "base_v1": base,
        "nested_v1": nested,
        "gain": nested - base,
        "adopted": bool(nested - base >= 0.003),
        "chosen_per_fold": chosen,
        "best_on_full_oof_optimistic": best.to_dict(),
    }
    with open(os.path.join(a.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1, default=float)
    print(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
