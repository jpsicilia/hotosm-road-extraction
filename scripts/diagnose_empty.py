#!/usr/bin/env python3
"""Diagnosis of empty / non-empty tiles and tile-level post-processing on out-of-fold probabilities.

    .venv/bin/python scripts/diagnose_empty.py --probs outputs/oof/rcd_5f_tta.npz --out-dir outputs/diag_empty

1. Every tile is vectorised once per threshold; for each minimum component length L (metres; connected parts of the
   predicted graph shorter than L are dropped) it is scored once (buffered-F1 counts, APPROXIMATE APLS / TOPO).
2. Tile-level rules are applied on those cached scores without re-scoring: a tile is declared empty if its maximum
   probability is < p or its predicted length (after the L filter) is < Lt metres. An empty prediction scores
   pred_len 0 and APLS/TOPO 0 when the truth has roads, "both empty" otherwise.
3. Groups (truth empty / prediction empty), the loss of each group against a perfect prediction, and oracles.

Two conventions for tiles where truth and prediction are both empty (the official one is NOT published):
  V0 = ours (metric.py): such tiles are skipped in APLS / TOPO (they count for nothing);
  V1 = hypothesis: such tiles score 1 in APLS and TOPO (SpaceNet-style "both empty = perfect").
F1 is micro over lengths in both: an empty tile adds nothing to it.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import MultiLineString

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from roadseg.config import city_of  # noqa: E402
from roadseg.metric import LengthCounts, apls_tile, combined_score, tile_counts, topo_tile, weighted_total  # noqa: E402
from roadseg.predict import load_probs, load_truths, truths_for  # noqa: E402
from roadseg.vectorize import vectorize  # noqa: E402


def drop_short_components(geom, min_len_px: float):
    """Drop connected groups of lines (touching each other) whose total length is < min_len_px."""
    if geom.is_empty or min_len_px <= 0:
        return geom
    parts = list(shapely.get_parts(geom))
    parent = list(range(len(parts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tree = shapely.STRtree(parts)
    for i, p in enumerate(parts):
        for j in tree.query(p, predicate="intersects"):
            a, b = find(i), find(int(j))
            if a != b:
                parent[a] = b
    total: dict[int, float] = {}
    for i, p in enumerate(parts):
        total[find(i)] = total.get(find(i), 0.0) + p.length
    kept = [p for i, p in enumerate(parts) if total[find(i)] >= min_len_px]
    return MultiLineString(kept) if kept else MultiLineString()


def _tile(args):
    prob, truth, mpp, thresholds, lengths_m = args
    prob = prob.astype(np.float32)
    out = {"pmax": float(prob.max()), "gt_empty": truth.is_empty, "rows": {}}
    for thr in thresholds:
        pred = vectorize(prob >= thr, field=prob)
        prev = None
        for L in lengths_m:
            g = drop_short_components(pred, L / mpp)
            if prev is not None and g.equals(prev[0]):
                r = prev[1]
            else:
                c = tile_counts(g, truth, mpp)
                r = {
                    "counts": (c.pred_in, c.pred_len, c.true_in, c.true_len),
                    "apls": apls_tile(g, truth, mpp),
                    "topo": topo_tile(g, truth, mpp),
                    "pred_empty": g.is_empty,
                    "len_m": g.length * mpp,
                }
            out["rows"][(thr, L)] = r
            prev = (g, r)
    return out


def score(rows, mpps, gt_empty, convention: str) -> dict:
    """Combined~ etc. weighted to the test mix, from per-tile results. rows: list of dict per tile."""
    per_city: dict[str, LengthCounts] = {}
    apls: dict[str, list] = {}
    topo: dict[str, list] = {}
    for r, m, ge in zip(rows, mpps, gt_empty):
        c = city_of(m)
        per_city.setdefault(c, LengthCounts())
        per_city[c] += LengthCounts(*r["counts"])
        a, t = r["apls"], r["topo"]
        if ge and r["pred_empty"]:
            a = t = 1.0 if convention == "V1" else None
        apls.setdefault(c, []).append(a)
        topo.setdefault(c, []).append(t)

    def mean(v):
        return float(np.mean([x for x in v if x is not None])) if any(x is not None for x in v) else 0.0

    f1 = {c: v.f1 for c, v in per_city.items()}
    comb = {c: combined_score(f1[c], mean(apls[c]), mean(topo[c])) for c in f1}
    all_counts = LengthCounts()
    for v in per_city.values():
        all_counts += v
    return {
        "combined_mix": weighted_total(comb),
        "f1_mix": weighted_total(f1),
        "apls_mix": weighted_total({c: mean(apls[c]) for c in f1}),
        "topo_mix": weighted_total({c: mean(topo[c]) for c in f1}),
    }


def empty_row(r, true_len):
    return {
        "counts": (0.0, 0.0, 0.0, true_len),
        "apls": None if true_len == 0 else 0.0,
        "topo": None if true_len == 0 else 0.0,
        "pred_empty": True,
        "len_m": 0.0,
    }


def perfect_row(true_len):
    if true_len == 0:
        return empty_row(None, 0.0)
    return {
        "counts": (true_len, true_len, true_len, true_len),
        "apls": 1.0,
        "topo": 1.0,
        "pred_empty": False,
        "len_m": None,
    }


def apply_rules(tiles, key, p, lt_m):
    out = []
    for t in tiles:
        r = t["rows"][key]
        if not r["pred_empty"] and (t["pmax"] < p or r["len_m"] < lt_m):
            r = empty_row(r, r["counts"][3])
        out.append(r)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True)
    ap.add_argument("--train-csv", default=os.path.join(ROOT, "data", "zindi", "Train.csv"))
    ap.add_argument("--thresholds", default="0.10,0.125,0.15,0.175,0.20")
    ap.add_argument("--min-comp-m", default="0,5,10,20,40")
    ap.add_argument("--pmax", default="0,0.3,0.4,0.5,0.6")
    ap.add_argument("--min-len-m", default="0,5,10,20,40")
    ap.add_argument("--base-threshold", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    thresholds = [float(x) for x in a.thresholds.split(",")]
    lengths = [float(x) for x in a.min_comp_m.split(",")]
    ids, mpps, probs = load_probs(a.probs)
    if a.limit:
        ids, mpps, probs = ids[: a.limit], mpps[: a.limit], probs[: a.limit]
    labels, _ = load_truths(a.train_csv)
    truths = truths_for(ids, labels)
    jobs = ((probs[i], truths[i], mpps[i], thresholds, lengths) for i in range(len(ids)))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        tiles = list(ex.map(_tile, jobs, chunksize=16))
    gt_empty = [t["gt_empty"] for t in tiles]
    os.makedirs(a.out_dir, exist_ok=True)
    report = {"tiles": len(ids), "gt_empty": int(sum(gt_empty))}

    # 1-2. Groups and oracles at the base threshold, no post-processing.
    base = (a.base_threshold, 0.0)
    rows = [t["rows"][base] for t in tiles]
    groups = {"EE": [], "EN": [], "NE": [], "NN": []}
    for i, (t, r) in enumerate(zip(tiles, rows)):
        groups[("E" if t["gt_empty"] else "N") + ("E" if r["pred_empty"] else "N")].append(i)
    report["groups"] = {g: len(v) for g, v in groups.items()}
    for conv in ("V0", "V1"):
        actual = score(rows, mpps, gt_empty, conv)
        res = {"actual": actual}
        for g in ("EN", "NE", "NN"):
            fixed = list(rows)
            for i in groups[g]:
                fixed[i] = perfect_row(rows[i]["counts"][3])
            s = score(fixed, mpps, gt_empty, conv)
            res[f"oracle_{g}"] = s | {"gain": s["combined_mix"] - actual["combined_mix"]}
        everything = [perfect_row(r["counts"][3]) for r in rows]
        res["oracle_all"] = score(everything, mpps, gt_empty, conv)
        report[conv] = res

    # 3. Post-processing grid (thresholds x L x p x Lt).
    grid = []
    for thr, L in itertools.product(thresholds, lengths):
        for p, lt in itertools.product(
            [float(x) for x in a.pmax.split(",")], [float(x) for x in a.min_len_m.split(",")]
        ):
            r = apply_rules(tiles, (thr, L), p, lt)
            row = {
                "threshold": thr,
                "min_comp_m": L,
                "pmax": p,
                "min_len_m": lt,
                "pred_empty": int(sum(x["pred_empty"] for x in r)),
            }
            for conv in ("V0", "V1"):
                s = score(r, mpps, gt_empty, conv)
                row.update({f"{k}_{conv}": v for k, v in s.items()})
            grid.append(row)
    pd.DataFrame(grid).to_csv(os.path.join(a.out_dir, "grid.csv"), index=False)
    with open(os.path.join(a.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
