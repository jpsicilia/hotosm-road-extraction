#!/usr/bin/env python3
"""Vectorise whole train mosaics instead of single tiles (out-of-fold), then clip back to tiles and score per tile.

    .venv/bin/python scripts/experiments/mosaic_vectorize.py --probs outputs/oof/rcd_5f_tta.npz --out-dir outputs/mosaic_vec

Hypothesis (Pablo, 10 Dec): tracing each 256 px tile alone cuts roads at the tile borders (the skeleton stops short of
the edge, short pieces near the border are dropped), which costs APLS / TOPO. Here the probabilities of every mosaic
of `data/derived/train_mosaic.csv` (built from train labels; a mosaic is wholly inside one validation fold, so the
out-of-fold probabilities of its tiles come from the same fold models) are pasted on one canvas, traced once, and
the lines are clipped to each tile frame (the labels are OSM lines clipped the same way). Tiles outside any mosaic
are traced alone in both modes.

Options (each config is one combination): threshold, simplify tolerance (px), gap closing (max gap px with a minimum
probability along the bridge), dropping connected parts shorter than L metres (measured on the whole mosaic in
mosaic mode), and zeroing the probability on no-data pixels (RGB all 0). Scores: buffered-F1 counts, APPROXIMATE
APLS / TOPO per tile, combined~ to the test mix, both empty-tile conventions (V0 ours, V1 both-empty = 1; see
scripts/diagnose_empty.py).
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import shapely
from PIL import Image
from shapely.geometry import LineString, MultiLineString

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from roadseg.metric import apls_tile, tile_counts, topo_tile  # noqa: E402
from roadseg.predict import load_probs, load_truths  # noqa: E402
from roadseg.geometry import parse_wkt  # noqa: E402
from roadseg.vectorize import MIN_COMPONENT_PIXELS, close_gaps, finalise, trace_lines  # noqa: E402

_spec = importlib.util.spec_from_file_location("diagnose_empty", os.path.join(ROOT, "scripts", "diagnose_empty.py"))
de = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(de)
TILE = 256


def layouts(mosaic_csv: str, ids: list[str]) -> list[list[tuple[str, int, int]]]:
    """Groups of (ID, col, row) with col/row >= 0; tiles not in a mosaic are their own 1 x 1 group."""
    m = pd.read_csv(mosaic_csv).set_index("ID")
    present = set(ids)
    groups, done = [], set()
    clustered = m.dropna(subset=["cluster"])
    for _, g in clustered[clustered.index.isin(present)].groupby("cluster"):
        c0, r0 = int(g["col"].min()), int(g["row"].min())
        groups.append([(i, int(c) - c0, int(r) - r0) for i, c, r in zip(g.index, g["col"], g["row"])])
        done.update(g.index)
    groups += [[(i, 0, 0)] for i in ids if i not in done]
    return groups


def clip_to_tile(geom, col: int, row: int):
    x0, y0 = col * TILE, row * TILE
    if geom.is_empty:
        return MultiLineString()
    part = shapely.clip_by_rect(geom, x0, y0, x0 + TILE, y0 + TILE)
    lines = [
        LineString(np.asarray(p.coords) - (x0, y0))
        for p in shapely.get_parts(part)
        if p.geom_type == "LineString" and p.length > 0
    ]
    return finalise(lines)  # per-tile vertex cap, as in a submission


def trace_group(canvas, thr, simplify, gap_px, gap_prob, min_len_px):
    lines = trace_lines(canvas >= thr, MIN_COMPONENT_PIXELS, simplify, True, canvas)
    if gap_px > 0:
        lines = close_gaps(lines, gap_px, field=canvas, min_bridge_prob=gap_prob)
    g = MultiLineString(lines) if lines else MultiLineString()
    if min_len_px > 0:
        g = de.drop_short_components(g, min_len_px)
    return g


def _job(args):
    members, probs, nodata, truths, mpps, configs, mosaic = args
    if not mosaic and len(members) > 1:
        raise ValueError("tile mode gets single tiles")
    ncol = max(c for _, c, _ in members) + 1
    nrow = max(r for _, _, r in members) + 1
    base = np.zeros((nrow * TILE, ncol * TILE), np.float32)
    nd = np.zeros_like(base, dtype=bool)
    for (i, c, r), p, z in zip(members, probs, nodata):
        base[r * TILE : (r + 1) * TILE, c * TILE : (c + 1) * TILE] = p
        if z is not None:
            nd[r * TILE : (r + 1) * TILE, c * TILE : (c + 1) * TILE] = z
    mpp = float(np.median(mpps))
    out = {}
    traced = {}
    for cfg in configs:
        thr, simplify, (gap_px, gap_prob), min_len_m, zero_nodata = cfg
        canvas = np.where(nd, 0.0, base).astype(np.float32) if zero_nodata else base
        key = (thr, simplify, gap_px, gap_prob, min_len_m, zero_nodata)
        if key not in traced:
            traced[key] = trace_group(canvas, thr, simplify, gap_px, gap_prob, min_len_m / mpp)
        g = traced[key]
        res = []
        for (i, c, r), truth, m in zip(members, truths, mpps):
            t = clip_to_tile(g, c, r)
            cnt = tile_counts(t, truth, m)
            res.append(
                {
                    "counts": (cnt.pred_in, cnt.pred_len, cnt.true_in, cnt.true_len),
                    "apls": apls_tile(t, truth, m),
                    "topo": topo_tile(t, truth, m),
                    "pred_empty": t.is_empty,
                }
            )
        out[cfg] = res
    return [i for i, _, _ in members], out


def nodata_mask(images_dir: str, tid: str):
    a = np.asarray(Image.open(os.path.join(images_dir, f"{tid}.png")).convert("RGB"))
    z = (a == 0).all(axis=2)
    return z if z.any() else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True)
    ap.add_argument("--train-csv", default=os.path.join(ROOT, "data", "zindi", "Train.csv"))
    ap.add_argument("--mosaic-csv", default=os.path.join(ROOT, "data", "derived", "train_mosaic.csv"))
    ap.add_argument("--images", default=os.path.join(ROOT, "data", "img_train", "zindi", "images"))
    ap.add_argument("--base-thresholds", default="0.10,0.125,0.15,0.175,0.20")
    ap.add_argument("--grid-thresholds", default="0.125,0.15,0.175")
    ap.add_argument("--simplify", default="0.6,0.35")
    ap.add_argument("--gaps", default="0:0,12:0.05,20:0.05", help="max_gap_px:min_bridge_prob, 0 = off")
    ap.add_argument("--min-len-m", default="0,10")
    ap.add_argument("--nodata", default="0,1")
    ap.add_argument("--modes", default="tile,mosaic")
    ap.add_argument("--one-factor", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit-groups", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    ids, mpps, probs = load_probs(a.probs)
    pos = {t: k for k, t in enumerate(ids)}
    labels, _ = load_truths(a.train_csv)

    def floats(s):
        return [float(x) for x in s.split(",")]

    gaps = [tuple(float(v) for v in g.split(":")) for g in a.gaps.split(",")]
    configs = {(t, 0.6, (0.0, 0.0), 0.0, 0) for t in floats(a.base_thresholds)}
    if a.one_factor:  # the base plus one option changed at a time (simplify, gap, min length, no-data)
        for t in floats(a.grid_thresholds):
            configs |= {(t, s, (0.0, 0.0), 0.0, 0) for s in floats(a.simplify)}
            configs |= {(t, 0.6, g, 0.0, 0) for g in gaps}
            configs |= {(t, 0.6, (0.0, 0.0), L, 0) for L in floats(a.min_len_m)}
            configs |= {(t, 0.6, (0.0, 0.0), 0.0, int(z)) for z in a.nodata.split(",")}
    else:
        configs |= set(
            itertools.product(
                floats(a.grid_thresholds),
                floats(a.simplify),
                gaps,
                floats(a.min_len_m),
                [int(x) for x in a.nodata.split(",")],
            )
        )
    configs = sorted(configs)
    print(f"{len(configs)} configs x modes {a.modes}", flush=True)
    rows = []
    os.makedirs(a.out_dir, exist_ok=True)
    for mode in a.modes.split(","):
        groups = layouts(a.mosaic_csv, ids) if mode == "mosaic" else [[(i, 0, 0)] for i in ids]
        if a.limit_groups:
            groups = groups[: a.limit_groups]

        def jobs():
            for gm in groups:
                yield (
                    gm,
                    [probs[pos[i]] for i, _, _ in gm],
                    [nodata_mask(a.images, i) for i, _, _ in gm],
                    [parse_wkt(labels[i]) for i, _, _ in gm],
                    [mpps[pos[i]] for i, _, _ in gm],
                    configs,
                    mode == "mosaic",
                )

        per_cfg = {c: {} for c in configs}
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for done, (gids, out) in enumerate(ex.map(_job, jobs(), chunksize=4)):
                for c, res in out.items():
                    per_cfg[c].update(zip(gids, res))
        order = [i for gm in groups for i, _, _ in gm]
        m_order = [mpps[pos[i]] for i in order]
        ge = [labels[i].strip().upper() == "MULTILINESTRING EMPTY" for i in order]
        for c in configs:
            res = [per_cfg[c][i] for i in order]
            thr, simplify, (gap_px, gap_prob), min_len_m, zero_nodata = c
            row = {
                "mode": mode,
                "threshold": thr,
                "simplify": simplify,
                "gap_px": gap_px,
                "gap_prob": gap_prob,
                "min_len_m": min_len_m,
                "nodata": zero_nodata,
                "tiles": len(res),
                "pred_empty": int(sum(r["pred_empty"] for r in res)),
            }
            for conv in ("V0", "V1"):
                row.update({f"{k}_{conv}": v for k, v in de.score(res, m_order, ge, conv).items()})
            rows.append(row)
        pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, "grid.csv"), index=False)
        print(f"mode {mode}: {len(groups)} groups, {len(order)} tiles done", flush=True)


if __name__ == "__main__":
    main()
