#!/usr/bin/env python3
"""
E01 · Round trip: real labels -> starter mask -> starter vectorisation -> compare.

Measures how much the starter's post-processing loses with a PERFECT model, one that returns exactly the mask
it is trained on. No error comes from the model: all of it comes from the post-processing.

Variants:
  V0_ceiling_256   5 px band drawn at 256 -> thin -> filter -> trace (no trip through 128)
  V1_starter_t015  band at 256 -> NEAREST to 128 -> BILINEAR to 256 -> threshold 0.15 -> thin -> ...
  V2_starter_t035  same, threshold 0.35
  V3_starter_t055  same, threshold 0.55

Metrics (they approximate the official description; the real parameters are unpublished, RQ1):
  Pixel F1:        centrelines rasterised at 1 px; a hit if the distance is <= 1 m (= 1/mpp px).
                   Counts summed over all tiles before the F1 (micro), as the competition page says.
  Length F1:       length of each network inside the 1 m buffer of the other (shapely), as a check.
  Systematic shift s = (sx, sy) in px: least squares on the signed distance of each predicted point (one per
                   px) to the line of the nearest reference segment; only points within 1 m whose foot falls
                   inside the segment. 95 % CI by bootstrapping tiles.

Usage: python3 -I e01_round_trip.py --train TRAIN.csv --out OUT_DIR [--limit N] [--workers W]
"""

import argparse
import collections
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, label
from shapely import from_wkt, get_parts
from shapely.geometry import LineString, MultiLineString

SIZE = 256
MODEL_SIZE = 128
MIN_COMPONENT_PIXELS = 12
MAX_VERTICES = 4096
CITY = {
    "0.2953": "Freetown",
    "0.2954": "Freetown",
    "0.2985": "Nairobi",
    "0.2477": "Stellenbosch",
    "0.2478": "Stellenbosch",
}
VARIANTS = ("V0_ceiling_256", "V1_starter_t015", "V2_starter_t035", "V3_starter_t055")


# ---------- copied verbatim from the starter notebook (cell 10) ----------
def thin_mask(binary):
    """Thin a padded binary mask with the Zhang–Suen algorithm."""
    mask = (binary > 0).astype(np.uint8)
    center = mask[1:-1, 1:-1]
    neighbors = (
        mask[:-2, 1:-1],
        mask[:-2, 2:],
        mask[1:-1, 2:],
        mask[2:, 2:],
        mask[2:, 1:-1],
        mask[2:, :-2],
        mask[1:-1, :-2],
        mask[:-2, :-2],
    )
    north, _, east, _, south, _, west, _ = neighbors
    while True:
        changed = False
        for a, b, c, d in ((north, east, south, west), (east, north, west, south)):
            count = sum(neighbors)
            transitions = sum(
                (n == 0).astype(np.uint8) & following for n, following in zip(neighbors, neighbors[1:] + neighbors[:1])
            )
            delete = (
                (center != 0) & (count >= 2) & (count <= 6) & (transitions == 1) & (a * b * c == 0) & (b * c * d == 0)
            )
            changed |= bool(delete.any())
            center[delete] = 0
        if not changed:
            return mask * 255


def paths(skeleton):
    """Walk each skeleton edge once, including closed loops."""
    pixels = {tuple(p) for p in np.argwhere(skeleton)}
    graph = {}
    for row, col in sorted(pixels):
        adjacent = []
        for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            other = row + dy, col + dx
            if other in pixels and not (dy and dx and ((row + dy, col) in pixels or (row, col + dx) in pixels)):
                adjacent.append(other)
        graph[row, col] = adjacent
    used = set()
    for node in sorted(graph, key=lambda item: (len(graph[item]) == 2, item)):
        for neighbour in graph[node]:
            edge = tuple(sorted((node, neighbour)))
            if edge in used:
                continue
            result = [node, neighbour]
            used.add(edge)
            while len(graph[result[-1]]) == 2:
                a, b = graph[result[-1]]
                following = b if a == result[-2] else a
                edge = tuple(sorted((result[-1], following)))
                if edge in used:
                    break
                used.add(edge)
                result.append(following)
            yield result


# ---------------------------------------------------------------------------


def starter_mask(geom):
    """5 px band, as in the starter's dataset cell."""
    mask = Image.new("L", (SIZE, SIZE))
    draw = ImageDraw.Draw(mask)
    for line in get_parts(geom):
        if line.geom_type == "LineString" and line.length > 0:
            draw.line(list(line.coords), fill=1, width=5)
    return mask


def vectorize(binary):
    """Body of the starter's predict_geometry (cell 11), from the binary mask at 256."""
    skeleton = thin_mask(np.pad(binary, 1))[1:-1, 1:-1] > 0
    components, _ = label(skeleton, structure=np.ones((3, 3), dtype=bool))
    keep = np.bincount(components.ravel()) >= MIN_COMPONENT_PIXELS
    keep[0] = False
    lines = []
    for trace in paths(keep[components]):
        line = LineString([(col + 0.5, row + 0.5) for row, col in trace]).simplify(0.6)
        if line.length > 0:
            lines.append(line)
    if sum(len(line.coords) for line in lines) > MAX_VERTICES:
        kept, remaining = [], MAX_VERTICES
        for line in sorted(lines, key=lambda line: line.length, reverse=True):
            vertices = len(line.coords)
            if vertices <= remaining:
                kept.append(line)
                remaining -= vertices
        lines = kept
    geom = MultiLineString(lines)
    return from_wkt(shapely.to_wkt(geom, rounding_precision=3))  # as when exporting


def raster_lines(geom):
    """Centrelines at 1 px. Continuous coordinate x -> pixel floor(x) (pixel i covers [i, i+1))."""
    img = Image.new("L", (SIZE, SIZE))
    draw = ImageDraw.Draw(img)
    for line in get_parts(geom):
        if line.geom_type == "LineString" and line.length > 0:
            draw.line([(x - 0.5, y - 0.5) for x, y in line.coords], fill=1, width=1)
    return np.array(img) > 0


def shift_terms(gt, pr, radius):
    """A = sum n n^T, b = sum e n, to estimate the systematic shift of pr relative to gt."""
    A = np.zeros((2, 2))
    b = np.zeros(2)
    if pr.is_empty or gt.is_empty:
        return A, b, 0
    segs = []
    for line in get_parts(gt):
        c = np.asarray(line.coords)
        for p, q in zip(c[:-1], c[1:]):
            if (p != q).any():
                segs.append(LineString([p, q]))
    if not segs:
        return A, b, 0
    segs = np.array(segs, dtype=object)
    pts = []
    for line in get_parts(pr):
        n = max(int(line.length), 1)
        pts.append(shapely.line_interpolate_point(line, np.linspace(0.0, line.length, n + 1)))
    pts = np.concatenate(pts)
    tree = shapely.STRtree(segs)
    i_in, i_tree = tree.query_nearest(pts, all_matches=False)
    pts, near = pts[i_in], segs[i_tree]
    sl = shapely.get_coordinates(shapely.shortest_line(pts, near)).reshape(-1, 2, 2)
    p_xy, q_xy = sl[:, 0, :], sl[:, 1, :]
    sc = shapely.get_coordinates(near).reshape(-1, 2, 2)
    d = sc[:, 1, :] - sc[:, 0, :]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    nrm = np.stack([-d[:, 1], d[:, 0]], axis=1)
    at_end = (np.linalg.norm(q_xy - sc[:, 0, :], axis=1) < 1e-6) | (np.linalg.norm(q_xy - sc[:, 1, :], axis=1) < 1e-6)
    dist = np.linalg.norm(p_xy - q_xy, axis=1)
    ok = (~at_end) & (dist <= radius)
    e = np.einsum("ij,ij->i", p_xy[ok] - q_xy[ok], nrm[ok])
    n_ok = nrm[ok]
    A = n_ok.T @ n_ok
    b = n_ok.T @ e
    return A, b, int(ok.sum())


def process(row):
    tid, wkt_str, mpp_s = row
    gt = from_wkt(wkt_str)
    radius = 1.0 / float(mpp_s)
    mask = starter_mask(gt)
    m256 = np.array(mask) > 0
    small = np.array(mask.resize((MODEL_SIZE, MODEL_SIZE), Image.Resampling.NEAREST)).astype(np.float32)
    up = np.asarray(Image.fromarray(small).resize((SIZE, SIZE), Image.Resampling.BILINEAR))
    binaries = {
        "V0_ceiling_256": m256,
        "V1_starter_t015": up >= 0.15,
        "V2_starter_t035": up >= 0.35,
        "V3_starter_t055": up >= 0.55,
    }
    gt_r = raster_lines(gt)
    d_gt = distance_transform_edt(~gt_r)
    out = {}
    for name in VARIANTS:
        pr = vectorize(binaries[name])
        pr_r = raster_lines(pr)
        d_pr = distance_transform_edt(~pr_r) if pr_r.any() else np.full(pr_r.shape, np.inf)
        rec = {
            "tp_p": int((pr_r & (d_gt <= radius)).sum()),
            "n_p": int(pr_r.sum()),
            "tp_r": int((gt_r & (d_pr <= radius)).sum()),
            "n_g": int(gt_r.sum()),
        }
        if pr.is_empty:
            rec.update(ltp_p=0.0, l_p=0.0, ltp_r=0.0)
        else:
            rec.update(
                ltp_p=pr.intersection(gt.buffer(radius)).length,
                l_p=pr.length,
                ltp_r=gt.intersection(pr.buffer(radius)).length,
            )
        rec["l_g"] = gt.length
        A, b, k = shift_terms(gt, pr, radius)
        rec.update(
            A=A.ravel().tolist(),
            b=b.tolist(),
            k=k,
            vertices=int(shapely.get_num_coordinates(pr)),
            parts=int(shapely.get_num_geometries(pr)),
        )
        out[name] = rec
    return tid, CITY[mpp_s], out


def f1(tp_p, n_p, tp_r, n_g):
    p = tp_p / n_p if n_p else 0.0
    r = tp_r / n_g if n_g else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(a.train, encoding="utf-8-sig", newline="") as f:
        rows = [
            (r["ID"], r["geometry"], r["metres_per_pixel"].strip())
            for r in csv.DictReader(f)
            if r["geometry"].strip() != "MULTILINESTRING EMPTY"
        ]
    if a.limit:
        rng = np.random.default_rng(0)
        rows = [rows[i] for i in sorted(rng.choice(len(rows), a.limit, replace=False))]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        results = list(ex.map(process, rows, chunksize=16))

    summary = {}
    rng = np.random.default_rng(42)
    print(f"Non-empty tiles processed: {len(results)} (empty tiles give an empty prediction with a perfect model)\n")
    print(
        f"{'variant':17s} {'city':12s} {'P_px':>6s} {'R_px':>6s} {'F1_px':>6s} {'F1_long':>7s} {'sx (IC95)':>20s} {'sy (IC95)':>20s} {'vert/tile':>11s}"
    )
    for name in VARIANTS:
        for city in ("All", "Freetown", "Nairobi", "Stellenbosch"):
            sel = [o[name] for _, c, o in results if city == "All" or c == city]
            if not sel:
                continue
            tot = collections.Counter()
            for rec in sel:
                for k in ("tp_p", "n_p", "tp_r", "n_g", "ltp_p", "l_p", "ltp_r", "l_g"):
                    tot[k] += rec[k]
            p, r, f = f1(tot["tp_p"], tot["n_p"], tot["tp_r"], tot["n_g"])
            _, _, fl = f1(tot["ltp_p"], tot["l_p"], tot["ltp_r"], tot["l_g"])
            As = np.array([rec["A"] for rec in sel]).reshape(-1, 2, 2)
            bs = np.array([rec["b"] for rec in sel])
            s = np.linalg.solve(As.sum(0), bs.sum(0))
            boots = []
            for _ in range(500):
                idx = rng.integers(0, len(sel), len(sel))
                boots.append(np.linalg.solve(As[idx].sum(0), bs[idx].sum(0)))
            lo, hi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
            vert = np.mean([rec["vertices"] for rec in sel])
            summary[f"{name}|{city}"] = {
                "P_px": p,
                "R_px": r,
                "F1_px": f,
                "F1_len": fl,
                "sx": s[0],
                "sy": s[1],
                "sx_ci": [lo[0], hi[0]],
                "sy_ci": [lo[1], hi[1]],
                "n_tiles": len(sel),
                "vertices_mean": vert,
            }
            print(
                f"{name:17s} {city:12s} {p:6.4f} {r:6.4f} {f:6.4f} {fl:7.4f} "
                f"{s[0]:+6.3f} [{lo[0]:+.3f},{hi[0]:+.3f}] {s[1]:+6.3f} [{lo[1]:+.3f},{hi[1]:+.3f}] {vert:11.1f}"
            )
        print()
    with open(os.path.join(a.out, "e01_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    with open(os.path.join(a.out, "e01_per_tile.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["ID", "city", "variant", "tp_p", "n_p", "tp_r", "n_g", "ltp_p", "l_p", "ltp_r", "l_g", "vertices", "parts"]
        )
        for tid, city, o in results:
            for name in VARIANTS:
                rec = o[name]
                w.writerow(
                    [tid, city, name]
                    + [
                        rec[k]
                        for k in ("tp_p", "n_p", "tp_r", "n_g", "ltp_p", "l_p", "ltp_r", "l_g", "vertices", "parts")
                    ]
                )
    print(f"Saved: {a.out}/e01_summary.json and {a.out}/e01_per_tile.csv")


if __name__ == "__main__":
    main()
