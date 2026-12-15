#!/usr/bin/env python3
"""Rebuild mosaics from IMAGE edges only (no labels): for test, where the label-based mosaics of
scripts/adjacency.py cannot be built. Validated on train against those label-based mosaics.

    .venv/bin/python scripts/experiments/edge_mosaic.py --images data/img_train/zindi/images --csv data/zindi/Train.csv \
        --check-mosaic data/derived/train_mosaic.csv
    .venv/bin/python scripts/experiments/edge_mosaic.py --images data/img_test/zindi/images --csv data/zindi/Test.csv

Pairs: the last pixel column of tile A against the first column of tile B (horizontal), last row against first row
(vertical), same city (mpp band). Accepted when B is A's nearest edge AND A is B's (mutual), the RMS difference per
pixel value is below --max-rms, and the nearest is clearly better than the second (--ratio). Edges with almost no
texture (std below --min-std, e.g. water or no-data) are not matched. Positions come from a BFS over accepted pairs;
a group with two tiles on one position is reported as a conflict.
Only counts are reported: the mosaics are NOT used for anything here.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.neighbors import NearestNeighbors

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from roadseg.config import city_of  # noqa: E402


def load_edges(images: str, ids: list[str]):
    E = {k: np.zeros((len(ids), 256 * 3), np.float32) for k in "LRTB"}
    for n, i in enumerate(ids):
        a = np.asarray(Image.open(os.path.join(images, f"{i}.png")).convert("RGB"), dtype=np.float32)
        E["L"][n], E["R"][n] = a[:, 0, :].ravel(), a[:, -1, :].ravel()
        E["T"][n], E["B"][n] = a[0, :, :].ravel(), a[-1, :, :].ravel()
    return E


def match(A: np.ndarray, B: np.ndarray, max_rms: float, ratio: float, min_std: float) -> list[tuple[int, int, float]]:
    """Mutual nearest pairs (i in A, j in B) with RMS < max_rms and d1 < ratio * d2."""
    ok_a = A.std(axis=1) >= min_std
    ok_b = B.std(axis=1) >= min_std
    ia, ib = np.flatnonzero(ok_a), np.flatnonzero(ok_b)
    if len(ia) < 3 or len(ib) < 3:
        return []
    nn_b = NearestNeighbors(n_neighbors=2).fit(B[ib])
    d_ab, j_ab = nn_b.kneighbors(A[ia])
    nn_a = NearestNeighbors(n_neighbors=1).fit(A[ia])
    _, i_ba = nn_a.kneighbors(B[ib])
    out = []
    dim = A.shape[1]
    for k, i in enumerate(ia):
        j_local = j_ab[k, 0]
        if i_ba[j_local, 0] != k:
            continue
        rms = d_ab[k, 0] / np.sqrt(dim)
        if rms < max_rms and d_ab[k, 0] < ratio * d_ab[k, 1]:
            out.append((int(i), int(ib[j_local]), float(rms)))
    return out


def build(ids, cities, E, max_rms, ratio, min_std):
    pairs = []  # (left/top index, right/bottom index, "H"/"V")
    for city in sorted(set(cities)):
        idx = np.flatnonzero(np.asarray(cities) == city)
        for a, b, kind in (("R", "L", "H"), ("B", "T", "V")):
            for i, j, _ in match(E[a][idx], E[b][idx], max_rms, ratio, min_std):
                if idx[i] != idx[j]:
                    pairs.append((int(idx[i]), int(idx[j]), kind))
    adj = collections.defaultdict(list)
    for i, j, kind in pairs:
        dx, dy = (1, 0) if kind == "H" else (0, 1)
        adj[i].append((j, dx, dy))
        adj[j].append((i, -dx, -dy))
    pos, comp, conflicts = {}, {}, 0
    c = 0
    for s in range(len(ids)):
        if s in pos or s not in adj:
            continue
        pos[s], comp[s] = (0, 0), c
        q, taken = [s], {(0, 0): s}
        while q:
            u = q.pop()
            for v, dx, dy in adj[u]:
                p = (pos[u][0] + dx, pos[u][1] + dy)
                if v in pos:
                    conflicts += pos[v] != p
                    continue
                if p in taken:
                    conflicts += 1
                    continue
                pos[v], comp[v], taken[p] = p, c, v
                q.append(v)
        c += 1
    return pairs, pos, comp, conflicts


def summary(ids, pairs, comp, conflicts):
    sizes = collections.Counter(comp.values())
    with_nb = len({i for p in pairs for i in p[:2]})
    return {
        "tiles": len(ids),
        "pairs": len(pairs),
        "pairs_H": sum(p[2] == "H" for p in pairs),
        "pairs_V": sum(p[2] == "V" for p in pairs),
        "mosaics": len(sizes),
        "tiles_with_neighbour": with_nb,
        "fraction_with_neighbour": with_nb / len(ids),
        "largest_mosaic": max(sizes.values()) if sizes else 0,
        "mosaic_size_quartiles": [float(x) for x in np.percentile(list(sizes.values()), [25, 50, 75])] if sizes else [],
        "position_conflicts": conflicts,
    }


def check(ids, pairs, mosaic_csv):
    """Agreement with the label-based train mosaics: pairs both placed there must be neighbours in that direction."""
    m = pd.read_csv(mosaic_csv).set_index("ID")
    lab = {}
    for i, r in m.dropna(subset=["cluster"]).iterrows():
        lab[i] = (r["cluster"], int(r["col"]), int(r["row"]))
    label_pairs = set()
    by_pos = {(cl, c, r): i for i, (cl, c, r) in lab.items()}
    for i, (cl, c, r) in lab.items():
        if (cl, c + 1, r) in by_pos:
            label_pairs.add((i, by_pos[(cl, c + 1, r)], "H"))
        if (cl, c, r + 1) in by_pos:
            label_pairs.add((i, by_pos[(cl, c, r + 1)], "V"))
    img = {(ids[i], ids[j], k) for i, j, k in pairs}
    # Checkable: both tiles in the SAME label mosaic, so their relative position is known. Tiles of two different
    # label mosaics may well be neighbours (no labelled road crosses their border): not checkable.
    same = [p for p in img if p[0] in lab and p[1] in lab and lab[p[0]][0] == lab[p[1]][0]]
    agree = [p for p in same if p in label_pairs]
    return {
        "label_pairs": len(label_pairs),
        "image_pairs": len(img),
        "label_pairs_found": len(label_pairs & img),
        "recall_of_label_pairs": len(label_pairs & img) / len(label_pairs),
        "image_pairs_in_same_label_mosaic": len(same),
        "of_which_agree": len(agree),
        "precision_on_checkable": len(agree) / len(same) if same else float("nan"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--check-mosaic", default=None)
    ap.add_argument("--max-rms", type=float, default=12.0)
    ap.add_argument("--ratio", type=float, default=0.8)
    ap.add_argument("--min-std", type=float, default=4.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    df = pd.read_csv(a.csv, dtype={"metres_per_pixel": str})
    ids = df["ID"].tolist()
    cities = [city_of(float(m)) for m in df["metres_per_pixel"]]
    E = load_edges(a.images, ids)
    pairs, pos, comp, conflicts = build(ids, cities, E, a.max_rms, a.ratio, a.min_std)
    res = {
        "params": {"max_rms": a.max_rms, "ratio": a.ratio, "min_std": a.min_std},
        **summary(ids, pairs, comp, conflicts),
    }
    if a.check_mosaic:
        res["check_vs_label_mosaics"] = check(ids, pairs, a.check_mosaic)
    print(json.dumps(res, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
