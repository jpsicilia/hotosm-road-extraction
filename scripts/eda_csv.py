#!/usr/bin/env python3
"""
EDA of the CSV files of the HOTOSM African Highway Segmentation Challenge (Zindi).

Usage:
  python3 -I eda_csv.py --train TRAIN.csv --test TEST.csv [--sample SAMPLE.csv] [--out OUT_DIR]

Computes:
  - columns, rows, IDs (format, duplicates, train/test/sample overlap)
  - distribution of metres_per_pixel (mpp) in train and test, with its raw precision
  - implied |latitude| IF mpp = 2*pi*6378137*cos(lat) / (256 * 2^19)  (hypothesis, zoom 19)
  - train geometries: types, empties, parts, vertices, length (px and m), bounds, decimals, fractional part,
    end points on the border, nodes (junctions, dead ends), connected components, short fragments,
    1 m buffer coverage
  - all of the above per mpp group
"""

import argparse
import collections
import csv
import json
import math
import os
import re

import numpy as np
import shapely
from shapely import wkt
from shapely.ops import unary_union

C_EARTH = 2 * math.pi * 6378137.0  # equatorial circumference used by Web Mercator (m)
TILE = 256
BORDER_TOL = 0.5  # px: a dead end counts as "on the border" if within 0.5 px of the frame
SHORT_PX = (12, 24)  # short-fragment thresholds (px at 256 resolution)
NUM_RE = re.compile(r"-?\d+(?:\.(\d+))?(?:[eE][-+]?\d+)?")
TILE_BOX = shapely.box(0, 0, TILE, TILE)


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


def quant(vals, p):
    if not vals:
        return float("nan")
    s = sorted(vals)
    k = (len(s) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def summary(vals):
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "min": min(vals),
        "p25": quant(vals, 0.25),
        "med": quant(vals, 0.5),
        "mean": sum(vals) / len(vals),
        "p75": quant(vals, 0.75),
        "p95": quant(vals, 0.95),
        "p99": quant(vals, 0.99),
        "max": max(vals),
    }


def fmt(d, nd=1):
    if not d or d.get("n", 0) == 0:
        return "n=0"
    keys = ["min", "p25", "med", "mean", "p75", "p95", "p99", "max"]
    return f"n={d['n']} " + " ".join(f"{k}={d[k]:.{nd}f}" for k in keys)


def implied_abs_lat(mpp, half_ulp, zoom=19):
    """|lat| implied by mpp if mpp = C*cos(lat)/(256*2^zoom). Returns (centre, min, max)."""
    eq = C_EARTH / (TILE * 2**zoom)

    def lat(m):
        r = m / eq
        if r >= 1:
            return 0.0
        if r <= 0:
            return 90.0
        return math.degrees(math.acos(r))

    return lat(mpp), lat(mpp + half_ulp), lat(mpp - half_ulp)


def on_border(p, tol):
    return min(p[0], p[1], TILE - p[0], TILE - p[1]) <= tol


def tile_topology(g):
    """Nodes and components of a tile's network, after noding the crossings."""
    noded = unary_union(g)
    edges = list(noded.geoms) if hasattr(noded, "geoms") else [noded]
    deg = collections.Counter()
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    info = []
    for ls in edges:
        if ls.is_empty:
            continue
        c = ls.coords
        a = (round(c[0][0], 4), round(c[0][1], 4))
        b = (round(c[-1][0], 4), round(c[-1][1], 4))
        deg[a] += 1
        deg[b] += 1
        union(a, b)
        info.append((a, ls.length))
    comp_len = collections.defaultdict(float)
    for a, length in info:
        comp_len[find(a)] += length
    dead = [p for p, d in deg.items() if d == 1]
    return {
        "junctions": sum(1 for d in deg.values() if d >= 3),
        "dead_inner": sum(1 for p in dead if not on_border(p, BORDER_TOL)),
        "dead_border": sum(1 for p in dead if on_border(p, BORDER_TOL)),
        "components": len(comp_len),
        "comp_lengths": list(comp_len.values()),
    }


def id_profile(ids):
    pref_re = re.compile(r"^[A-Za-z]*_?")
    prefixes = collections.Counter(pref_re.match(i).group(0) for i in ids)
    rests = [i[len(pref_re.match(i).group(0)) :] for i in ids]

    def kind(r):
        if r.isdigit():
            return "digits"
        if re.fullmatch(r"[0-9a-f]+", r):
            return "hex-lower"
        if re.fullmatch(r"[0-9A-F]+", r):
            return "hex-upper"
        if r.isalnum():
            return "alnum"
        return "other"

    return {
        "examples": ids[:5],
        "lengths": dict(collections.Counter(len(i) for i in ids)),
        "prefixes": dict(prefixes),
        "rest_kind": dict(collections.Counter(kind(r) for r in rests)),
        "duplicates": len(ids) - len(set(ids)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--sample")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    report = {}

    tr_cols, tr = read_csv(a.train)
    te_cols, te = read_csv(a.test)
    print("== Files ==")
    print(f"Train: columns={tr_cols} rows={len(tr)}")
    print(f"Test : columns={te_cols} rows={len(te)}")

    # ---------------- IDs ----------------
    print("\n== IDs ==")
    tr_ids = [r["ID"] for r in tr]
    te_ids = [r["ID"] for r in te]
    for name, ids in (("Train", tr_ids), ("Test", te_ids)):
        prof = id_profile(ids)
        report[f"ids_{name.lower()}"] = prof
        print(f"{name}: {prof}")
    inter = set(tr_ids) & set(te_ids)
    print(f"IDs in both train and test: {len(inter)}")
    report["ids_overlap_train_test"] = len(inter)
    if a.sample:
        _, sa = read_csv(a.sample)
        sa_ids = [r["ID"] for r in sa]
        same_set = set(sa_ids) == set(te_ids)
        same_order = sa_ids == te_ids
        print(f"SampleSubmission: rows={len(sa)} same set as Test={same_set} same order={same_order}")
        report["sample_vs_test"] = {"rows": len(sa), "same_set": same_set, "same_order": same_order}

    # ---------------- mpp ----------------
    print("\n== metres_per_pixel (mpp) ==")
    tr_mpp = collections.Counter((r.get("metres_per_pixel") or "").strip() for r in tr)
    te_mpp = collections.Counter((r.get("metres_per_pixel") or "").strip() for r in te)
    keys = sorted(set(tr_mpp) | set(te_mpp), key=lambda s: (s == "", float(s) if s else 0.0))
    print(
        f"{'mpp':>8} {'train':>6} {'%tr':>6} {'test':>6} {'%te':>6} {'te/(tr+te)':>10}   |lat| if zoom 19 [range from rounding]"
    )
    mpp_rows = []
    for k in keys:
        nt, ne = tr_mpp.get(k, 0), te_mpp.get(k, 0)
        if k:
            dec = len(k.split(".")[1]) if "." in k else 0
            c, lo, hi = implied_abs_lat(float(k), 0.5 * 10**-dec)
            lat_s = f"{c:7.3f}°  [{lo:7.3f}° – {hi:7.3f}°]"
        else:
            c = lo = hi = None
            lat_s = "—"
        share = ne / (nt + ne) if nt + ne else 0.0
        print(
            f"{k or '(empty)':>8} {nt:6d} {100 * nt / len(tr):6.2f} {ne:6d} {100 * ne / len(te):6.2f} {share:10.3f}   {lat_s}"
        )
        mpp_rows.append({"mpp": k, "train": nt, "test": ne, "lat_c": c, "lat_lo": lo, "lat_hi": hi})
    report["mpp"] = mpp_rows
    eq19 = C_EARTH / (TILE * 2**19)
    print(f"(reference: m/px at the equator at zoom 19 with 256 px tiles = {eq19:.7f})")

    # ---------------- train geometries ----------------
    print("\n== Train geometries ==")
    gtypes = collections.Counter()
    decimals = collections.Counter()
    frac = collections.Counter()
    seg_len = []
    parse_err = []
    n_oob = invalid_parts = nonsimple_parts = zero_len_parts = dup_consec = 0
    ep_total = ep_on_edge = 0
    parts_cross = parts_one_edge = parts_inner = 0
    gmin = np.array([np.inf, np.inf])
    gmax = np.array([-np.inf, -np.inf])
    wkt_seen = collections.Counter()
    per_tile = []
    comp_all = collections.defaultdict(list)  # group -> component lengths

    for r in tr:
        gid = r["ID"]
        raw = (r.get("geometry") or "").strip()
        mpp_s = (r.get("metres_per_pixel") or "").strip()
        mpp = float(mpp_s) if mpp_s else float("nan")
        rec = {"ID": gid, "mpp": mpp_s}
        try:
            g = wkt.loads(raw)
        except Exception as e:  # noqa: BLE001
            parse_err.append((gid, str(e)[:100]))
            continue
        gtypes[g.geom_type + (" EMPTY" if g.is_empty else "")] += 1
        if g.is_empty:
            rec.update(
                empty=1,
                parts=0,
                vertices=0,
                length_px=0.0,
                length_m=0.0,
                buf1m_cov=0.0,
                junctions=0,
                dead_inner=0,
                dead_border=0,
                components=0,
            )
            per_tile.append(rec)
            continue
        wkt_seen[raw] += 1
        for m in NUM_RE.finditer(raw):
            decimals[len(m.group(1)) if m.group(1) else 0] += 1
        coords = shapely.get_coordinates(g)
        gmin = np.minimum(gmin, coords.min(axis=0))
        gmax = np.maximum(gmax, coords.max(axis=0))
        if (coords < 0).any() or (coords > TILE).any():
            n_oob += 1
        fr = coords - np.floor(coords)
        frac["integer"] += int((fr == 0).sum())
        frac[".5"] += int((fr == 0.5).sum())
        frac["other"] += int(((fr != 0) & (fr != 0.5)).sum())

        parts = list(g.geoms) if hasattr(g, "geoms") else [g]
        nv = 0
        for ls in parts:
            cs = list(ls.coords)
            nv += len(cs)
            if not ls.is_valid:
                invalid_parts += 1
            if not ls.is_simple:
                nonsimple_parts += 1
            if ls.length == 0:
                zero_len_parts += 1
            for (x0, y0), (x1, y1) in zip(cs[:-1], cs[1:]):
                d = math.hypot(x1 - x0, y1 - y0)
                if d == 0:
                    dup_consec += 1
                seg_len.append(d)
            edge_flags = []
            for x, y in (cs[0], cs[-1]):
                ep_total += 1
                e = x in (0.0, float(TILE)) or y in (0.0, float(TILE))
                ep_on_edge += e
                edge_flags.append(e)
            if all(edge_flags):
                parts_cross += 1
            elif any(edge_flags):
                parts_one_edge += 1
            else:
                parts_inner += 1

        topo = tile_topology(g)
        cov = g.buffer(1.0 / mpp).intersection(TILE_BOX).area / (TILE * TILE)
        comp_all[mpp_s].extend(topo["comp_lengths"])
        rec.update(
            empty=0,
            parts=len(parts),
            vertices=nv,
            length_px=g.length,
            length_m=g.length * mpp,
            buf1m_cov=cov,
            junctions=topo["junctions"],
            dead_inner=topo["dead_inner"],
            dead_border=topo["dead_border"],
            components=topo["components"],
        )
        per_tile.append(rec)

    n_ne = sum(1 for t in per_tile if not t["empty"])
    print(f"Types: {dict(gtypes)}")
    print(f"WKT parse errors: {len(parse_err)} {parse_err[:3]}")
    print(
        f"Empty tiles: {len(per_tile) - n_ne} of {len(per_tile)} ({100 * (len(per_tile) - n_ne) / len(per_tile):.2f} %)"
    )
    print(f"Global coordinate bounds: x[{gmin[0]:.4f}, {gmax[0]:.4f}] y[{gmin[1]:.4f}, {gmax[1]:.4f}]")
    print(f"Tiles with a coordinate outside [0, 256]: {n_oob}")
    tot_dec = sum(decimals.values())
    print(
        "Decimals per coordinate: " + ", ".join(f"{k}: {100 * v / tot_dec:.1f} %" for k, v in sorted(decimals.items()))
    )
    tot_fr = sum(frac.values())
    print("Fractional part: " + ", ".join(f"{k}: {100 * v / tot_fr:.2f} %" for k, v in frac.items()))
    print(
        f"Invalid parts: {invalid_parts} | non-simple (self-crossing): {nonsimple_parts} | zero length: {zero_len_parts} | consecutive repeated vertices: {dup_consec}"
    )
    print(
        f"Line end points exactly on the frame (x or y = 0 or 256): {ep_on_edge} of {ep_total} ({100 * ep_on_edge / ep_total:.1f} %)"
    )
    print(
        f"Parts crossing the tile (both ends on the frame): {parts_cross} | one end on the frame: {parts_one_edge} | none: {parts_inner}"
    )
    print(f"Segment length between vertices (px): {fmt(summary(seg_len), 2)}")
    dup_wkt = sum(v for v in wkt_seen.values() if v > 1)
    print(f"Non-empty tiles whose WKT is repeated exactly in another tile: {dup_wkt}")

    ne_tiles = [t for t in per_tile if not t["empty"]]
    print("\nPer non-empty tile:")
    for key, nd in (
        ("parts", 1),
        ("vertices", 1),
        ("length_px", 1),
        ("length_m", 1),
        ("buf1m_cov", 4),
        ("junctions", 1),
        ("dead_inner", 1),
        ("dead_border", 1),
        ("components", 1),
    ):
        print(f"  {key:12s} {fmt(summary([t[key] for t in ne_tiles]), nd)}")
    vmax = max(t["vertices"] for t in ne_tiles)
    print(
        f"  max vertices in a tile = {vmax} (limit quoted in the starter: 4096) | tiles > 1024 vertices: {sum(t['vertices'] > 1024 for t in ne_tiles)}"
    )
    all_len = sum(t["length_px"] for t in ne_tiles)
    all_cov = sum(t["buf1m_cov"] for t in per_tile) / len(per_tile)
    print(f"  mean 1 m buffer coverage over ALL tiles (incl. empty): {100 * all_cov:.2f} % of the area")

    # short components
    comps = [c for v in comp_all.values() for c in v]
    for thr in SHORT_PX:
        short = [c for c in comps if c < thr]
        print(
            f"  components < {thr} px: {len(short)} of {len(comps)} ({100 * len(short) / len(comps):.2f} %), "
            f"{100 * sum(short) / all_len:.3f} % of the total length"
        )

    # ---------------- per mpp group ----------------
    print("\n== Per mpp group (train) ==")
    groups = collections.defaultdict(list)
    for t in per_tile:
        groups[t["mpp"]].append(t)
    grp_report = {}
    hdr = f"{'mpp':>7} {'n':>5} {'%empty':>8} {'len_m med':>10} {'len_m mean':>12} {'len_m p95':>10} {'vert med':>8} {'vert max':>8} {'junct med':>11} {'cov1m mean':>11}"
    print(hdr)
    for k in sorted(groups, key=lambda s: float(s) if s else 0.0):
        ts = groups[k]
        ne = [t for t in ts if not t["empty"]]
        lm = [t["length_m"] for t in ne]
        row = {
            "n": len(ts),
            "pct_empty": 100 * (len(ts) - len(ne)) / len(ts),
            "length_m": summary(lm),
            "vertices": summary([t["vertices"] for t in ne]),
            "junctions": summary([t["junctions"] for t in ne]),
            "cov1m_all": sum(t["buf1m_cov"] for t in ts) / len(ts),
        }
        grp_report[k] = row
        print(
            f"{k:>7} {len(ts):5d} {row['pct_empty']:8.2f} {row['length_m'].get('med', float('nan')):10.1f} "
            f"{row['length_m'].get('mean', float('nan')):12.1f} {row['length_m'].get('p95', float('nan')):10.1f} "
            f"{row['vertices'].get('med', float('nan')):8.0f} {row['vertices'].get('max', float('nan')):8.0f} "
            f"{row['junctions'].get('med', float('nan')):11.1f} {100 * row['cov1m_all']:10.2f}%"
        )
    report["groups"] = grp_report
    report["global"] = {
        "n_train": len(per_tile),
        "n_nonempty": n_ne,
        "geom_types": dict(gtypes),
        "parse_errors": len(parse_err),
        "bounds": [float(gmin[0]), float(gmin[1]), float(gmax[0]), float(gmax[1])],
        "oob_tiles": n_oob,
        "decimals": dict(decimals),
        "frac": dict(frac),
        "invalid_parts": invalid_parts,
        "nonsimple_parts": nonsimple_parts,
        "zero_len_parts": zero_len_parts,
        "dup_consec": dup_consec,
        "endpoints_on_edge": ep_on_edge,
        "endpoints_total": ep_total,
        "parts_cross": parts_cross,
        "parts_one_edge": parts_one_edge,
        "parts_inner": parts_inner,
        "seg_len": summary(seg_len),
        "vertices_max": vmax,
        "dup_wkt_tiles": dup_wkt,
        "cov1m_all_mean": all_cov,
    }

    with open(os.path.join(a.out, "train_tile_stats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_tile[0].keys()))
        w.writeheader()
        w.writerows(per_tile)
    with open(os.path.join(a.out, "eda_summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=float)
    print(f"\nSaved: {a.out}/train_tile_stats.csv and {a.out}/eda_summary.json")


if __name__ == "__main__":
    main()
