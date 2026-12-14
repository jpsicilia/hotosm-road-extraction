"""Evaluation metrics.

Buffered centreline F1 (50 % of the challenge score), following the challenge page: precision is
the length of the predicted centrelines inside a 1 m buffer around the ground truth, recall the
length of the ground truth inside a 1 m buffer around the prediction; lengths are summed over all
tiles before computing P, R and F1 (micro). The organisers' exact implementation is not public,
so this is our reading of the description, not the official code.

APLS (30 %) and TOPO (20 %): the organisers have not published their parameters. The functions
`apls_tile`, `topo_tile` and `combined_score` below are APPROXIMATIONS using SpaceNet / CRESIv2
parameters adapted to 256 px tiles (see the section header further down). Do not treat them as
the leaderboard metric; use them to compare our own variants and to pick thresholds.

`shift_terms` / `estimate_shift` are the systematic-offset estimator from E01
(scripts/experiments/e01_round_trip.py), unchanged except for packaging.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely import get_parts
from shapely.geometry import LineString

from .config import BUFFER_METRES, TEST_CITY_MIX


@dataclass
class LengthCounts:
    """Additive counts for micro-averaged buffered F1 (all lengths in pixels)."""
    pred_in: float = 0.0  # length of prediction inside the buffer around the truth
    pred_len: float = 0.0
    true_in: float = 0.0  # length of truth inside the buffer around the prediction
    true_len: float = 0.0

    def __iadd__(self, other: "LengthCounts"):
        self.pred_in += other.pred_in
        self.pred_len += other.pred_len
        self.true_in += other.true_in
        self.true_len += other.true_len
        return self

    @property
    def precision(self) -> float:
        return self.pred_in / self.pred_len if self.pred_len else 0.0

    @property
    def recall(self) -> float:
        return self.true_in / self.true_len if self.true_len else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def tile_counts(pred, truth, mpp: float, buffer_m: float = BUFFER_METRES) -> LengthCounts:
    """Buffered-length counts for one tile. `pred`/`truth` are (Multi)LineStrings in pixels."""
    radius = buffer_m / float(mpp)
    pred_empty = pred is None or pred.is_empty
    true_empty = truth is None or truth.is_empty
    c = LengthCounts(pred_len=0.0 if pred_empty else pred.length,
                     true_len=0.0 if true_empty else truth.length)
    if not pred_empty and not true_empty:
        c.pred_in = pred.intersection(truth.buffer(radius)).length
        c.true_in = truth.intersection(pred.buffer(radius)).length
    return c


def buffered_f1(preds, truths, mpps, buffer_m: float = BUFFER_METRES) -> LengthCounts:
    """Micro buffered F1 over many tiles. Returns the summed counts (use .f1, .precision, .recall)."""
    total = LengthCounts()
    for p, t, m in zip(preds, truths, mpps):
        total += tile_counts(p, t, m, buffer_m)
    return total


def weighted_total(per_city_f1: dict[str, float], mix: dict[str, float] = TEST_CITY_MIX) -> float:
    """Weight per-city scores by the test mix (D2). Cities missing from `per_city_f1` are skipped."""
    w = {c: mix[c] for c in per_city_f1 if c in mix}
    s = sum(w.values())
    return sum(per_city_f1[c] * w[c] for c in w) / s if s else 0.0


# ---------- systematic shift estimator (from scripts/experiments/e01_round_trip.py) ----------
def shift_terms(gt, pr, radius):
    """A = sum n n^T, b = sum e n to estimate the systematic shift of pr with respect to gt.

    Each predicted point (one per px of length) is matched to the nearest ground-truth segment;
    e is its signed distance along the segment normal n. Only points within `radius` whose foot
    falls inside the segment are used. Solve (sum A) s = (sum b) over tiles for s = (sx, sy).
    """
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
# ----------------------------------------------------------------------------------


@dataclass
class ShiftAccumulator:
    A: np.ndarray = field(default_factory=lambda: np.zeros((2, 2)))
    b: np.ndarray = field(default_factory=lambda: np.zeros(2))
    n_points: int = 0

    def add(self, gt, pr, radius: float):
        A, b, k = shift_terms(gt, pr, radius)
        self.A += A
        self.b += b
        self.n_points += k

    def solve(self) -> np.ndarray:
        """Least-squares systematic shift (sx, sy) in px of predictions relative to the truth."""
        return np.linalg.solve(self.A, self.b)


# =====================================================================================
# APPROXIMATE APLS and TOPO.
#
# NOT the official implementation (unpublished). Parameters follow SpaceNet 3/5 and CRESIv2:
#   APLS: control nodes every 50 m along edges (plus endpoints and junctions); a node "snaps"
#         to the other graph if it lies within 4 m of it; per-path penalty
#         min(1, |L_gt - L_pred| / L_gt), 1 if a node does not snap or there is no path; paths
#         shorter than 10 m ignored; tile APLS = harmonic mean of gt->pred and pred->gt.
#   TOPO: seeds = ground-truth control nodes; "holes" every 4 m on the ground-truth graph and
#         "marbles" every 4 m on the predicted graph, both within a graph distance of the seed;
#         holes and marbles matched one-to-one within 4 m; tile TOPO = F1 of matches.
# Adaptations to 256 px tiles (our choices, not SpaceNet's):
#   - TOPO propagation radius 75 m (about one tile width) instead of SpaceNet's 150-300 m.
#   - Scores are per tile and averaged over tiles (macro); tiles where truth and prediction are
#     both empty are skipped (returned as None); exactly one empty -> 0.
# All lengths are converted from metres to pixels with the tile's metres_per_pixel.
# =====================================================================================
import networkx as nx  # noqa: E402
from shapely.ops import substring  # noqa: E402

APLS_CONTROL_SPACING_M = 50.0
APLS_SNAP_BUFFER_M = 4.0
APLS_MIN_PATH_M = 10.0
TOPO_HOLE_SPACING_M = 4.0
TOPO_HOLE_RADIUS_M = 4.0
TOPO_PROPAGATION_M = 75.0
COMBINED_WEIGHTS = {"f1": 0.5, "apls": 0.3, "topo": 0.2}


def graph_edges(geom) -> list[LineString]:
    """Split lines at intersections and merge degree-2 chains: one LineString per graph edge."""
    if geom is None or geom.is_empty:
        return []
    merged = shapely.line_merge(shapely.node(geom))
    return [g for g in get_parts(merged) if g.geom_type == "LineString" and g.length > 1e-9]


def _key(pt) -> tuple:
    return (round(pt[0], 4), round(pt[1], 4))


class _Graph:
    """Weighted graph built from edges, cut at given arc positions. Keeps pieces for sampling."""

    def __init__(self, edges: list[LineString], cuts: dict[int, list[float]]):
        self.G = nx.Graph()
        self.pieces: list[tuple] = []  # (u, v, length, LineString)
        self.cut_node: dict[tuple[int, float], tuple] = {}
        for i, e in enumerate(edges):
            L = e.length
            pos = sorted({0.0, L, *[min(max(c, 0.0), L) for c in cuts.get(i, [])]})
            nodes = {}
            for p in pos:
                pt = e.coords[0] if p == 0.0 else e.coords[-1] if p == L else e.interpolate(p).coords[0]
                nodes[p] = _key(pt)
                self.G.add_node(nodes[p], xy=pt)
            for c in cuts.get(i, []):
                self.cut_node[(i, c)] = nodes[min(max(c, 0.0), L)]
            for a, b in zip(pos[:-1], pos[1:]):
                if b - a <= 1e-9:
                    continue
                u, v, w = nodes[a], nodes[b], b - a
                self.pieces.append((u, v, w, substring(e, a, b)))
                if u == v:
                    continue
                if not self.G.has_edge(u, v) or self.G[u][v]["weight"] > w:
                    self.G.add_edge(u, v, weight=w)


def _control_graph(edges: list[LineString], spacing_px: float) -> _Graph:
    cuts = {i: list(np.arange(spacing_px, e.length - 1e-6, spacing_px)) for i, e in enumerate(edges)}
    return _Graph(edges, cuts)


def _snap(points: list[tuple], edges: list[LineString], buffer_px: float):
    """For each point: (edge index, arc position) on the nearest edge within buffer_px, else None."""
    if not edges:
        return [None] * len(points)
    arr = np.array(edges, dtype=object)
    out = []
    for p in points:
        pt = shapely.Point(p)
        d = shapely.distance(pt, arr)
        j = int(np.argmin(d))
        out.append((j, float(arr[j].project(pt))) if d[j] <= buffer_px else None)
    return out


def _apls_one_way(src_edges, dst_edges, mpp: float) -> float | None:
    """APLS from `src` (reference) to `dst` (proposal). None if src has no valid path."""
    src = _control_graph(src_edges, APLS_CONTROL_SPACING_M / mpp)
    nodes = list(src.G.nodes)
    if len(nodes) < 2:
        return None
    min_len = APLS_MIN_PATH_M / mpp
    snaps = _snap([src.G.nodes[n]["xy"] for n in nodes], dst_edges, APLS_SNAP_BUFFER_M / mpp)
    cuts: dict[int, list[float]] = {}
    for s in snaps:
        if s is not None:
            cuts.setdefault(s[0], []).append(s[1])
    dst = _Graph(dst_edges, cuts)
    dst_node = [None if s is None else dst.cut_node[s] for s in snaps]
    penalties = []
    for i, n in enumerate(nodes):
        d_src = nx.single_source_dijkstra_path_length(src.G, n)
        d_dst = nx.single_source_dijkstra_path_length(dst.G, dst_node[i]) if dst_node[i] is not None else {}
        for j in range(i + 1, len(nodes)):
            L = d_src.get(nodes[j])
            if L is None or L < min_len:
                continue
            Lp = d_dst.get(dst_node[j]) if dst_node[j] is not None else None
            penalties.append(1.0 if Lp is None else min(1.0, abs(L - Lp) / L))
    return 1.0 - float(np.mean(penalties)) if penalties else None


def apls_tile(pred, truth, mpp: float) -> float | None:
    """APPROXIMATE APLS for one tile (see section header). None when both are empty."""
    gt_e, pr_e = graph_edges(truth), graph_edges(pred)
    if not gt_e and not pr_e:
        return None
    if not gt_e or not pr_e:
        return 0.0
    a = _apls_one_way(gt_e, pr_e, mpp)
    b = _apls_one_way(pr_e, gt_e, mpp)
    if a is None or b is None:  # one side only has paths shorter than APLS_MIN_PATH_M
        return a if b is None else b
    return 0.0 if a + b == 0 else 2 * a * b / (a + b)


def _samples_within(g: _Graph, seed, spacing: float, radius: float) -> np.ndarray:
    """Points every `spacing` px on the graph whose graph distance to `seed` is <= radius."""
    dist = nx.single_source_dijkstra_path_length(g.G, seed, cutoff=radius + 1e-6)
    pts = []
    for u, v, L, geom in g.pieces:
        du, dv = dist.get(u, np.inf), dist.get(v, np.inf)
        if du > radius and dv > radius:
            continue
        s = np.arange(spacing / 2, L, spacing)
        keep = np.minimum(du + s, dv + (L - s)) <= radius
        if keep.any():
            pts.append(shapely.get_coordinates(shapely.line_interpolate_point(geom, s[keep])))
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def _greedy_matches(a: np.ndarray, b: np.ndarray, radius: float) -> int:
    if len(a) == 0 or len(b) == 0:
        return 0
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    ia, ib = np.nonzero(d <= radius)
    order = np.argsort(d[ia, ib], kind="stable")
    used_a, used_b, n = set(), set(), 0
    for k in order:
        if ia[k] not in used_a and ib[k] not in used_b:
            used_a.add(ia[k])
            used_b.add(ib[k])
            n += 1
    return n


def topo_tile(pred, truth, mpp: float) -> float | None:
    """APPROXIMATE TOPO for one tile (see section header). None when both are empty."""
    gt_e, pr_e = graph_edges(truth), graph_edges(pred)
    if not gt_e and not pr_e:
        return None
    if not gt_e or not pr_e:
        return 0.0
    spacing, radius = TOPO_HOLE_SPACING_M / mpp, TOPO_PROPAGATION_M / mpp
    hole_r = TOPO_HOLE_RADIUS_M / mpp
    gt = _control_graph(gt_e, APLS_CONTROL_SPACING_M / mpp)
    seeds = list(gt.G.nodes)
    snaps = _snap([gt.G.nodes[n]["xy"] for n in seeds], pr_e, APLS_SNAP_BUFFER_M / mpp)
    cuts: dict[int, list[float]] = {}
    for s in snaps:
        if s is not None:
            cuts.setdefault(s[0], []).append(s[1])
    pr = _Graph(pr_e, cuts)
    holes_n = marbles_n = matched = 0
    for seed, snap in zip(seeds, snaps):
        holes = _samples_within(gt, seed, spacing, radius)
        marbles = _samples_within(pr, pr.cut_node[snap], spacing, radius) if snap is not None else np.zeros((0, 2))
        holes_n += len(holes)
        marbles_n += len(marbles)
        matched += _greedy_matches(holes, marbles, hole_r)
    p = matched / marbles_n if marbles_n else 0.0
    r = matched / holes_n if holes_n else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def mean_defined(values) -> float:
    """Mean over tiles, skipping None (both empty). 0 if nothing is defined."""
    v = [x for x in values if x is not None]
    return float(np.mean(v)) if v else 0.0


def combined_score(f1: float, apls: float, topo: float) -> float:
    """APPROXIMATE challenge score 0.5 F1 + 0.3 APLS + 0.2 TOPO (APLS/TOPO are approximations)."""
    w = COMBINED_WEIGHTS
    return w["f1"] * f1 + w["apls"] * apls + w["topo"] * topo
