"""Evaluation metrics.

Buffered centreline F1 (50 % of the challenge score), following the challenge page: precision is
the length of the predicted centrelines inside a 1 m buffer around the ground truth, recall the
length of the ground truth inside a 1 m buffer around the prediction; lengths are summed over all
tiles before computing P, R and F1 (micro). The organisers' exact implementation is not public,
so this is our reading of the description, not the official code.

APLS (30 %) and TOPO (20 %) are NOT implemented: their parameters are not published.

`shift_terms` / `estimate_shift` are the systematic-offset estimator from E01
(scripts/e01_round_trip.py), unchanged except for packaging.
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


# ---------- systematic shift estimator (from scripts/e01_round_trip.py) ----------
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
