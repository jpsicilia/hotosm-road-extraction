"""Mask -> MultiLineString in tile pixel coordinates.

`thin_mask` and `paths` are copied verbatim from the Zindi starter notebook (cell 10), via
scripts/experiments/e01_round_trip.py. `vectorize` follows the starter's predict_geometry (cell 11) at 256 px,
without the 128 px round trip (D5).
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import shapely
from scipy.ndimage import label
from shapely.geometry import LineString, MultiLineString

from .config import EMPTY_WKT

MIN_COMPONENT_PIXELS = 12
SIMPLIFY_TOLERANCE = 0.6
MAX_VERTICES = 4096
WKT_DECIMALS = 3
REFINE_DIRECTION_WINDOW = 3  # trace points on each side used for the local direction
REFINE_MAX_OFFSET = 4.0  # px searched on each side of the skeleton point
REFINE_STEP = 0.25  # px between samples along the normal


# ---------- copied verbatim from the starter notebook (cell 10); only the layout was changed, by ruff format ----------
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


# --------------------------------------------------------------------------


def skeletonize(binary: np.ndarray) -> np.ndarray:
    """Boolean skeleton of a binary mask (starter Zhang–Suen with a 1 px zero border)."""
    return thin_mask(np.pad(binary.astype(np.uint8), 1))[1:-1, 1:-1] > 0


def _bilinear(field: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sample `field` at continuous (x, y) with pixel centres at index + 0.5; zero outside."""
    h, w = field.shape
    padded = np.pad(field, 1)
    fx = np.clip(x - 0.5 + 1.0, 0.0, w + 1 - 1e-6)
    fy = np.clip(y - 0.5 + 1.0, 0.0, h + 1 - 1e-6)
    x0 = np.floor(fx).astype(int)
    y0 = np.floor(fy).astype(int)
    x1 = np.minimum(x0 + 1, w + 1)
    y1 = np.minimum(y0 + 1, h + 1)
    ax, ay = fx - x0, fy - y0
    return (1 - ay) * ((1 - ax) * padded[y0, x0] + ax * padded[y0, x1]) + ay * (
        (1 - ax) * padded[y1, x0] + ax * padded[y1, x1]
    )


def refine_trace(
    points: np.ndarray,
    field: np.ndarray,
    half_window: int = REFINE_DIRECTION_WINDOW,
    max_offset: float = REFINE_MAX_OFFSET,
    step: float = REFINE_STEP,
) -> np.ndarray:
    """Move each skeleton point to the centroid of `field` along the local normal.

    Zhang–Suen thinning is not symmetric (it peels one side first), which leaves the skeleton
    ~0.2 px off the band centre. Sampling the band across the line with bilinear interpolation and
    taking the centroid of the contiguous run around the point removes that bias. `field` is the
    binary mask or a probability map restricted to it; points are (x, y) in pixels.
    """
    n = len(points)
    if n < 2:
        return points
    idx = np.arange(n)
    lo = np.clip(idx - half_window, 0, n - 1)
    hi = np.clip(idx + half_window, 0, n - 1)
    tangent = points[hi] - points[lo]
    norm = np.linalg.norm(tangent, axis=1, keepdims=True)
    tangent = np.divide(tangent, norm, out=np.zeros_like(tangent), where=norm > 0)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    offsets = np.arange(-max_offset, max_offset + step / 2, step)
    sx = points[:, 0:1] + offsets[None, :] * normal[:, 0:1]
    sy = points[:, 1:2] + offsets[None, :] * normal[:, 1:2]
    prof = _bilinear(field, sx, sy)  # (n, k)
    # Keep only the contiguous run of positive values that contains the point itself.
    centre = len(offsets) // 2
    pos = prof > 1e-6
    left = np.cumprod(pos[:, centre::-1], axis=1)[:, ::-1]
    right = np.cumprod(pos[:, centre:], axis=1)[:, 1:]
    run = np.concatenate([left, right], axis=1).astype(bool)
    weights = np.where(run, prof, 0.0)
    total = weights.sum(axis=1)
    shift = np.divide((weights * offsets[None, :]).sum(axis=1), total, out=np.zeros(n), where=total > 0)
    ok = (norm[:, 0] > 0) & pos[:, centre]
    shift = np.where(ok, shift, 0.0)
    return points + shift[:, None] * normal


def trace_lines(
    binary: np.ndarray,
    min_component_pixels: int = MIN_COMPONENT_PIXELS,
    simplify_tolerance: float = SIMPLIFY_TOLERANCE,
    refine: bool = True,
    field: np.ndarray | None = None,
) -> list[LineString]:
    """Binary mask (H, W) -> list of simplified LineStrings, before any post-processing.

    Lines meet only at shared end points (skeleton junctions), which post-processing relies on.
    """
    binary = np.asarray(binary) > 0
    skeleton = skeletonize(binary)
    components, _ = label(skeleton, structure=np.ones((3, 3), dtype=bool))
    keep = np.bincount(components.ravel()) >= min_component_pixels
    keep[0] = False
    if refine:
        f = binary.astype(np.float64) if field is None else np.where(binary, field, 0.0).astype(np.float64)
    traces = list(paths(keep[components]))
    point_lists = []
    for trace in traces:
        pts = np.array([(col + 0.5, row + 0.5) for row, col in trace], dtype=np.float64)
        point_lists.append(refine_trace(pts, f) if refine else pts)
    if refine:
        # Traces meeting at a junction (or closing a loop) share their end pixel. Refining each
        # trace on its own moves that shared end differently and disconnects the graph (APLS
        # dropped from 0.94 to 0.78 on the round trip), so give all of them the mean position.
        ends: dict[tuple, list] = {}
        for k, trace in enumerate(traces):
            for idx in (0, len(trace) - 1):
                ends.setdefault(tuple(trace[idx]), []).append((k, idx))
        for members in ends.values():
            if len(members) > 1:
                mean = np.mean([point_lists[k][idx] for k, idx in members], axis=0)
                for k, idx in members:
                    point_lists[k][idx] = mean
    lines = []
    for pts in point_lists:
        line = LineString(pts).simplify(simplify_tolerance)
        if line.length > 0:
            lines.append(line)
    return lines


def vectorize(
    binary: np.ndarray,
    min_component_pixels: int = MIN_COMPONENT_PIXELS,
    simplify_tolerance: float = SIMPLIFY_TOLERANCE,
    max_vertices: int = MAX_VERTICES,
    refine: bool = True,
    field: np.ndarray | None = None,
    mpp: float | None = None,
    close_gaps_m: float = 0.0,
    prune_spurs_m: float = 0.0,
):
    """Binary mask (H, W) -> MultiLineString in pixel coordinates (pixel centre = index + 0.5).

    refine: sub-pixel centring of the skeleton (see `refine_trace`); required for |shift| < 0.05 px.
    field:  optional map to centre on (e.g. probabilities); defaults to the binary mask itself.
            Values outside the binary mask are ignored.
    close_gaps_m, prune_spurs_m: optional post-processing (see `postprocess_lines`), off (0) by
            default; both are in metres and need the tile's `mpp`.
    """
    lines = trace_lines(binary, min_component_pixels, simplify_tolerance, refine, field)
    lines = postprocess_lines(lines, mpp, close_gaps_m, prune_spurs_m)
    return finalise(lines, max_vertices)


def finalise(lines: list[LineString], max_vertices: int = MAX_VERTICES) -> MultiLineString:
    """Cap the vertex count (longest lines first) and build the MultiLineString."""
    if sum(len(line.coords) for line in lines) > max_vertices:
        kept, remaining = [], max_vertices
        for line in sorted(lines, key=lambda line: line.length, reverse=True):
            if len(line.coords) <= remaining:
                kept.append(line)
                remaining -= len(line.coords)
        lines = kept
    return MultiLineString(lines)


# ---------- optional post-processing (off by default; tuned offline with scripts/tune_offline.py) ----------
GAP_MAX_ANGLE_DEG = 45.0  # each loose end must point within this angle of the other end
END_DIRECTION_PX = 6.0  # length of line, back from the tip, used to estimate where an end points


def _end_key(pt) -> tuple:
    return (round(float(pt[0]), 6), round(float(pt[1]), 6))


def _end_degrees(lines: list[LineString]) -> Counter:
    """Number of line ends at each end point (a junction of 3 lines has degree 3)."""
    deg: Counter = Counter()
    for line in lines:
        deg[_end_key(line.coords[0])] += 1
        deg[_end_key(line.coords[-1])] += 1
    return deg


def _end_direction(line: LineString, at_start: bool, length_px: float = END_DIRECTION_PX) -> np.ndarray:
    """Unit vector pointing out of the line at one of its ends."""
    d = min(length_px, line.length)
    tip = np.asarray(line.coords[0] if at_start else line.coords[-1], dtype=np.float64)
    back = np.asarray(line.interpolate(d if at_start else line.length - d).coords[0], dtype=np.float64)
    v = tip - back
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def bridge_min_prob(field: np.ndarray, a: np.ndarray, b: np.ndarray, step_px: float = 1.0) -> float:
    """Lowest value of `field` sampled every `step_px` along the segment a -> b (ends included)."""
    n = max(2, int(np.ceil(np.linalg.norm(b - a) / step_px)) + 1)
    t = np.linspace(0.0, 1.0, n)
    pts = a[None, :] + t[:, None] * (b - a)[None, :]
    return float(_bilinear(np.asarray(field, dtype=np.float64), pts[:, 0], pts[:, 1]).min())


def close_gaps(
    lines: list[LineString],
    max_gap_px: float,
    max_angle_deg: float = GAP_MAX_ANGLE_DEG,
    field: np.ndarray | None = None,
    min_bridge_prob: float = 0.0,
) -> list[LineString]:
    """Bridge pairs of loose ends (degree 1) closer than `max_gap_px` that point at each other.

    Both ends must point within `max_angle_deg` of the segment joining them, and the two ends must
    belong to different lines. Pairs are taken greedily, shortest gap first, each end used once.
    A bridge is added as its own 2-point line sharing both end points, so the graph connects.
    Ends at the tile border point outwards and so are not bridged to anything inside.
    field / min_bridge_prob (> 0): also require the probability map to stay >= min_bridge_prob along the bridge.
    """
    if max_gap_px <= 0 or len(lines) < 2:
        return list(lines)
    deg = _end_degrees(lines)
    ends = []  # (line index, tip, outward direction)
    for k, line in enumerate(lines):
        if _end_key(line.coords[0]) == _end_key(line.coords[-1]):
            continue  # closed loop
        for at_start in (True, False):
            tip = line.coords[0] if at_start else line.coords[-1]
            if deg[_end_key(tip)] == 1:
                ends.append((k, np.asarray(tip, dtype=np.float64), _end_direction(line, at_start)))
    cos_max = np.cos(np.radians(max_angle_deg))
    candidates = []
    for i in range(len(ends)):
        for j in range(i + 1, len(ends)):
            (ki, pi, di), (kj, pj, dj) = ends[i], ends[j]
            if ki == kj:
                continue
            v = pj - pi
            dist = float(np.linalg.norm(v))
            if dist == 0 or dist > max_gap_px:
                continue
            u = v / dist
            if np.dot(di, u) >= cos_max and np.dot(dj, -u) >= cos_max:
                if field is not None and min_bridge_prob > 0 and bridge_min_prob(field, pi, pj) < min_bridge_prob:
                    continue
                candidates.append((dist, i, j))
    used, bridges = set(), []
    for _, i, j in sorted(candidates):
        if i in used or j in used:
            continue
        used.update((i, j))
        bridges.append(LineString([ends[i][1], ends[j][1]]))
    return list(lines) + bridges


def prune_spurs(lines: list[LineString], max_len_px: float) -> list[LineString]:
    """Remove short branches: lines shorter than `max_len_px` with one loose end (degree 1) and the
    other end on a junction (degree >= 3) where at least two other lines remain and one of them is
    longer than the branch. One pass, so a short dead-end road made of several pieces survives.
    """
    if max_len_px <= 0:
        return list(lines)
    deg = _end_degrees(lines)
    incident: dict[tuple, list[int]] = {}
    for k, line in enumerate(lines):
        for pt in (line.coords[0], line.coords[-1]):
            incident.setdefault(_end_key(pt), []).append(k)
    dropped: set[int] = set()
    for k, line in enumerate(lines):
        if line.length >= max_len_px:
            continue
        a, b = _end_key(line.coords[0]), _end_key(line.coords[-1])
        if a == b:
            continue
        if deg[a] == 1 and deg[b] >= 3:
            junction = b
        elif deg[b] == 1 and deg[a] >= 3:
            junction = a
        else:
            continue
        others = [m for m in incident[junction] if m != k and m not in dropped]
        if len(others) >= 2 and max(lines[m].length for m in others) > line.length:
            dropped.add(k)
    return [line for k, line in enumerate(lines) if k not in dropped]


def postprocess_lines(
    lines: list[LineString], mpp: float | None = None, close_gaps_m: float = 0.0, prune_spurs_m: float = 0.0
) -> list[LineString]:
    """Prune short spurs, then close gaps. Distances in metres, converted with the tile's mpp."""
    if close_gaps_m <= 0 and prune_spurs_m <= 0:
        return lines
    if not mpp:
        raise ValueError("close_gaps_m / prune_spurs_m need the tile's metres_per_pixel (mpp)")
    if prune_spurs_m > 0:
        lines = prune_spurs(lines, prune_spurs_m / mpp)
    if close_gaps_m > 0:
        lines = close_gaps(lines, close_gaps_m / mpp)
    return lines


def to_wkt(geom) -> str:
    """Submission WKT: always MULTILINESTRING, rounded, `MULTILINESTRING EMPTY` when empty."""
    if geom is None or geom.is_empty:
        return EMPTY_WKT
    if geom.geom_type == "LineString":
        geom = MultiLineString([geom])
    return shapely.to_wkt(geom, rounding_precision=WKT_DECIMALS)
