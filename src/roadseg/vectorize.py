"""Mask -> MultiLineString in tile pixel coordinates.

`thin_mask` and `paths` are copied verbatim from the Zindi starter notebook (cell 10), via
scripts/e01_round_trip.py. `vectorize` follows the starter's predict_geometry (cell 11) at 256 px,
without the 128 px round trip (D5).
"""
from __future__ import annotations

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


# ---------- copied verbatim from the starter notebook (cell 10) ----------
def thin_mask(binary):
    """Thin a padded binary mask with the Zhang–Suen algorithm."""
    mask = (binary > 0).astype(np.uint8)
    center = mask[1:-1, 1:-1]
    neighbors = (mask[:-2, 1:-1], mask[:-2, 2:], mask[1:-1, 2:], mask[2:, 2:],
                 mask[2:, 1:-1], mask[2:, :-2], mask[1:-1, :-2], mask[:-2, :-2])
    north, _, east, _, south, _, west, _ = neighbors
    while True:
        changed = False
        for a, b, c, d in ((north, east, south, west), (east, north, west, south)):
            count = sum(neighbors)
            transitions = sum((n == 0).astype(np.uint8) & following
                              for n, following in zip(neighbors, neighbors[1:] + neighbors[:1]))
            delete = ((center != 0) & (count >= 2) & (count <= 6) & (transitions == 1)
                      & (a * b * c == 0) & (b * c * d == 0))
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
    return ((1 - ay) * ((1 - ax) * padded[y0, x0] + ax * padded[y0, x1])
            + ay * ((1 - ax) * padded[y1, x0] + ax * padded[y1, x1]))


def refine_trace(points: np.ndarray, field: np.ndarray, half_window: int = REFINE_DIRECTION_WINDOW,
                 max_offset: float = REFINE_MAX_OFFSET, step: float = REFINE_STEP) -> np.ndarray:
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
    shift = np.divide((weights * offsets[None, :]).sum(axis=1), total,
                      out=np.zeros(n), where=total > 0)
    ok = (norm[:, 0] > 0) & pos[:, centre]
    shift = np.where(ok, shift, 0.0)
    return points + shift[:, None] * normal


def vectorize(binary: np.ndarray, min_component_pixels: int = MIN_COMPONENT_PIXELS,
              simplify_tolerance: float = SIMPLIFY_TOLERANCE, max_vertices: int = MAX_VERTICES,
              refine: bool = True, field: np.ndarray | None = None):
    """Binary mask (H, W) -> MultiLineString in pixel coordinates (pixel centre = index + 0.5).

    refine: sub-pixel centring of the skeleton (see `refine_trace`); required for |shift| < 0.05 px.
    field:  optional map to centre on (e.g. probabilities); defaults to the binary mask itself.
            Values outside the binary mask are ignored.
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
    if sum(len(line.coords) for line in lines) > max_vertices:
        kept, remaining = [], max_vertices
        for line in sorted(lines, key=lambda line: line.length, reverse=True):
            if len(line.coords) <= remaining:
                kept.append(line)
                remaining -= len(line.coords)
        lines = kept
    return MultiLineString(lines)


def to_wkt(geom) -> str:
    """Submission WKT: always MULTILINESTRING, rounded, `MULTILINESTRING EMPTY` when empty."""
    if geom is None or geom.is_empty:
        return EMPTY_WKT
    if geom.geom_type == "LineString":
        geom = MultiLineString([geom])
    return shapely.to_wkt(geom, rounding_precision=WKT_DECIMALS)
