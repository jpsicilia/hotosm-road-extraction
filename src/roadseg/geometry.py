"""Geometry helpers: WKT parsing and rasterisation in the tile pixel frame.

Coordinate convention (CLAUDE.md): (0, 0) is the top-left corner of the tile; pixel (row i, col j)
covers [j, j+1) x [i, i+1), so its centre is (j + 0.5, i + 0.5) in (x, y).
"""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString

from .config import TILE_SIZE


def parse_wkt(wkt: str):
    """Parse a label/submission WKT. Returns a (possibly empty) MultiLineString."""
    geom = shapely.from_wkt(wkt)
    if geom.is_empty:
        return MultiLineString()
    if geom.geom_type == "LineString":
        return MultiLineString([geom])
    return geom


def line_parts(geom) -> list[LineString]:
    """Non-degenerate LineString parts of a geometry."""
    if geom is None or geom.is_empty:
        return []
    return [g for g in shapely.get_parts(geom) if g.geom_type == "LineString" and g.length > 0]


def segments(geom) -> np.ndarray:
    """All non-degenerate segments as an (N, 2, 2) array of ((x0, y0), (x1, y1))."""
    out = []
    for line in line_parts(geom):
        c = np.asarray(line.coords, dtype=np.float64)[:, :2]
        seg = np.stack([c[:-1], c[1:]], axis=1)
        keep = np.any(seg[:, 0] != seg[:, 1], axis=1)
        out.append(seg[keep])
    return np.concatenate(out) if out else np.zeros((0, 2, 2))


def distance_map(geom, size: int = TILE_SIZE, max_dist: float = np.inf) -> np.ndarray:
    """Exact Euclidean distance from every pixel centre to the polyline(s); inf if no geometry.

    When `max_dist` is finite, only pixels within `max_dist` of a segment get a finite value
    (the others stay inf), which keeps the cost proportional to the band area.
    """
    dist = np.full((size, size), np.inf)
    centres = np.arange(size) + 0.5
    for (x0, y0), (x1, y1) in segments(geom):
        if np.isfinite(max_dist):
            pad = max_dist + 1.0
            c0 = max(int(np.floor(min(x0, x1) - pad)), 0)
            c1 = min(int(np.ceil(max(x0, x1) + pad)), size)
            r0 = max(int(np.floor(min(y0, y1) - pad)), 0)
            r1 = min(int(np.ceil(max(y0, y1) + pad)), size)
            if c0 >= c1 or r0 >= r1:
                continue
        else:
            c0, c1, r0, r1 = 0, size, 0, size
        px = centres[c0:c1][None, :]
        py = centres[r0:r1][:, None]
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((px - x0) * dx + (py - y0) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
        d = np.hypot(px - (x0 + t * dx), py - (y0 + t * dy))
        np.minimum(dist[r0:r1, c0:c1], d, out=dist[r0:r1, c0:c1])
    return dist


def band_mask(geom, width: float = 5.0, size: int = TILE_SIZE) -> np.ndarray:
    """Binary uint8 mask of pixels whose centre lies within width/2 of a centreline.

    Unlike PIL's `ImageDraw.line` (used by the starter), this is symmetric about the true line in
    the pixel-centre convention, so it adds no systematic offset.
    """
    half = width / 2.0
    return (distance_map(geom, size, max_dist=half) <= half).astype(np.uint8)
