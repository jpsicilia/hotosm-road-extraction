"""Write and check the submission CSV: `ID,geometry,metres_per_pixel` (last column blank).

One row per test tile; geometry is a WKT MULTILINESTRING in the 256x256 tile pixel frame, or
`MULTILINESTRING EMPTY`.
"""

from __future__ import annotations

import csv

import shapely

from .config import EMPTY_WKT, TILE_SIZE
from .vectorize import to_wkt

COLUMNS = ["ID", "geometry", "metres_per_pixel"]
COORD_TOLERANCE = 1e-6


def write_submission(path: str, ids, geoms, expected_ids=None) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for tile_id, g in zip(ids, geoms, strict=True):
            w.writerow([tile_id, to_wkt(g), ""])
    errors = check_submission(path, expected_ids)
    if errors:
        raise ValueError("Invalid submission:\n" + "\n".join(errors[:20]))


def check_submission(path: str, expected_ids=None, size: int = TILE_SIZE) -> list[str]:
    """Return a list of problems (empty list = valid)."""
    errors: list[str] = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != COLUMNS:
            return [f"header is {header}, expected {COLUMNS}"]
        rows = list(reader)
    seen = set()
    for n, row in enumerate(rows, start=2):
        if len(row) != 3:
            errors.append(f"line {n}: {len(row)} columns")
            continue
        tile_id, wkt, mpp = row
        if tile_id in seen:
            errors.append(f"line {n}: duplicate ID {tile_id}")
        seen.add(tile_id)
        if mpp != "":
            errors.append(f"line {n}: metres_per_pixel must be blank, got {mpp!r}")
        if wkt == EMPTY_WKT:
            continue
        try:
            g = shapely.from_wkt(wkt)
        except Exception as exc:  # shapely raises GEOSException / various
            errors.append(f"line {n}: unparsable WKT ({exc})")
            continue
        if g.geom_type != "MultiLineString":
            errors.append(f"line {n}: {g.geom_type}, expected MultiLineString")
            continue
        if g.is_empty:
            errors.append(f"line {n}: empty geometry must be written as {EMPTY_WKT!r}")
            continue
        xmin, ymin, xmax, ymax = g.bounds
        if (
            xmin < -COORD_TOLERANCE
            or ymin < -COORD_TOLERANCE
            or xmax > size + COORD_TOLERANCE
            or ymax > size + COORD_TOLERANCE
        ):
            errors.append(f"line {n}: coordinates outside [0, {size}]: {g.bounds}")
        if any(p.length == 0 for p in shapely.get_parts(g)):
            errors.append(f"line {n}: zero-length LineString")
    if expected_ids is not None:
        expected = set(expected_ids)
        missing, extra = expected - seen, seen - expected
        if missing:
            errors.append(f"{len(missing)} test IDs missing, e.g. {sorted(missing)[:3]}")
        if extra:
            errors.append(f"{len(extra)} unknown IDs, e.g. {sorted(extra)[:3]}")
    return errors
