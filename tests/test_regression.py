"""Non-regression: one fixed synthetic tile through the vectoriser and the metric, against stored reference values.

The tile has a junction, a curve and a closed loop. The "prediction" is drawn from slightly different lines (an offset
road, a gap, a false spur, a short end and a missing road), so that no score is trivially 0 or 1. Nothing here is random.

If a change is MEANT to alter these values, regenerate the reference and explain the new numbers in the commit:

    .venv/bin/python tests/test_regression.py
"""

import json
import os

import numpy as np
import pytest
import shapely

from conftest import ROOT  # also puts src/ on the path
from roadseg.geometry import distance_map, parse_wkt
from roadseg.metric import apls_tile, combined_score, tile_counts, topo_tile
from roadseg.vectorize import to_wkt, vectorize

REFERENCE = os.path.join(ROOT, "tests", "data", "regression_tile.json")
MPP = 0.2953  # Freetown
THRESHOLD = 0.15
TRUTH = (
    "MULTILINESTRING ((0 80.3, 120.4 84.7, 256 78.2), (120.4 84.7, 131.6 160.2, 118.9 256), "
    "(170.5 120.5, 220.5 120.5, 220.5 170.5, 170.5 170.5, 170.5 120.5), (20.2 150.1, 70.8 210.6))"
)
DRAWN = (
    "MULTILINESTRING ((0 81.1, 120.4 85.3, 195.2 81.9), (204.8 81.4, 256 78.9), (120.4 85.3, 131.1 160.2, 119.2 244.5), "
    "(131.1 160.2, 152.3 174.6), (170.9 120.2, 220.1 120.9, 220.8 170.1, 170.2 170.8, 170.9 120.2))"
)


def run_tile() -> dict:
    """Synthetic probability map -> lines -> scores, with the same calls as roadseg.predict."""
    truth = parse_wkt(TRUTH)
    prob = np.exp(-(distance_map(parse_wkt(DRAWN)) ** 2) / (2 * 1.5**2)).astype(np.float32)
    pred = vectorize(prob >= THRESHOLD, field=prob)
    c = tile_counts(pred, truth, MPP)
    apls, topo = apls_tile(pred, truth, MPP), topo_tile(pred, truth, MPP)
    scores = {"precision": c.precision, "recall": c.recall, "f1": c.f1, "apls": apls, "topo": topo}
    return {"wkt": to_wkt(pred), "scores": {**scores, "combined": combined_score(c.f1, apls, topo)}}


def test_fixed_tile_matches_reference():
    with open(REFERENCE, encoding="utf-8") as f:
        expected = json.load(f)
    got = run_tile()
    lines, ref_lines = (shapely.get_parts(shapely.from_wkt(r["wkt"])) for r in (got, expected))
    assert [len(line.coords) for line in lines] == [len(line.coords) for line in ref_lines]
    # The WKT has 3 decimals: allow the last one to round either way on another platform.
    np.testing.assert_allclose(shapely.get_coordinates(lines), shapely.get_coordinates(ref_lines), rtol=0, atol=2e-3)
    assert got["scores"] == pytest.approx(expected["scores"], rel=0, abs=1e-6)


if __name__ == "__main__":
    with open(REFERENCE, "w", encoding="utf-8") as f:
        json.dump(run_tile(), f, indent=1)
        f.write("\n")
    print(f"Wrote {REFERENCE}")
