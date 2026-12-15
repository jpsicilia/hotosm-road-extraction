"""Optional vectoriser post-processing: gap closing and spur pruning (both off by default)."""

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, MultiLineString

from roadseg.geometry import band_mask, parse_wkt
from roadseg.vectorize import close_gaps, postprocess_lines, prune_spurs, vectorize

MPP = 0.2953  # Freetown: 1 m = 3.39 px


def n_parts(lines) -> int:
    """Connected pieces after merging lines that share end points."""
    merged = shapely.line_merge(MultiLineString(list(lines)))
    return 1 if merged.geom_type == "LineString" else len(merged.geoms)


def n_components(lines) -> int:
    """Connected components: lines touching anywhere count as one (union-find)."""
    parts = list(lines)
    parent = list(range(len(parts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            if parts[i].distance(parts[j]) < 1e-6:
                parent[find(i)] = find(j)
    return len({find(i) for i in range(len(parts))})


# ---------- gap closing on lines ----------
def test_close_gaps_bridges_collinear_ends():
    a = LineString([(10, 100), (100, 100)])
    b = LineString([(108, 100), (200, 100)])
    out = close_gaps([a, b], max_gap_px=10)
    assert len(out) == 3 and n_parts(out) == 1
    assert out[2].length == pytest.approx(8)


def test_close_gaps_respects_distance():
    a = LineString([(10, 100), (100, 100)])
    b = LineString([(108, 100), (200, 100)])
    assert close_gaps([a, b], max_gap_px=5) == [a, b]


def test_close_gaps_needs_both_ends_pointing_at_each_other():
    a = LineString([(10, 100), (100, 100)])
    side = LineString([(10, 106), (100, 106)])  # parallel neighbour: ends 6 px apart, side by side
    assert len(close_gaps([a, side], max_gap_px=10)) == 2
    across = LineString([(104, 10), (104, 92)])  # its end points down, a's end points right
    assert len(close_gaps([a, across], max_gap_px=10)) == 2


def test_close_gaps_ignores_junction_ends_and_same_line():
    # Ends at a junction (degree 3) are not loose.
    l1, l2, l3 = (
        LineString([(10, 100), (100, 100)]),
        LineString([(100, 100), (100, 10)]),
        LineString([(100, 100), (100, 190)]),
    )
    far = LineString([(106, 100), (200, 100)])
    assert len(close_gaps([l1, l2, l3, far], max_gap_px=10)) == 4
    # A U-shaped line whose two ends face each other is not closed onto itself.
    u = LineString([(100, 100), (60, 100), (60, 108), (100, 108)])
    assert len(close_gaps([u], max_gap_px=20)) == 1


def test_close_gaps_uses_each_end_once():
    a = LineString([(10, 100), (100, 100)])
    b = LineString([(106, 100), (200, 100)])
    c = LineString([(108, 101), (200, 140)])  # also near a's end, but farther than b
    out = close_gaps([a, b, c], max_gap_px=10)
    assert len(out) == 4  # one bridge only, to b (6 px)
    assert out[3].length == pytest.approx(6)


# ---------- spur pruning on lines ----------
def _t_junction(spur_len):
    return [
        LineString([(10, 100), (128, 100)]),
        LineString([(128, 100), (250, 100)]),
        LineString([(128, 100), (128, 100 - spur_len)]),
    ]


def test_prune_spurs_removes_short_branch():
    out = prune_spurs(_t_junction(5), max_len_px=10)
    assert len(out) == 2 and all(line.length > 100 for line in out)


def test_prune_spurs_keeps_long_branch_and_isolated_lines():
    assert len(prune_spurs(_t_junction(40), max_len_px=10)) == 3
    lone = [LineString([(10, 10), (15, 10)])]  # short but not attached to a junction
    assert prune_spurs(lone, max_len_px=10) == lone


def test_prune_spurs_keeps_one_of_two_short_forks():
    """A road ending in a short fork: drop one prong, never both (that would shorten the road)."""
    lines = [
        LineString([(10, 100), (128, 100)]),
        LineString([(128, 100), (133, 95)]),
        LineString([(128, 100), (133, 105)]),
    ]
    assert len(prune_spurs(lines, max_len_px=10)) == 2


def test_postprocess_off_by_default_and_needs_mpp():
    lines = _t_junction(5)
    assert postprocess_lines(lines) is lines
    with pytest.raises(ValueError):
        postprocess_lines(lines, mpp=None, prune_spurs_m=2)


# ---------- end to end on masks ----------
def test_vectorize_closes_gap_in_mask():
    gt = parse_wkt("MULTILINESTRING ((20 128.3, 236 128.3))")
    mask = band_mask(gt, 5.0)
    mask[:, 124:132] = 0  # 8 px hole across the road
    plain = vectorize(mask)
    closed = vectorize(mask, mpp=MPP, close_gaps_m=5.0)
    assert n_components(plain.geoms) == 2
    assert n_components(closed.geoms) == 1
    assert len(closed.geoms) == len(plain.geoms) + 1


def test_vectorize_prunes_spur_in_mask():
    gt = parse_wkt("MULTILINESTRING ((20 128.3, 236 128.3))")
    mask = band_mask(gt, 5.0)
    mask[118:128, 126:131] = 1  # 5 px wide stub sticking ~8 px out of the band
    plain = vectorize(mask)
    pruned = vectorize(mask, mpp=MPP, prune_spurs_m=4.0)
    assert len(plain.geoms) == 3  # skeleton: two halves of the road plus the stub
    assert len(pruned.geoms) == 2
    assert pruned.length > 200


def test_vectorize_defaults_unchanged():
    gt = parse_wkt("MULTILINESTRING ((20 20, 230 40, 240 250), (0 200, 256 210))")
    mask = band_mask(gt, 5.0)
    a = vectorize(mask)
    b = vectorize(mask, mpp=MPP, close_gaps_m=0, prune_spurs_m=0)
    assert a.equals_exact(b, 0)


def test_postprocessed_lines_stay_inside_tile():
    rng = np.random.default_rng(0)
    for _ in range(20):
        mask = band_mask(
            parse_wkt(
                f"MULTILINESTRING (({rng.uniform(0, 256)} 0, {rng.uniform(0, 256)} 256), "
                f"(0 {rng.uniform(0, 256)}, 256 {rng.uniform(0, 256)}))"
            ),
            5.0,
        )
        mask[:, 100:108] = 0
        g = vectorize(mask, mpp=MPP, close_gaps_m=5, prune_spurs_m=4)
        if not g.is_empty:
            xmin, ymin, xmax, ymax = g.bounds
            assert xmin >= 0 and ymin >= 0 and xmax <= 256 and ymax <= 256
