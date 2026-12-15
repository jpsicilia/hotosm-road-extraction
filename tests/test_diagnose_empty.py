"""scripts/diagnose_empty.py: component filter, tile rules and the two empty-tile conventions."""

import importlib.util
import os

import shapely
from shapely.geometry import LineString, MultiLineString

spec = importlib.util.spec_from_file_location(
    "diagnose_empty", os.path.join(os.path.dirname(__file__), "..", "scripts", "diagnose_empty.py")
)
de = importlib.util.module_from_spec(spec)
spec.loader.exec_module(de)


def test_drop_short_components_uses_connected_length():
    long_a, long_b = LineString([(0, 0), (30, 0)]), LineString([(30, 0), (30, 30)])  # touching: 60 px together
    short = LineString([(100, 100), (110, 100)])  # isolated 10 px
    g = MultiLineString([long_a, long_b, short])
    kept = de.drop_short_components(g, 40)
    assert len(shapely.get_parts(kept)) == 2 and abs(kept.length - 60) < 1e-9
    assert de.drop_short_components(g, 61).is_empty
    assert de.drop_short_components(g, 0).equals(g)


def test_rules_and_conventions():
    m = 0.2953
    full = {"counts": (10.0, 10.0, 10.0, 10.0), "apls": 1.0, "topo": 1.0, "pred_empty": False, "len_m": 3.0}
    fp = {"counts": (0.0, 20.0, 0.0, 0.0), "apls": 0.0, "topo": 0.0, "pred_empty": False, "len_m": 6.0}
    tiles = [{"pmax": 0.9, "gt_empty": False, "rows": {"k": full}}, {"pmax": 0.35, "gt_empty": True, "rows": {"k": fp}}]
    gt_empty = [False, True]
    base = de.apply_rules(tiles, "k", 0.0, 0.0)
    assert base[1] is fp
    blanked = de.apply_rules(tiles, "k", 0.4, 0.0)  # the false positive has pmax 0.35 < 0.4
    assert blanked[1]["pred_empty"] and blanked[0] is full
    v0, v1 = de.score(blanked, [m, m], gt_empty, "V0"), de.score(blanked, [m, m], gt_empty, "V1")
    assert v0["combined_mix"] == v1["combined_mix"] == 1.0  # perfect tile + correctly empty tile
    v0b = de.score(base, [m, m], gt_empty, "V0")
    assert abs(v0b["apls_mix"] - 0.5) < 1e-9 and v0b["f1_mix"] < 1  # false positive: APLS 0 and extra length
    assert de.apply_rules(tiles, "k", 0.0, 10.0)[0]["pred_empty"]  # 3 m < 10 m: the true tile is blanked too


def test_close_gaps_needs_probability_along_the_bridge():
    import numpy as np
    from roadseg.vectorize import bridge_min_prob, close_gaps

    a, b = LineString([(10.5, 50.5), (40.5, 50.5)]), LineString([(55.5, 50.5), (90.5, 50.5)])  # 15 px gap
    field = np.zeros((100, 100), np.float32)
    field[50, 10:91] = 0.08  # weak road response across the gap
    assert abs(bridge_min_prob(field, np.array([40.5, 50.5]), np.array([55.5, 50.5])) - 0.08) < 1e-6
    assert len(close_gaps([a, b], 20)) == 3  # no probability condition: bridged
    assert len(close_gaps([a, b], 20, field=field, min_bridge_prob=0.05)) == 3
    assert len(close_gaps([a, b], 20, field=field, min_bridge_prob=0.10)) == 2  # too weak: not bridged
    assert len(close_gaps([a, b], 12, field=field, min_bridge_prob=0.05)) == 2  # gap longer than 12 px


def test_mosaic_clip_shifts_lines_into_each_tile():
    spec2 = importlib.util.spec_from_file_location(
        "mosaic_vectorize",
        os.path.join(os.path.dirname(__file__), "..", "scripts", "experiments", "mosaic_vectorize.py"),
    )
    mv = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(mv)
    g = MultiLineString([LineString([(100, 128), (400, 128)])])  # crosses from tile (0,0) into tile (1,0)
    left, right = mv.clip_to_tile(g, 0, 0), mv.clip_to_tile(g, 1, 0)
    assert abs(left.length - 156) < 1e-9 and abs(right.length - 144) < 1e-9
    assert right.bounds == (0.0, 128.0, 144.0, 128.0)
    assert mv.clip_to_tile(g, 0, 1).is_empty
