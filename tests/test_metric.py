import pytest
from shapely import affinity
from shapely.geometry import LineString, MultiLineString

from roadseg.metric import buffered_f1, tile_counts, weighted_total

MPP = 0.2953  # 1 m = 3.39 px
GT = MultiLineString([LineString([(10, 100), (240, 100)])])


def test_identical_is_perfect():
    assert tile_counts(GT, GT, MPP).f1 == pytest.approx(1.0)


def test_shift_inside_and_outside_buffer():
    assert tile_counts(affinity.translate(GT, 0, 3.0), GT, MPP).f1 == pytest.approx(1.0)  # 0.89 m
    assert tile_counts(affinity.translate(GT, 0, 4.0), GT, MPP).f1 == 0.0  # 1.18 m


def test_partial_recall():
    half = MultiLineString([LineString([(10, 100), (125, 100)])])
    c = tile_counts(half, GT, MPP)
    assert c.precision == pytest.approx(1.0)
    # the 1 m buffer around the prediction also extends 1/MPP px beyond its end
    assert c.recall == pytest.approx((115 + 1 / MPP) / 230)


def test_empty_cases_are_micro_averaged():
    empty = MultiLineString()
    c = buffered_f1([empty, GT], [empty, GT], [MPP, MPP])
    assert c.f1 == pytest.approx(1.0)
    fp = buffered_f1([GT], [empty], [MPP])  # false positive on an empty tile
    assert fp.pred_len > 0 and fp.f1 == 0.0
    both = buffered_f1([GT, GT], [GT, empty], [MPP, MPP])
    assert both.precision == pytest.approx(0.5) and both.recall == pytest.approx(1.0)


def test_weighted_total():
    assert weighted_total({"Freetown": 1.0, "Nairobi": 0.0, "Stellenbosch": 0.0}) == pytest.approx(0.92)


# ---------- APPROXIMATE APLS / TOPO ----------
from roadseg.metric import apls_tile, combined_score, graph_edges, topo_tile  # noqa: E402

CROSS = MultiLineString([LineString([(0, 128), (256, 128)]), LineString([(128, 0), (128, 256)])])


@pytest.mark.parametrize("fn", [apls_tile, topo_tile])
def test_identical_graph_scores_one(fn):
    assert fn(CROSS, CROSS, MPP) == pytest.approx(1.0)


@pytest.mark.parametrize("fn", [apls_tile, topo_tile])
def test_empty_cases(fn):
    empty = MultiLineString()
    assert fn(empty, empty, MPP) is None  # skipped in the tile mean
    assert fn(empty, CROSS, MPP) == 0.0
    assert fn(CROSS, empty, MPP) == 0.0


@pytest.mark.parametrize("fn", [apls_tile, topo_tile])
def test_small_shift_is_tolerated_large_is_not(fn):
    assert fn(affinity.translate(CROSS, 2 / MPP, 0), CROSS, MPP) > 0.9  # 2 m < 4 m buffer
    assert fn(affinity.translate(CROSS, 10 / MPP, 10 / MPP), CROSS, MPP) < 0.2  # 14 m


def test_apls_punishes_a_gap_much_more_than_f1():
    """A 3 m gap at the junction barely changes F1 but breaks most shortest paths."""
    g = 1.5 / MPP
    gapped = MultiLineString(
        [
            LineString([(0, 128), (128 - g, 128)]),
            LineString([(128 + g, 128), (256, 128)]),
            LineString([(128, 0), (128, 128 - g)]),
            LineString([(128, 128 + g), (128, 256)]),
        ]
    )
    f1 = tile_counts(gapped, CROSS, MPP).f1
    apls = apls_tile(gapped, CROSS, MPP)
    assert f1 > 0.98 and apls < 0.7, (f1, apls)


def test_graph_edges_splits_at_junctions():
    assert len(graph_edges(CROSS)) == 4


def test_combined_weights():
    assert combined_score(1.0, 0.0, 0.0) == pytest.approx(0.5)
    assert combined_score(0.0, 1.0, 0.0) == pytest.approx(0.3)
    assert combined_score(0.0, 0.0, 1.0) == pytest.approx(0.2)
