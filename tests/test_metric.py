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
