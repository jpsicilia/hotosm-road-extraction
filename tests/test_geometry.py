import numpy as np

from roadseg.geometry import band_mask, distance_map, parse_wkt


def test_horizontal_band_is_centred_on_pixel_centres():
    # Line at y = 10.5 passes through the centres of row 10; a 5 px band covers rows 8..12.
    m = band_mask(parse_wkt("MULTILINESTRING ((0 10.5, 256 10.5))"), 5.0)
    rows = np.where(m.any(axis=1))[0]
    assert rows.tolist() == [8, 9, 10, 11, 12]
    assert m[8:13].all()


def test_band_is_symmetric_under_reflection():
    gt = parse_wkt("MULTILINESTRING ((13.2 40.7, 200.4 180.1, 230 20))")
    flipped = parse_wkt("MULTILINESTRING ((242.8 40.7, 55.6 180.1, 26 20))")  # x -> 256 - x
    assert np.array_equal(band_mask(gt)[:, ::-1], band_mask(flipped))


def test_distance_map_matches_shapely():
    import shapely

    gt = parse_wkt("MULTILINESTRING ((10 10, 100 50), (30 200, 220 190))")
    d = distance_map(gt)
    for r, c in [(0, 0), (40, 70), (199, 100), (255, 255)]:
        assert abs(d[r, c] - shapely.Point(c + 0.5, r + 0.5).distance(gt)) < 1e-9


def test_empty_geometry_gives_empty_mask():
    assert band_mask(parse_wkt("MULTILINESTRING EMPTY")).sum() == 0
