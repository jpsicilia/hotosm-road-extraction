"""E10 SpaceNet preparation: stretch, scale, tiling, no-data filter, line clipping (no network)."""

import numpy as np
import shapely

from roadseg import spacenet as sn
from roadseg.geometry import band_mask, parse_wkt


def test_metres_per_degree_matches_known_values():
    lon, lat = sn.metres_per_degree(0.0)
    assert abs(lon - 111319.5) < 1 and abs(lat - 110574.3) < 1
    lon60, _ = sn.metres_per_degree(60.0)
    assert abs(lon60 / lon - 0.5) < 0.003


def test_stretch_uses_valid_pixels_and_keeps_nodata_black():
    rng = np.random.default_rng(0)
    img = rng.integers(200, 1000, (64, 64, 3)).astype(np.uint16)
    img[:, :16] = 0
    valid = (img != 0).any(axis=2)
    out = sn.stretch(img, valid)
    assert out.dtype == np.uint8 and (out[:, :16] == 0).all()
    v = out[valid]
    assert v.min() == 0 and v.max() == 255  # 2-98 % clipping saturates both ends
    assert 0.01 < (v == 0).mean() < 0.04 and 0.01 < (v == 255).mean() < 0.04


def test_tile_origins_cover_and_stay_inside():
    assert sn.tile_origins(256) == [0]
    assert sn.tile_origins(200) == []
    for n in (300, 1071, 1277, 1317):
        o = sn.tile_origins(n)
        assert o[0] == 0 and o[-1] == n - 256 and len(o) == -(-n // 256)
        assert all(b - a <= 256 for a, b in zip(o, o[1:]))  # no gaps


def test_clip_to_tile_shifts_and_rounds():
    lines = sn.lines_from_wkt(["LINESTRING (0 300.123, 600 300.123)", "LINESTRING EMPTY"])
    wkt = sn.clip_to_tile(lines, 256, 256)
    g = parse_wkt(wkt)
    assert abs(g.length - 256) < 1e-6 and wkt == "MULTILINESTRING ((0.00 44.12, 256.00 44.12))"
    assert sn.clip_to_tile(lines, 0, 0) == "MULTILINESTRING EMPTY"


def test_prepare_image_scales_lines_with_the_image_and_drops_nodata():
    """A bright road drawn in the source image must stay under the scaled label after resampling."""
    h = w = 1300
    img = np.full((h, w, 3), 300, np.uint16)
    img[:, 640:660] = 1500  # vertical road, centre x = 650 (pixel centres 640.5..659.5)
    img[:400] = 0  # top 400 rows without data
    wkt = "LINESTRING (650 0, 650 1300)"
    lat, deg = 36.2, (2.7e-6, 2.7e-6)  # Las Vegas: x pixels much smaller than y pixels in metres
    tiles, (nw, nh) = sn.prepare_image(img, lat, deg, [wkt], "Vegas_img0")
    m_lon, m_lat = sn.metres_per_degree(lat)
    assert abs(nw - 1300 * 2.7e-6 * m_lon / sn.TARGET_MPP) <= 1 and abs(nh - 1300 * 2.7e-6 * m_lat / sn.TARGET_MPP) <= 1
    assert nw < nh  # x shrinks by cos(lat)
    assert tiles and all(t[5] <= sn.MAX_NODATA for t in tiles)
    assert all(t[4] >= 400 * nh / 1300 - 256 * sn.MAX_NODATA for t in tiles)  # tiles in the no-data rows dropped
    on_road = [t for t in tiles if t[2] != "MULTILINESTRING EMPTY"]
    assert on_road
    for tid, rgb, wkt_t, x0, y0, _ in on_road:
        band = band_mask(parse_wkt(wkt_t)) > 0
        assert rgb.shape == (256, 256, 3) and rgb[band].mean() > 200 > rgb[~band].mean()
        assert tid == f"SN3_Vegas_img0_x{x0}_y{y0}"
        assert shapely.from_wkt(wkt_t).length > 250


def test_mixed_batch_sampler_composition_and_count():
    import torch
    from roadseg.dataset import MixedBatchSampler

    main = torch.utils.data.RandomSampler(
        range(100), replacement=True, num_samples=10 * 11, generator=torch.Generator().manual_seed(0)
    )
    s = MixedBatchSampler(main, main_size=100, extra_size=40, batch_size=16, extra_per_batch=5, num_batches=10)
    batches = list(s)
    assert len(batches) == len(s) == 10
    for b in batches:
        assert len(b) == 16
        assert sum(i < 100 for i in b) == 11 and all(100 <= i < 140 for i in b[11:])
    assert list(MixedBatchSampler(main, 100, 40, 16, 5, 10)) != [] and s.extra_per_batch / s.batch_size > 0.3


def test_train_cli_with_extra_tiles(tmp_path, monkeypatch):
    """Training runs with SpaceNet-style extra tiles mixed in; validation stays on our tiles only."""
    import json
    import pandas as pd
    from PIL import Image
    from roadseg import model as model_mod
    from roadseg import train as train_mod

    rng = np.random.default_rng(0)
    ours = {
        "ID_A": "MULTILINESTRING ((0 30, 256 90))",
        "ID_B": "MULTILINESTRING EMPTY",
        "ID_C": "MULTILINESTRING ((100 0, 120 256))",
        "ID_D": "MULTILINESTRING ((0 200, 256 210))",
    }
    for d, ids in (("ours", ours), ("extra", {f"SN3_x{i}": "MULTILINESTRING ((0 128, 256 128))" for i in range(3)})):
        (tmp_path / d / "images").mkdir(parents=True)
        for tid in ids:
            Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)).save(
                tmp_path / d / "images" / f"{tid}.png"
            )
    pd.DataFrame({"ID": list(ours), "geometry": list(ours.values()), "metres_per_pixel": "0.2953"}).to_csv(
        tmp_path / "Train.csv", index=False
    )
    pd.DataFrame(
        {
            "ID": [f"SN3_x{i}" for i in range(3)],
            "geometry": "MULTILINESTRING ((0 128, 256 128))",
            "metres_per_pixel": 0.295,
            "city": "Khartoum",
        }
    ).to_csv(tmp_path / "tiles.csv", index=False)
    ids = list(ours)
    monkeypatch.setattr(train_mod, "load_folds", lambda path: None)
    monkeypatch.setattr(train_mod, "split", lambda folds, fold: (ids, ids[:2]))
    real_build = model_mod.build_model
    monkeypatch.setattr(train_mod, "build_model", lambda pretrained=True, **kw: real_build(pretrained=False, **kw))
    run = tmp_path / "run"
    train_mod.main(
        [
            "--data-dir",
            str(tmp_path / "ours"),
            "--train-csv",
            str(tmp_path / "Train.csv"),
            "--mosaic-csv",
            "unused",
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--workers",
            "0",
            "--out",
            str(run),
            "--extra-data-dir",
            str(tmp_path / "extra"),
            "--extra-csv",
            str(tmp_path / "tiles.csv"),
            "--extra-per-batch",
            "1",
        ]
    )
    h = json.load(open(run / "history.json"))
    assert h["args"]["extra_per_batch"] == 1 and np.isfinite(h["history"][0]["train_loss"])
    assert set(h["best"]["f1_by_city"]) <= {"Freetown"}  # validation only on our tiles
