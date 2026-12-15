"""Timing benchmark plumbing on CPU with synthetic tiles (tiny iteration counts)."""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from roadseg.geometry import band_mask, parse_wkt
from roadseg.predict import save_probs

WKTS = {
    f"ID_{k}": w
    for k, w in enumerate(
        [
            "MULTILINESTRING ((0 30.2, 256 90.7))",
            "MULTILINESTRING ((100.3 0, 120.9 256))",
            "MULTILINESTRING EMPTY",
            "MULTILINESTRING ((20 20, 230 40, 240 250))",
        ]
        * 2
    )
}
MPPS = {i: ("0.2953", "0.2985", "0.2477", "0.2954")[k % 4] for k, i in enumerate(WKTS)}


@pytest.fixture()
def setup(tmp_path):
    (tmp_path / "images").mkdir()
    rng = np.random.default_rng(0)
    probs = []
    for tid, wkt in WKTS.items():
        m = band_mask(parse_wkt(wkt))
        img = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
        img[m > 0] = 255
        Image.fromarray(img).save(tmp_path / "images" / f"{tid}.png")
        probs.append(m.astype(np.float32) * 0.9)
    csv = tmp_path / "Train.csv"
    pd.DataFrame(
        {"ID": list(WKTS), "geometry": list(WKTS.values()), "metres_per_pixel": [MPPS[i] for i in WKTS]}
    ).to_csv(csv, index=False)
    npz = tmp_path / "val_probs.npz"
    save_probs(str(npz), list(WKTS)[4:], [float(MPPS[i]) for i in list(WKTS)[4:]], probs[4:])
    return tmp_path, csv, npz


def test_bench_cli_on_cpu(setup, monkeypatch):
    from roadseg import bench

    tmp, csv, npz = setup
    ids = list(WKTS)
    monkeypatch.setattr(bench, "load_folds", lambda path: None)
    monkeypatch.setattr(bench, "split", lambda folds, fold: (ids[:4], ids[4:]))
    out = tmp / "bench.json"
    bench.main(
        [
            "--data-dir",
            str(tmp),
            "--train-csv",
            str(csv),
            "--mosaic-csv",
            "unused",
            "--val-probs",
            str(npz),
            "--configs",
            "resnet34_256,convnext_small_256,dinov2_336",
            "--iters",
            "2",
            "--warmup",
            "1",
            "--batch-size",
            "2",
            "--infer-tiles",
            "4",
            "--workers",
            "0",
            "--out",
            str(out),
        ]
    )
    res = json.load(open(out))
    assert res["cpu"]["val_tiles"] == 4 and res["cpu"]["val_search_s"] > 0
    for name in ("resnet34_256", "convnext_small_256", "dinov2_336"):
        r = res["configs"][name]
        assert r["train_s_per_it"] > 0 and r["infer_s_per_tile"] > 0
        assert r["epoch_s"] == pytest.approx(r["train_epoch_s"] + r["val_epoch_s"])
        assert r["max_epochs_eval_every_2"] >= r["max_epochs_eval_every_1"] >= 0


def test_project_arithmetic():
    from roadseg.bench import SETUP_SECONDS, TEST_TILES, project

    r = {"train_s_per_it": 1.0, "infer_s_per_tile": 0.01}
    cpu = {"val_search_s": 100.0, "val_tiles": 1000, "vectorize_s_per_tile": 0.0}
    p = project(r, cpu, n_train=1600, n_val=1000, batch_size=16, budget_h=1.0)
    assert p["train_epoch_s"] == pytest.approx(100.0)
    assert p["val_epoch_s"] == pytest.approx(10.0 + 100.0)
    final = (1000 + TEST_TILES) * 0.01
    assert p["max_epochs_eval_every_1"] == int((3600 - SETUP_SECONDS - final) // 210)


def test_dinov3_bench_model_is_never_pretrained(monkeypatch):
    """DINOv3 is timed by architecture only: timm must be asked for pretrained=False, nothing downloaded."""
    import timm
    import torch
    from roadseg import bench

    calls = []
    real = timm.create_model

    def spy(name, *args, **kw):
        calls.append((name, kw.get("pretrained")))
        return real(name, *args, **kw)

    monkeypatch.setattr(timm, "create_model", spy)
    model = bench.bench_model(bench.CONFIGS["dinov3_vitl16_256"]).eval()
    assert calls == [(bench.DINOV3_ARCH, False)]
    assert "." not in bench.DINOV3_ARCH  # an architecture name, not a pretrained tag
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 256, 256)).shape == (1, 1, 256, 256)
