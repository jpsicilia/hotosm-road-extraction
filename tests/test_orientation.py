"""E09: road-orientation target, dataset augmentation, second decoder head, loss and CLI wiring."""

import numpy as np
import pytest
import torch
from PIL import Image

from roadseg.dataset import TileDataset, dihedral, dihedral_geometry
from roadseg.geometry import ORIENT_IGNORE, band_mask, orientation_map, parse_wkt
from roadseg.model import build_model

WKTS = {
    "ID_A": "MULTILINESTRING ((0 30.2, 256 90.7))",
    "ID_B": "MULTILINESTRING ((100.3 0, 120.9 256), (0 200, 256 210))",
    "ID_C": "MULTILINESTRING EMPTY",
    "ID_D": "MULTILINESTRING ((20 20, 230 40, 240 250))",
}
MPPS = {"ID_A": 0.2953, "ID_B": 0.2985, "ID_C": 0.2477, "ID_D": 0.2954}


@pytest.fixture()
def data_dir(tmp_path):
    (tmp_path / "images").mkdir()
    rng = np.random.default_rng(0)
    for tid, wkt in WKTS.items():
        img = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
        img[band_mask(parse_wkt(wkt)) > 0] = 255
        Image.fromarray(img).save(tmp_path / "images" / f"{tid}.png")
    return str(tmp_path)


def _classes(wkt):
    o = orientation_map(parse_wkt(wkt))
    return set(np.unique(o[o != ORIENT_IGNORE]).tolist())


def test_orientation_classes_of_simple_lines():
    """36 bins of 5 degrees over 0-180 (undirected), image coordinates with y down."""
    assert _classes("MULTILINESTRING ((10 128, 240 128))") == {0}  # horizontal
    assert _classes("MULTILINESTRING ((240 128, 10 128))") == {0}  # direction does not matter
    assert _classes("MULTILINESTRING ((128 10, 128 240))") == {18}  # vertical = 90 degrees
    assert _classes("MULTILINESTRING ((10 10, 240 240))") == {9}  # down-right = 45 degrees
    assert _classes("MULTILINESTRING ((10 240, 240 10))") == {27}  # up-right = 135 degrees
    assert _classes("MULTILINESTRING EMPTY") == set()


@pytest.mark.parametrize("wkt", list(WKTS.values()))
def test_orientation_support_equals_band(wkt):
    g = parse_wkt(wkt)
    o = orientation_map(g)
    assert o.dtype == np.int64
    assert np.array_equal(o != ORIENT_IGNORE, band_mask(g) > 0)


@pytest.mark.parametrize("k", range(8))
def test_dihedral_geometry_matches_array_transform(k):
    """The geometry transform used for orientation targets is the same as the mask array transform."""
    g = parse_wkt("MULTILINESTRING ((13.2 40.7, 200.4 180.1, 230 20))")
    assert np.array_equal(band_mask(dihedral_geometry(g, k)), dihedral(band_mask(g), k))
    o = orientation_map(dihedral_geometry(g, k))
    assert np.array_equal(o != ORIENT_IGNORE, dihedral(band_mask(g), k) > 0)


def test_dihedral_rotates_and_mirrors_orientation():
    horizontal = parse_wkt("MULTILINESTRING ((10 128.3, 240 128.3))")
    diagonal = parse_wkt("MULTILINESTRING ((10 10, 240 240))")
    for k, expected in ((1, 18), (2, 0), (3, 18), (4, 0)):
        o = orientation_map(dihedral_geometry(horizontal, k))
        assert set(np.unique(o[o != ORIENT_IGNORE]).tolist()) == {expected}, k
    o = orientation_map(dihedral_geometry(diagonal, 4))  # mirror: 45 -> 135 degrees
    assert set(np.unique(o[o != ORIENT_IGNORE]).tolist()) == {27}


def test_dataset_yields_orientation_consistent_with_augmented_mask(data_dir):
    torch.manual_seed(0)
    ds = TileDataset(data_dir, list(WKTS), MPPS, WKTS, augment=True, orientation_classes=36)
    for i in range(len(ds)):
        item = ds[i]
        o, m = item["orient"].numpy(), item["mask"].numpy()[0]
        assert o.shape == (256, 256) and o.dtype == np.int64
        assert np.array_equal(o != ORIENT_IGNORE, m > 0)  # same pixels as the augmented mask
        assert ((o == ORIENT_IGNORE) | ((o >= 0) & (o < 36))).all()
    assert "orient" not in TileDataset(data_dir, list(WKTS), MPPS, WKTS)[0]  # off by default


def test_orientation_model_heads_and_inference_output():
    model = build_model(pretrained=False, orientation_classes=36).eval()
    x = torch.zeros(2, 3, 256, 256)
    with torch.no_grad():
        mask, orient = model(x, with_orientation=True)
        plain = model(x)
    assert mask.shape == (2, 1, 256, 256) and orient.shape == (2, 36, 256, 256)
    assert torch.equal(plain, mask)  # inference uses the mask only, same as the multitask mask
    assert any(True for _ in model.encoder.parameters())  # encoder lr groups still work
    with pytest.raises(ValueError):
        build_model(pretrained=False, encoder="dinov2_vits14", orientation_classes=36)


def test_orientation_loss_ignores_background_and_empty_batches():
    from roadseg.train import orientation_loss

    logits = torch.randn(2, 36, 8, 8, requires_grad=True)
    empty = torch.full((2, 8, 8), ORIENT_IGNORE)
    loss = orientation_loss(logits, empty)
    assert loss.item() == 0.0 and torch.isfinite(loss)
    loss.backward()  # still differentiable
    target = empty.clone()
    target[0, 3, :] = 5
    assert orientation_loss(logits, target).item() > 0


def test_train_and_predict_cli_with_orientation(data_dir, tmp_path, monkeypatch):
    import json

    import pandas as pd
    from roadseg import model as model_mod
    from roadseg import predict as predict_mod
    from roadseg import train as train_mod
    from roadseg.submission import check_submission

    ids = list(WKTS)
    monkeypatch.setattr(train_mod, "load_folds", lambda path: None)
    monkeypatch.setattr(train_mod, "split", lambda folds, fold: (ids, ids))
    real_build = model_mod.build_model
    monkeypatch.setattr(train_mod, "build_model", lambda pretrained=True, **kw: real_build(pretrained=False, **kw))
    csv = tmp_path / "Train.csv"
    pd.DataFrame(
        {"ID": ids, "geometry": [WKTS[i] for i in ids], "metres_per_pixel": [f"{MPPS[i]:.4f}" for i in ids]}
    ).to_csv(csv, index=False)
    run = tmp_path / "run"
    train_mod.main(
        [
            "--data-dir",
            data_dir,
            "--train-csv",
            str(csv),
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
            "--orientation-weight",
            "0.5",
        ]
    )
    ck = torch.load(run / "best.pt", weights_only=True)
    assert ck["orientation_classes"] == 36 and any(k.startswith("orientation_head") for k in ck["model"])
    assert np.isfinite(json.load(open(run / "history.json"))["history"][0]["train_loss"])
    test_csv = tmp_path / "Test.csv"
    pd.DataFrame({"ID": ids, "metres_per_pixel": [f"{MPPS[i]:.4f}" for i in ids]}).to_csv(test_csv, index=False)
    sub = tmp_path / "submission.csv"
    predict_mod.main(
        [
            "--data-dir",
            data_dir,
            "--test-csv",
            str(test_csv),
            "--checkpoint",
            str(run / "best.pt"),
            "--out",
            str(sub),
            "--workers",
            "0",
        ]
    )
    assert not check_submission(str(sub), ids)
