"""Dataset, model and training/inference plumbing on CPU with synthetic tiles (no real training)."""

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from roadseg.dataset import TileDataset, city_sampler, dihedral, inverse_dihedral
from roadseg.geometry import band_mask, parse_wkt
from roadseg.model import BceDiceLoss, build_model
from roadseg.predict import predict_probs, search_threshold
from roadseg.train import evaluate, seed_everything, train_one_epoch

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
        img[band_mask(parse_wkt(wkt)) > 0] = 255  # roads drawn as white bands
        Image.fromarray(img).save(tmp_path / "images" / f"{tid}.png")
    return str(tmp_path)


@pytest.mark.parametrize("k", range(8))
def test_dihedral_matches_transformed_geometry(k):
    """Augmenting the mask array must equal rasterising the transformed polyline."""
    import shapely
    from shapely import affinity

    gt = parse_wkt("MULTILINESTRING ((13.2 40.7, 200.4 180.1, 230 20))")
    m = band_mask(gt)
    g = gt
    for _ in range(k % 4):  # np.rot90 (counter-clockwise on the array): (x, y) -> (y, 256 - x)
        g = shapely.transform(g, lambda c: np.stack([c[:, 1], 256 - c[:, 0]], axis=1))
    if k >= 4:
        g = affinity.scale(g, -1, 1, origin=(128, 128))
    assert np.array_equal(dihedral(m, k), band_mask(g))
    assert np.array_equal(inverse_dihedral(dihedral(m, k), k), m)


def test_dataset_items(data_dir):
    ds = TileDataset(data_dir, list(WKTS), MPPS, WKTS, augment=False)
    item = ds[0]
    assert item["image"].shape == (3, 256, 256) and item["image"].dtype == torch.float32
    assert item["mask"].shape == (1, 256, 256)
    assert item["mask"].sum() > 0 and ds[2]["mask"].sum() == 0
    test_ds = TileDataset(data_dir, list(WKTS), MPPS, labels=None)
    assert "mask" not in test_ds[0]


def test_augmentation_keeps_image_and_mask_aligned(data_dir):
    torch.manual_seed(0)
    ds = TileDataset(data_dir, ["ID_D"] * 16, MPPS, WKTS, augment=True)
    for i in range(16):
        item = ds[i]
        mask = item["mask"][0].numpy() > 0
        bright = item["image"].numpy().mean(0)  # road pixels are white before jitter
        assert bright[mask].mean() > bright[~mask].mean() + 0.5


def test_city_sampler_weights():
    ids = ["ID_A", "ID_B", "ID_C", "ID_D"]
    s = city_sampler(ids, MPPS, num_samples=40000, seed=0)
    counts = np.bincount(list(s), minlength=4) / 40000
    w = np.array([0.95, 2.3, 2.4, 0.95])
    assert np.allclose(counts, w / w.sum(), atol=0.01)


def test_model_forward_and_encoder_keys():
    from torchvision.models import resnet34

    model = build_model(pretrained=False)
    with torch.no_grad():
        out = model(torch.zeros(2, 3, 256, 256))
    assert out.shape == (2, 1, 256, 256)
    # The torchvision ImageNet checkpoint must load strictly into the smp encoder.
    state = {k: v for k, v in resnet34(weights=None).state_dict().items() if not k.startswith("fc.")}
    model.encoder.load_state_dict(state, strict=True)


def test_loss_handles_empty_targets():
    loss = BceDiceLoss()
    logits = torch.full((2, 1, 8, 8), -10.0)
    assert loss(logits, torch.zeros_like(logits)).item() < 0.01


def test_one_training_step_and_threshold_search(data_dir):
    """Plumbing smoke test: one optimiser step on 4 synthetic tiles, then the val path. Not training."""
    seed_everything(0)
    ds = TileDataset(data_dir, list(WKTS), MPPS, WKTS, augment=True)
    loader = DataLoader(ds, batch_size=4, sampler=city_sampler(list(WKTS), MPPS, seed=0))
    model = build_model(pretrained=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = [p.detach().clone() for p in model.parameters()][:3]
    loss = train_one_epoch(model, loader, opt, BceDiceLoss(), "cpu")
    assert np.isfinite(loss)
    assert any(not torch.equal(a, b) for a, b in zip(before, list(model.parameters())[:3]))
    val_loader = DataLoader(TileDataset(data_dir, list(WKTS), MPPS, WKTS), batch_size=4)
    best, grid = evaluate(model, val_loader, "cpu", WKTS)
    assert 0 <= best["f1"] <= 1 and len(grid) > 1 and "f1_by_city" in best


class _Identity(torch.nn.Module):
    """'Model' whose logit is a fixed asymmetric pattern of the input: checks TTA inversion."""

    def forward(self, x):
        return x[:, :1] * 3


def test_tta_inverts_every_transform(data_dir):
    loader = DataLoader(TileDataset(data_dir, list(WKTS), MPPS, labels=None), batch_size=4)
    _, _, plain = next(predict_probs(_Identity(), loader, "cpu", tta=False))
    _, _, tta = next(predict_probs(_Identity(), loader, "cpu", tta=True))
    assert np.allclose(plain.astype(np.float32), tta.astype(np.float32), atol=2e-3)


def test_threshold_search_on_perfect_probabilities():
    truths = [parse_wkt(w) for w in WKTS.values()]
    probs = [band_mask(t).astype(np.float32) for t in truths]
    best, _ = search_threshold(probs, truths, list(MPPS.values()), thresholds=(0.3, 0.5))
    assert best["f1"] > 0.99
    assert best["apls_approx"] > 0.95 and "combined_test_mix" in best  # reported at the chosen threshold


def test_threshold_search_by_combined_score():
    truths = [parse_wkt(w) for w in WKTS.values()]
    probs = [band_mask(t).astype(np.float32) * 0.6 for t in truths]  # only thresholds <= 0.6 see roads
    best, grid = search_threshold(probs, truths, list(MPPS.values()), thresholds=(0.5, 0.7), select_by="combined")
    assert best["threshold"] == 0.5
    assert all("combined_test_mix" in r for r in grid)
    assert grid[1]["combined_test_mix"] == 0.0


def test_train_and_predict_cli_save_probs(data_dir, tmp_path, monkeypatch):
    """CLI wiring used by the notebook: --save-val-probs, --encoder-lr-mult, --save-probs, post-processing."""
    import pandas as pd
    from roadseg import model as model_mod
    from roadseg import predict as predict_mod
    from roadseg import train as train_mod
    from roadseg.predict import load_probs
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
    val_npz = tmp_path / "val_probs.npz"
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
            "--encoder-lr-mult",
            "0.1",
            "--no-topology-report",
            "--out",
            str(run),
            "--save-val-probs",
            str(val_npz),
            "--log-every",
            "1",
        ]
    )
    import json

    rec = json.load(open(run / "history.json"))["history"][0]
    assert rec["train_seconds"] > 0 and rec["val_seconds"] > 0
    assert rec["val_predict_seconds"] > 0 and rec["val_search_seconds"] > 0
    v_ids, v_mpps, v_probs = load_probs(str(val_npz))
    assert v_ids == ids and v_probs.shape == (4, 256, 256) and v_probs.dtype == np.float16
    assert torch.load(run / "best.pt", weights_only=True)["encoder"] == "resnet34"

    test_csv = tmp_path / "Test.csv"
    pd.DataFrame({"ID": ids, "metres_per_pixel": [f"{MPPS[i]:.4f}" for i in ids]}).to_csv(test_csv, index=False)
    sub, test_npz = tmp_path / "submission.csv", tmp_path / "test_probs.npz"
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
            "--save-probs",
            str(test_npz),
            "--close-gaps-m",
            "3",
            "--prune-spurs-m",
            "2",
        ]
    )
    assert load_probs(str(test_npz))[0] == ids
    assert not check_submission(str(sub), ids)


def test_train_stops_when_projection_exceeds_max_hours(data_dir, tmp_path, monkeypatch):
    import json

    import pandas as pd
    from roadseg import model as model_mod
    from roadseg import train as train_mod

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
    with pytest.raises(SystemExit, match="projected"):
        train_mod.main(
            [
                "--data-dir",
                data_dir,
                "--train-csv",
                str(csv),
                "--mosaic-csv",
                "unused",
                "--epochs",
                "1000",
                "--batch-size",
                "2",
                "--workers",
                "0",
                "--no-topology-report",
                "--out",
                str(run),
                "--max-hours",
                "1e-6",
                "--eval-every",
                "2",
                "--first-eval-epoch",
                "1",
            ]
        )
    hist = json.load(open(run / "history.json"))["history"]
    assert len(hist) == 4  # stops at the guard epoch (4 by default), history kept on disk
    assert ["val" in r for r in hist] == [False, True, False, True]  # --eval-every 2
    assert hist[3]["train_seconds"] > 0 and hist[3]["val_seconds"] > 0
    # Validation during training: the short threshold list only, F1 only (no APLS/TOPO).
    assert [r["threshold"] for r in hist[1]["grid"]] == list(train_mod.TRAIN_THRESHOLDS)
    assert "apls_approx" not in hist[1]["val"] and "combined_test_mix" not in hist[1]["val"]


def test_training_threshold_list_is_short_and_separate_from_offline_grid():
    from roadseg.predict import DEFAULT_THRESHOLDS
    from roadseg.train import TRAIN_THRESHOLDS

    assert TRAIN_THRESHOLDS == (0.05, 0.10, 0.20, 0.30, 0.50)
    assert min(DEFAULT_THRESHOLDS) == 0.01  # the full grid stays for tune_offline.py


def test_project_run_uses_median_train_and_last_validation():
    from roadseg.train import TEST_TILES, VECTORIZE_S_PER_TILE, project_run

    # Epoch 1 slow, epoch 2 validation inflated (noisy model): neither should drive the projection.
    history = [
        {"epoch": 1, "train_seconds": 500.0, "val_seconds": 0.0},
        {"epoch": 2, "train_seconds": 50.0, "val_seconds": 1000.0, "val_predict_seconds": 10.0},
        {"epoch": 3, "train_seconds": 52.0, "val_seconds": 0.0},
        {"epoch": 4, "train_seconds": 48.0, "val_seconds": 150.0, "val_predict_seconds": 10.0},
    ]
    eval_epochs = list(range(2, 31, 2))
    pr = project_run(history, 30, eval_epochs, elapsed_s=1800.0, n_val=1000)
    assert pr["train_s"] == 51.0  # median of 500, 50, 52, 48
    assert pr["val_s"] == 150.0  # last validation, not the 1000 s one
    assert pr["left_epochs"] == 26 and pr["left_evals"] == 13
    final = (1000 + TEST_TILES) * 0.01 + TEST_TILES * VECTORIZE_S_PER_TILE
    expected = 1800 + 26 * 51 + 13 * 150 + final
    assert pr["hours"] == pytest.approx(expected / 3600)


def test_first_validation_waits_for_epoch_4_by_default():
    from roadseg.train import eval_epoch_list, main

    assert eval_epoch_list(30, 2, 4) == list(range(4, 31, 2))  # no epoch-2 validation
    assert eval_epoch_list(30, 2, 1) == list(range(2, 31, 2))  # old behaviour
    assert eval_epoch_list(3, 2, 4) == [3]  # short runs still validate their last epoch
    assert eval_epoch_list(30, 1, 4) == list(range(4, 31))
    import argparse

    captured = {}
    real_parse = argparse.ArgumentParser.parse_args

    def grab(self, argv=None, ns=None):
        a = real_parse(self, argv, ns)
        captured["a"] = a
        raise SystemExit(0)

    try:
        argparse.ArgumentParser.parse_args = grab
        with pytest.raises(SystemExit):
            main(["--data-dir", "x", "--train-csv", "x", "--mosaic-csv", "x"])
    finally:
        argparse.ArgumentParser.parse_args = real_parse
    assert captured["a"].first_eval_epoch == 4  # the default for every future run (Pablo, 9 Dec)
