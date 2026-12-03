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
