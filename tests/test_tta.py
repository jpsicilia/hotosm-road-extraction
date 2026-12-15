"""TTA kernel module: checkpoint identity checks, saved-probability check, outputs."""

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from roadseg import tta
from roadseg.model import build_model
from roadseg.predict import load_probs, save_probs

IDS = ["ID_A", "ID_B", "ID_C"]
MPPS = {"ID_A": 0.2953, "ID_B": 0.2985, "ID_C": 0.2477}


@pytest.fixture()
def setup(tmp_path):
    (tmp_path / "images").mkdir()
    rng = np.random.default_rng(0)
    for tid in IDS:
        Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)).save(tmp_path / "images" / f"{tid}.png")
    torch.manual_seed(0)
    model = build_model(pretrained=False).eval()
    ck = tmp_path / "best.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "threshold": 0.1,
            "encoder": "resnet34",
            "vit_input": 448,
            "orientation_classes": 0,
            "epoch": 7,
            "fold": 2,
        },
        ck,
    )
    probs = tta._probs(model, str(tmp_path), IDS[:2], MPPS, "cpu", False, 2, 0)
    saved = tmp_path / "val_probs.npz"
    save_probs(str(saved), IDS[:2], [MPPS[i] for i in IDS[:2]], list(probs))
    test_csv = tmp_path / "Test.csv"
    pd.DataFrame({"ID": IDS, "metres_per_pixel": [f"{MPPS[i]:.4f}" for i in IDS]}).to_csv(test_csv, index=False)
    return tmp_path, ck, saved, test_csv


def test_spec_parse_keeps_paths_with_colons():
    s = tta.ModelSpec.parse("convnext_small:3:24:/a/b/best.pt:/c:d/val_probs.npz")
    assert (s.encoder, s.fold, s.epoch, s.checkpoint, s.saved_val) == (
        "convnext_small",
        3,
        24,
        "/a/b/best.pt",
        "/c:d/val_probs.npz",
    )


@pytest.mark.parametrize("field,value", [("encoder", "convnext_small"), ("fold", 1), ("epoch", 8)])
def test_load_checked_rejects_wrong_checkpoint(setup, field, value):
    _, ck, saved, _ = setup
    spec = tta.ModelSpec("resnet34", 2, 7, str(ck), str(saved))
    tta.load_checked(spec)  # the right one loads
    setattr(spec, field, value)
    with pytest.raises(ValueError, match="expected"):
        tta.load_checked(spec)


def test_old_checkpoint_without_encoder_is_resnet34(setup, tmp_path):
    _, ck, saved, _ = setup
    d = torch.load(ck, weights_only=True)
    d.pop("encoder")
    old = tmp_path / "old.pt"
    torch.save(d, old)
    assert tta.load_checked(tta.ModelSpec("resnet34", 2, 7, str(old), str(saved)))[1]["encoder"] == "resnet34"


def test_cli_writes_outputs_and_fails_on_foreign_saved_probs(setup):
    root, ck, saved, test_csv = setup
    out = root / "out"
    spec = f"resnet34:2:7:{ck}:{saved}"
    tta.main(
        [
            "--data-dir",
            str(root),
            "--test-csv",
            str(test_csv),
            "--out",
            str(out),
            "--workers",
            "0",
            "--batch-size",
            "2",
            "--model",
            spec,
            "--model",
            spec,
        ]
    )
    ids, _, val = load_probs(str(out / "resnet34_fold2_val_tta.npz"))
    assert ids == IDS[:2] and val.shape == (2, 256, 256)
    ids, _, test = load_probs(str(out / "resnet34_test_tta.npz"))
    assert ids == IDS and test.shape == (3, 256, 256)
    # TTA output stays a probability map and differs from the plain prediction
    assert 0 <= float(val.min()) and float(val.max()) <= 1
    assert not np.array_equal(val, load_probs(str(saved))[2])
    # Saved probabilities from another model: the check must stop the run.
    ids2, mpps2, p = load_probs(str(saved))
    foreign = root / "foreign.npz"
    save_probs(str(foreign), ids2, mpps2, list(np.clip(p.astype(np.float32) + 0.2, 0, 1)))
    with pytest.raises(ValueError, match="does not reproduce"):
        tta.main(
            [
                "--data-dir",
                str(root),
                "--test-csv",
                str(test_csv),
                "--out",
                str(out),
                "--workers",
                "0",
                "--batch-size",
                "2",
                "--model",
                f"resnet34:2:7:{ck}:{foreign}",
            ]
        )
