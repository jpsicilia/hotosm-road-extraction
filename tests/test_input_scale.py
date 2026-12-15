"""E11: input enlarged x2 before the network, logits back at tile size; checkpoints keep the scale."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from roadseg.model import UpscaledInput, build_model


def test_upscaled_model_output_is_tile_sized_and_runs_at_double_resolution():
    torch.manual_seed(0)
    m = build_model(pretrained=False, input_scale=2).eval()
    seen = []
    m.net.register_forward_hook(lambda mod, inp, out: seen.append((inp[0].shape, out.shape)))
    with torch.no_grad():
        y = m(torch.rand(2, 3, 256, 256))
    assert y.shape == (2, 1, 256, 256)
    assert seen == [(torch.Size([2, 3, 512, 512]), torch.Size([2, 1, 512, 512]))]
    assert m.encoder is m.net.encoder  # encoder-lr groups and freezing still find the encoder


def test_x2_downsampling_is_the_2x2_block_mean():
    class Identity(torch.nn.Module):
        encoder = None

        def forward(self, x):
            return x

    x = torch.rand(1, 1, 16, 16)
    up = UpscaledInput(Identity(), 2)(x)
    big = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
    assert torch.allclose(up, F.avg_pool2d(big, 2), atol=1e-6)


def test_scale_one_is_the_plain_model_and_bad_combinations_fail():
    assert not isinstance(build_model(pretrained=False), UpscaledInput)
    with pytest.raises(ValueError):
        build_model(pretrained=False, input_scale=2, orientation_classes=36)


def test_train_cli_saves_input_scale_and_predict_reloads_it(tmp_path, monkeypatch):
    import json
    import pandas as pd
    from PIL import Image
    from roadseg import model as model_mod
    from roadseg import train as train_mod
    from roadseg import tta

    rng = np.random.default_rng(0)
    tiles = {
        "ID_A": "MULTILINESTRING ((0 30, 256 90))",
        "ID_B": "MULTILINESTRING EMPTY",
        "ID_C": "MULTILINESTRING ((100 0, 120 256))",
        "ID_D": "MULTILINESTRING ((0 200, 256 210))",
    }
    (tmp_path / "images").mkdir()
    for tid in tiles:
        Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)).save(tmp_path / "images" / f"{tid}.png")
    pd.DataFrame({"ID": list(tiles), "geometry": list(tiles.values()), "metres_per_pixel": "0.2953"}).to_csv(
        tmp_path / "Train.csv", index=False
    )
    ids = list(tiles)
    monkeypatch.setattr(train_mod, "load_folds", lambda path: None)
    monkeypatch.setattr(train_mod, "split", lambda folds, fold: (ids, ids[:2]))
    real_build = model_mod.build_model
    monkeypatch.setattr(train_mod, "build_model", lambda pretrained=True, **kw: real_build(pretrained=False, **kw))
    run = tmp_path / "run"
    train_mod.main(
        [
            "--data-dir",
            str(tmp_path),
            "--train-csv",
            str(tmp_path / "Train.csv"),
            "--mosaic-csv",
            "x",
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--workers",
            "0",
            "--out",
            str(run),
            "--input-scale",
            "2",
        ]
    )
    assert json.load(open(run / "history.json"))["args"]["input_scale"] == 2
    ck = torch.load(run / "best.pt", weights_only=True)
    assert ck["input_scale"] == 2
    model, _ = tta.load_checked(tta.ModelSpec("resnet34", ck["fold"], ck["epoch"], str(run / "best.pt"), "unused"))
    assert isinstance(model, UpscaledInput)
