"""Saved probabilities round trip, offline tuning grid and the (prepared) DINOv2 encoder."""

import importlib.util
import os

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import ROOT
from roadseg.geometry import band_mask, parse_wkt
from roadseg.predict import load_probs, save_probs

WKTS = {
    "ID_A": "MULTILINESTRING ((0 30.2, 256 90.7))",
    "ID_B": "MULTILINESTRING ((100.3 0, 120.9 256), (0 200, 256 210))",
    "ID_C": "MULTILINESTRING EMPTY",
    "ID_D": "MULTILINESTRING ((20 128.3, 236 128.3))",
}
MPPS = {"ID_A": "0.2953", "ID_B": "0.2985", "ID_C": "0.2477", "ID_D": "0.2954"}


def _load_script():
    spec = importlib.util.spec_from_file_location("tune_offline", os.path.join(ROOT, "scripts", "tune_offline.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def val_files(tmp_path):
    """Synthetic 'validation' probabilities: bands at 0.9, ID_D with an 8 px hole across the road."""
    probs = []
    for tid, wkt in WKTS.items():
        p = band_mask(parse_wkt(wkt), 5.0).astype(np.float32) * 0.9
        if tid == "ID_D":
            p[:, 124:132] = 0.0
        probs.append(p)
    npz = tmp_path / "val_probs.npz"
    save_probs(str(npz), list(WKTS), [float(MPPS[i]) for i in WKTS], probs)
    csv = tmp_path / "Train.csv"
    pd.DataFrame(
        {"ID": list(WKTS), "geometry": list(WKTS.values()), "metres_per_pixel": [MPPS[i] for i in WKTS]}
    ).to_csv(csv, index=False)
    return npz, csv, probs


def test_save_load_probs_round_trip(val_files):
    npz, _, probs = val_files
    ids, mpps, loaded = load_probs(str(npz))
    assert ids == list(WKTS)
    assert mpps == pytest.approx([float(MPPS[i]) for i in WKTS])
    assert loaded.dtype == np.float16 and loaded.shape == (4, 256, 256)
    assert np.allclose(loaded, np.stack(probs), atol=1e-3)


def test_tune_offline_grid(val_files, tmp_path):
    npz, csv, _ = val_files
    mod = _load_script()
    out = tmp_path / "grid.csv"
    df = mod.main(
        [
            "--val-probs",
            str(npz),
            "--train-csv",
            str(csv),
            "--thresholds",
            "0.5,0.95",
            "--close-gaps-m",
            "0,5",
            "--prune-spurs-m",
            "0,3",
            "--workers",
            "0",
            "--out-csv",
            str(out),
        ]
    )
    assert len(df) == 2 * 2 * 2 and len(pd.read_csv(out)) == 8
    for col in (
        "f1_mix",
        "f1_Freetown",
        "f1_Nairobi",
        "f1_Stellenbosch",
        "apls_approx",
        "topo_approx",
        "combined_mix",
        "combined_Freetown",
    ):
        assert col in df.columns
    base = df[(df.threshold == 0.5) & (df.close_gaps_m == 0) & (df.prune_spurs_m == 0)].iloc[0]
    closed = df[(df.threshold == 0.5) & (df.close_gaps_m == 5) & (df.prune_spurs_m == 0)].iloc[0]
    assert base.f1 > 0.95  # clean bands vectorise almost perfectly
    assert closed.f1 >= base.f1  # bridging the hole adds true road length
    assert closed.apls_approx > base.apls_approx  # and reconnects the graph
    above = df[df.threshold == 0.95]
    assert (above.f1 == 0).all()  # nothing passes a threshold above every probability


def test_tune_offline_rejects_unknown_ids(val_files, tmp_path):
    npz, _, _ = val_files
    other = tmp_path / "Other.csv"
    pd.DataFrame({"ID": ["ID_X"], "geometry": ["MULTILINESTRING EMPTY"], "metres_per_pixel": ["0.2953"]}).to_csv(
        other, index=False
    )
    with pytest.raises(SystemExit):
        _load_script().main(["--val-probs", str(npz), "--train-csv", str(other), "--workers", "0"])


def test_dinov2_encoder_builds_without_download():
    """Prepared for the next experiment: shapes only, no pretrained weights fetched (pretrained=False)."""
    from roadseg.model import build_model

    model = build_model(pretrained=False, encoder="dinov2_vits14").eval()
    with torch.no_grad():
        y = model(torch.zeros(1, 3, 256, 256))
    assert y.shape == (1, 1, 256, 256)
    assert any(True for _ in model.encoder.parameters())
    with pytest.raises(ValueError):
        build_model(pretrained=False, encoder="nope")


@pytest.mark.parametrize("size", [336, 448])
def test_dinov2_input_sizes(size):
    from roadseg.model import build_model

    model = build_model(pretrained=False, encoder="dinov2_vits14", vit_input=size).eval()
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 256, 256)).shape == (1, 1, 256, 256)
    with pytest.raises(ValueError):
        build_model(pretrained=False, encoder="dinov2_vits14", vit_input=300)


def test_ensemble_probs_averages_by_id(val_files, tmp_path):
    """Averaging aligns tiles by ID, not by position, and rejects mismatched ID sets."""
    import importlib.util as iu

    spec = iu.spec_from_file_location("ensemble_probs", os.path.join(ROOT, "scripts", "ensemble_probs.py"))
    mod = iu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    npz, _, probs = val_files
    ids = list(WKTS)
    rev = tmp_path / "rev.npz"  # same tiles, reversed order, all zeros
    save_probs(str(rev), ids[::-1], [float(MPPS[i]) for i in ids[::-1]], [np.zeros((256, 256), np.float32)] * 4)
    out = tmp_path / "ens.npz"
    mod.main(["--out", str(out), str(npz), str(rev)])
    got_ids, _, got = load_probs(str(out))
    assert got_ids == ids
    assert np.allclose(got, np.stack(probs) / 2, atol=1e-3)
    bad = tmp_path / "bad.npz"
    save_probs(str(bad), ["ID_X"], [0.2953], [np.zeros((256, 256), np.float32)])
    with pytest.raises(SystemExit):
        mod.main(["--out", str(tmp_path / "x.npz"), str(npz), str(bad)])
