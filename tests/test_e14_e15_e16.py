"""E14 (soft centre-line head), E15 (uniform city sampling), E16 (DINOv3 + ResNet-34 branch): CPU checks."""

import numpy as np
import torch
from shapely.geometry import LineString, MultiLineString

from roadseg.dataset import city_sampler
from roadseg.geometry import band_mask, centreline_map
from roadseg.model import DinoV2Seg, LineHeadNet, build_model


def test_centreline_map_peaks_on_the_line_and_is_symmetric():
    g = MultiLineString([LineString([(0, 128.5), (256, 128.5)])])  # through pixel centres of row 128
    m = centreline_map(g, sigma=1.0)
    assert m.dtype == np.float32 and m.shape == (256, 256)
    assert abs(m[128, 100] - 1.0) < 1e-6
    assert abs(m[127, 100] - m[129, 100]) < 1e-6 and abs(m[127, 100] - np.exp(-0.5)) < 1e-6
    assert m[133, 100] < 1e-5 and m[140, 100] == 0.0  # negligible beyond 4 sigma
    assert (m > 0.5).sum() <= band_mask(g, 5.0).sum()
    assert centreline_map(MultiLineString(), 1.0).sum() == 0


def test_line_head_mix_and_training_outputs():
    torch.manual_seed(0)
    model = build_model(pretrained=False, encoder="resnet34", line_head=True, line_mix=0.5).eval()
    assert isinstance(model, LineHeadNet)
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        band, line = model(x, with_line=True)
        mixed = torch.sigmoid(model(x))
        expect = 0.5 * torch.sigmoid(band) + 0.5 * torch.sigmoid(line)
        assert band.shape == line.shape == (2, 1, 64, 64)
        assert torch.allclose(mixed, expect, atol=1e-4)
        model.mix = 1.0
        assert torch.allclose(torch.sigmoid(model(x)), torch.sigmoid(band), atol=1e-4)


def test_uniform_city_sampler():
    ids = ["a", "b", "c"]
    mpps = {"a": 0.2953, "b": 0.2985, "c": 0.2477}
    s = city_sampler(ids, mpps, weights=None, seed=0)
    assert torch.allclose(s.weights, torch.ones(3, dtype=torch.double))
    s2 = city_sampler(ids, mpps, seed=0)
    assert not torch.allclose(s2.weights, torch.ones(3, dtype=torch.double))


def test_dinov3_r34_branch_shapes_and_line_head():
    torch.manual_seed(0)
    m = build_model(pretrained=False, encoder="dinov3_vitl16_sat_r34", vit_input=256)
    assert isinstance(m, DinoV2Seg) and m.cnn_branch == "resnet34"
    m.eval()
    with torch.no_grad():
        assert m(torch.randn(1, 3, 256, 256)).shape == (1, 1, 256, 256)
    base = build_model(pretrained=False, encoder="dinov3_vitl16_sat", vit_input=256)
    assert base.cnn_branch is None  # E12 checkpoints keep their keys
    lh = build_model(pretrained=False, encoder="dinov3_vitl16_sat", vit_input=256, line_head=True).eval()
    with torch.no_grad():
        band, line = lh(torch.randn(1, 3, 256, 256), with_line=True)
    assert band.shape == line.shape == (1, 1, 256, 256)
