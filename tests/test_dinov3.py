"""E12: DINOv3 ViT-L/16 SAT encoder in our decoder (architecture only, no weights downloaded in tests)."""
import pytest
import torch

from roadseg.model import (DINOV3_SAT_MEAN, DINOV3_SAT_STD, IMAGENET_MEAN, IMAGENET_STD, DinoV2Seg, build_model)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return build_model(pretrained=False, encoder="dinov3_vitl16_sat", vit_input=256).eval()


def test_dinov3_output_shape_tokens_and_blocks(model):
    assert isinstance(model, DinoV2Seg) and len(model.encoder.blocks) == 24 and model.layers == [5, 11, 17, 23]
    seen = []
    model.encoder.patch_embed.register_forward_hook(lambda m, i, o: seen.append(o.shape))
    with torch.no_grad():
        y = model(torch.rand(1, 3, 256, 256))
    assert y.shape == (1, 1, 256, 256)
    assert seen[0][1] * seen[0][2] == 256 or seen[0][1] == 256  # 16 x 16 tokens of 16 px (layout NHWC or NLC)


def test_vit_branch_gets_sat_normalisation_and_stem_keeps_imagenet(model):
    raw = torch.rand(1, 3, 256, 256)
    x = (raw - torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    vit_in, stem_in = [], []
    h1 = model.encoder.register_forward_pre_hook(lambda m, a: vit_in.append(a[0]))
    h2 = model.stem1.register_forward_pre_hook(lambda m, a: stem_in.append(a[0]))
    real_fi = model.encoder.forward_intermediates
    model.encoder.forward_intermediates = lambda xv, **kw: (vit_in.append(xv), real_fi(xv, **kw))[1]
    try:
        with torch.no_grad():
            model(x)
    finally:
        del model.encoder.forward_intermediates
        h1.remove()
        h2.remove()
    expected = (raw - torch.tensor(DINOV3_SAT_MEAN).view(1, 3, 1, 1)) / torch.tensor(DINOV3_SAT_STD).view(1, 3, 1, 1)
    assert torch.allclose(vit_in[0], expected, atol=1e-5)
    assert torch.equal(stem_in[0], x)


def test_checkpoint_keys_have_no_normalisation_buffers_and_reload(model):
    sd = model.state_dict()
    assert not any("vit_scale" in k or "vit_shift" in k for k in sd)
    other = build_model(pretrained=False, encoder="dinov3_vitl16_sat", vit_input=256)
    other.load_state_dict(sd)  # strict: same keys


def test_dinov2_unchanged_no_renormalisation():
    m = build_model(pretrained=False, encoder="dinov2_vits14", vit_input=224)
    assert m.vit_scale is None and not any("vit_" in k for k in m.state_dict() if k.startswith("vit_"))
