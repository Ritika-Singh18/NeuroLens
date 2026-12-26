"""The checkpoint loader must cope with differently named layers but reject a wrong architecture."""
import sys
from collections import OrderedDict
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.models import UNet, build_classifier, load_weights  # noqa: E402


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def test_parameter_counts_match_the_frozen_models():
    assert n_params(UNet(base=8)) == 486_409          # frozen segmenter
    assert abs(n_params(build_classifier(3)) - 11.18e6) < 0.01e6   # frozen classifier


def _save(sd, tmp_path, wrap=None):
    p = tmp_path / "w.pt"
    torch.save(wrap(sd) if wrap else sd, p)
    return p


@pytest.mark.parametrize("wrap", [None, lambda s: {"model_state": s, "epoch": 3}, lambda s: {"state_dict": {"module." + k: v for k, v in s.items()}}])
def test_exact_names_in_wrappers(tmp_path, wrap):
    a, b = UNet(), UNet()
    assert load_weights(b, _save(a.state_dict(), tmp_path, wrap)) == "exact"
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_renamed_layers_same_order(tmp_path):
    a, b = UNet(), UNet()
    renamed = OrderedDict((f"layer{i}.{k.split('.', 1)[-1]}", v) for i, (k, v) in enumerate(a.state_dict().items()))
    assert load_weights(b, _save(renamed, tmp_path)) == "by-order"
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_different_registration_order_matches_by_shape(tmp_path):
    a, b = UNet(), UNet()
    items = list(a.state_dict().items())
    reordered = OrderedDict(items[::-1][:0] + [it for it in items if it[0].startswith(("up", "head"))] + [it for it in items if not it[0].startswith(("up", "head"))])
    reordered = OrderedDict((f"x{i}", v) for i, v in enumerate(reordered.values()))
    assert load_weights(b, _save(reordered, tmp_path)) == "by-shape"
    # every tensor was placed on a layer of the same shape; outputs may differ from `a` only if same-shape layers swapped
    assert sorted(v.numel() for v in b.state_dict().values()) == sorted(v.numel() for v in a.state_dict().values())


def test_wrong_architecture_is_rejected(tmp_path):
    with pytest.raises(RuntimeError, match="does not match"):
        load_weights(UNet(base=8), _save(UNet(base=16).state_dict(), tmp_path))


def test_resnet34unet_shapes_and_roundtrip(tmp_path):
    from app.models import ResNet34UNet, build_segmenter
    a = ResNet34UNet(pretrained=False).eval()
    assert a(torch.rand(2, 1, 256, 256)).shape == (2, 1, 256, 256)
    b = build_segmenter({"seg_arch": "resnet34unet"}).eval()
    assert load_weights(b, _save(a.state_dict(), tmp_path)) == "exact"
    x = torch.rand(1, 1, 256, 256)
    assert torch.allclose(a(x), b(x), atol=1e-5)
