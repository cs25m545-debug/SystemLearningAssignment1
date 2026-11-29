import json
import math

import pytest
import torch
from torch import nn

from mobilenet.compression import (
    CompressedMobileNet,
    PackedActivation,
    PackedConv,
    PackedLinear,
    PackedWeight,
    pack_codes,
    state_bytes,
    unpack_codes,
)
from mobilenet.model import make_model
from mobilenet.report import build_report


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("count", [0, 1, 7, 32, 33])
def test_packing_roundtrip(bits, count):
    codes = torch.arange(count).remainder(2**bits).to(torch.uint8)
    packed = pack_codes(codes, bits)
    assert packed.numel() == math.ceil(count * bits / 8)
    assert torch.equal(unpack_codes(packed, bits, count), codes)


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_weight_error_and_actual_storage(bits):
    weight = torch.randn(12, 16, 3, 3)
    packed = PackedWeight(weight, bits)
    restored = packed.decode("cpu")
    scale = packed.scale.reshape(12, 1, 1, 1)
    assert ((restored - weight).abs() <= scale / 2 + 1e-6).all()
    assert state_bytes(packed) < weight.numel() * 4
    assert list(packed.parameters()) == []


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_activation_zero_signed_and_metadata(bits):
    for value in (torch.zeros(2, 3, 4, 5), torch.randn(2, 3, 4, 5)):
        packed = PackedActivation.encode(value, bits)
        restored = packed.decode("cpu")
        assert restored.shape == value.shape
        assert ((restored - value).abs() <= packed.scale / 2 + 1e-6).all()
        assert packed.nbytes == math.ceil(value.numel() * bits / 8) + 4 + 5 * 8


def test_invalid_and_nonfinite_inputs():
    with pytest.raises(ValueError):
        pack_codes(torch.tensor([4], dtype=torch.uint8), 2)
    with pytest.raises(ValueError):
        unpack_codes(torch.zeros(2, dtype=torch.uint8), 4, 1)
    with pytest.raises(ValueError):
        PackedActivation.encode(torch.zeros(3), 3)
    with pytest.raises(FloatingPointError):
        PackedActivation.encode(torch.tensor([float("nan")]), 8)


def test_full_model_compresses_all_affine_layers_and_preserves_source():
    torch.set_num_threads(1)
    model = make_model(0.1).eval()
    original = {k: v.clone() for k, v in model.state_dict().items()}
    compressed = CompressedMobileNet(model, 8, 8)
    with torch.inference_mode():
        output = compressed(torch.randn(2, 3, 32, 32))
    assert output.shape == (2, 10)
    assert torch.isfinite(output).all()
    assert not any(isinstance(m, (nn.Conv2d, nn.Linear)) for m in compressed.modules())
    assert any(isinstance(m, PackedConv) for m in compressed.modules())
    assert any(isinstance(m, PackedLinear) for m in compressed.modules())
    memory = compressed.memory()
    assert memory["packed_model_bytes"] < memory["baseline_model_bytes"]
    assert len(compressed.boundary_stats) == len(model.features)
    assert memory["boundary_packed_bytes"] < memory["boundary_fp32_bytes"]
    assert all(torch.equal(v, original[k]) for k, v in model.state_dict().items())


def test_packed_operators_match_explicit_decoding():
    value = torch.randn(2, 4, 7, 7)
    conv = nn.Conv2d(4, 4, 3, padding=1, groups=4)
    packed = PackedConv(conv, 4)
    expected = torch.nn.functional.conv2d(
        value, packed.weight.decode("cpu"), conv.bias, padding=1, groups=4
    )
    torch.testing.assert_close(packed(value), expected)
    linear = nn.Linear(4, 3, bias=False)
    packed_linear = PackedLinear(linear, 4)
    value = torch.randn(2, 4)
    torch.testing.assert_close(
        packed_linear(value),
        torch.nn.functional.linear(value, packed_linear.weight.decode("cpu")),
    )


def test_submission_report_rejects_synthetic_or_incomplete_results(tmp_path):
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"configurations": [], "synthetic": True}))
    with pytest.raises(ValueError, match="Submission requires"):
        build_report(tmp_path, results, tmp_path / "submission.pdf")
