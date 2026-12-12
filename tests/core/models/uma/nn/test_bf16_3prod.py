"""Tests for the explicit three-product BF16 approximation."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from fairchem.core.models.uma.nn import approximate_linear
from fairchem.core.units.mlip_unit.api.inference import InferenceSettings
from fairchem.core.units.mlip_unit.api.series_b import SeriesBSettings
from fairchem.core.units.mlip_unit.series_b_runtime import validate_series_b


def _parts(tensor):
    high = tensor.bfloat16().float()
    return high, (tensor - high).bfloat16().float()


@pytest.mark.parametrize("precision,products", [("bf16_3prod", 3), ("bf16_split2", 4)])
def test_number_of_gemms_and_low_low_term(monkeypatch, precision, products):
    layer = nn.Linear(1, 1, bias=False).eval().requires_grad_(False)
    # Both residuals and their product are exact and nonzero in FP32.
    layer.weight.fill_(1 + 2**-9)
    model = nn.Sequential(layer).eval()
    manifest = approximate_linear.apply_linear_approximations(
        model, gemm_precision=precision, low_precision_emulation=True
    )
    assert manifest["gemm_precision"] == precision
    mm = approximate_linear._mm_fp32_output
    calls = []

    def record(left, right, emulation):
        calls.append((left.dtype, right.dtype))
        return mm(left, right, emulation)

    monkeypatch.setattr(approximate_linear, "_mm_fp32_output", record)
    output = model(torch.tensor([[1 + 2**-9]]))
    assert calls == [(torch.bfloat16, torch.bfloat16)] * products
    assert output.dtype == torch.float32
    assert output.item() == 1 + 2**-8 + (2**-18 if products == 4 else 0)


@pytest.mark.parametrize("bits", [None, 4, 8])
def test_bf16_3prod_frozen_linear_surrogate_derivatives(bits):
    rng = torch.Generator().manual_seed(47)
    layer = nn.Linear(7, 5).eval().requires_grad_(False)
    layer.weight.copy_(torch.randn(5, 7, generator=rng))
    layer.bias.copy_(torch.randn(5, generator=rng))
    model = nn.Sequential(layer).eval()
    approximate_linear.apply_linear_approximations(
        model,
        gemm_precision="bf16_3prod",
        low_precision_emulation=True,
        weight_bits=bits,
        packed_tile_rows=3 if bits else None,
    )
    x = torch.randn(6, 14, generator=rng)[:, ::2].requires_grad_()
    xh, xl = _parts(x.detach())
    wh, wl = _parts(model[0].materialized_weight())
    y = model(x)
    expected = (xh @ wl.T + xl @ wh.T) + xh @ wh.T + layer.bias
    torch.testing.assert_close(y, expected)
    # Straight-through derivatives use the FP32 reconstruction of the frozen
    # weight. Differentiating finite differences of BF16 casts would be invalid.
    weight = wh + wl
    grad = torch.autograd.grad(y.square().sum(), x, create_graph=True)[0]
    torch.testing.assert_close(grad, 2 * y @ weight)
    v = torch.randn(x.shape, generator=rng)
    _, jvp = torch.func.jvp(model, (x,), (v,))
    torch.testing.assert_close(jvp, v @ weight.T)
    hvp = torch.autograd.grad(grad, x, v)[0]
    torch.testing.assert_close(hvp, 2 * (v @ weight.T) @ weight)


def test_series_b_explicit_cpu_reference_only():
    assert not SeriesBSettings().enabled
    settings = InferenceSettings(
        activation_checkpointing=False, series_b={"gemm_precision": "bf16_3prod"}
    )
    assert settings.series_b.linear_enabled
    with pytest.raises(ValueError, match="low_precision_emulation"):
        validate_series_b(settings, "cpu")
