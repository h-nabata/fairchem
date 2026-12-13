"""Frozen SO(2) maps for packed, nonzero-order UMA-S edge features."""

from __future__ import annotations

import os
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture()
def so2(monkeypatch):
    monkeypatch.setenv("TRITON_INTEL_FAST_MATH", "0")
    pytest.importorskip("triton")
    from fairchem.core.models.uma.nn import xpu_so2

    return xpu_so2


def _inputs(edges, k, n, device):
    rng = torch.Generator(device=device).manual_seed(413)

    def matrix(rows, cols):
        return 0.1 * torch.randn(rows, cols, device=device, generator=rng)

    # Slices of larger edge slabs exercise non-unit row pitch and offsets.
    x = matrix(edges, 2 * k + 3)[:, 3:]
    w = matrix(2 * n, k)
    dy = matrix(edges, 2 * n + 7)[:, 7:]
    return x, w, dy


def _block(w):
    a, b = w.chunk(2)
    return torch.cat((torch.cat((a, -b), dim=1), torch.cat((b, a), dim=1)))


def test_so2_validates_layout_before_launch(so2):
    x, w, _ = _inputs(36, 128, 256, "cpu")
    for value, weight in (
        (x.double(), w),
        (x, w.to(torch.float16)),
        (x[:, :-1], w),
        (x, w[:-1]),
        (x, w.clone().requires_grad_()),
        (x.view(36, 2, 128), w),
    ):
        with pytest.raises(ValueError):
            so2._apply(value, weight, adjoint=False)
    assert so2._apply(x[:0], w, adjoint=False).shape == (0, 512)
    with pytest.raises(ValueError):
        so2._apply(x, w, adjoint=True)


def test_so2_higher_order_vjp(so2):
    x, w, _ = _inputs(70, 256, 128, "cpu")
    y = (x.requires_grad_() @ _block(w).T).sin()
    v = y.square()
    actual, dw = so2._backward(SimpleNamespace(saved_tensors=(w,)), v)
    assert dw is None
    expected = v @ _block(w)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), x, retain_graph=True),
        torch.autograd.grad(expected.sum(), x),
    )


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason="run in a CPU process with TRITON_INTERPRET=1",
)
@pytest.mark.parametrize(("edges", "k", "n"), [(36, 512, 256), (70, 128, 128)])
def test_so2_interpreted_packed_forward_and_dx(so2, monkeypatch, edges, k, n):
    monkeypatch.setattr(torch.xpu, "device", nullcontext)
    x, w, dy = _inputs(edges, k, n, "cpu")
    block = _block(w)
    torch.testing.assert_close(
        so2._apply(x, w, adjoint=False), x @ block.T, atol=5e-6, rtol=1e-5
    )
    torch.testing.assert_close(
        so2._apply(dy, w, adjoint=True), dy @ block, atol=5e-6, rtol=1e-5
    )


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires Intel XPU")
@pytest.mark.parametrize(
    ("edges", "k", "n"),
    [(2442, 512, 256), (6106, 256, 128), (9936, 256, 256), (2442, 128, 128)],
)
def test_so2_xpu_packed_forward_and_dx(so2, edges, k, n):
    from fairchem.core.models.uma.nn.wigner_topology import wigner_prediction
    from fairchem.core.models.uma.nn.xe_kernels import xe_prediction

    # Use the edge counts of the 70, 168 and 216 atom benchmarks.
    x, w, dy = _inputs(edges, k, n, "xpu:0")
    x.requires_grad_()
    block = _block(w)
    with wigner_prediction("shared"), xe_prediction("so2") as counts:
        y = so2.packed_mm(x, w)
        (dx,) = torch.autograd.grad(y, x, dy)
    assert counts["so2"] == counts["so2_dx"] == 1
    torch.testing.assert_close(y, x @ block.T, atol=5e-6, rtol=1e-5)
    torch.testing.assert_close(dx, dy @ block, atol=5e-6, rtol=1e-5)
