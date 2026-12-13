"""Xe scatter adjoint checks for 128-channel UMA-S inference."""

from __future__ import annotations

import os
from contextlib import nullcontext

import pytest
import torch


def _inputs(nodes, edges, device, dtype, channels=128):
    rng = torch.Generator().manual_seed(81)
    index = torch.randint(nodes, (2, edges + 2), generator=rng, dtype=dtype).to(device)
    # Pitched topology, repeated destinations and non-contiguous inputs.
    grad = torch.randn(nodes, channels, 9, generator=rng).mul_(0.2).to(device)
    blocks = tuple(
        torch.randn(edges, size * 2, generator=rng).mul_(0.2).to(device)[:, ::2]
        for size in (3 * channels, 4 * channels, 2 * channels, 35)
    )
    return grad.transpose(1, 2), blocks, index[:, 1:-1]


def test_consumer_adjoint_policy(monkeypatch):
    pytest.importorskip("triton")
    from fairchem.core.models.uma.nn import xpu_compiled_consumer as c
    from fairchem.core.models.uma.nn.xe_kernels import xe_prediction

    monkeypatch.setenv("TRITON_INTEL_FAST_MATH", "0")
    monkeypatch.setattr(torch.xpu, "device", nullcontext)
    launched = []

    class Kernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launched.append((self.name, grid, kwargs))

            return launch

    monkeypatch.setattr(c, "_edge_slabs_adjoint", Kernel("original"))
    monkeypatch.setattr(c, "_xe_scatter_adjoint", Kernel("xe"))
    for mode, channels, fma, expected in (
        ("off", 128, "off", "original"),
        ("so2", 128, "off", "original"),
        ("all", 64, "off", "original"),
        ("wigner", 128, "explicit", "original"),
        ("wigner", 128, "on", "original"),
        ("wigner", 128, "off", "xe"),
        ("all", 128, "off", "xe"),
    ):
        grad, blocks, index = _inputs(70, 311, "cpu", torch.int64, channels)
        with xe_prediction(mode) as calls:
            c._adjoint._init_fn(grad, *blocks, index, channels, fma)
        name, grid, kwargs = launched.pop()
        assert name == expected
        assert calls["consumer"] == int(expected == "xe")
        if name == "xe":
            assert grid == (311,)
            assert kwargs == {"num_warps": 1, "enable_fp_fusion": False}

    with xe_prediction("all") as calls:
        index[1, -1] = 70
        with pytest.raises(ValueError, match="outside the node range"):
            c._adjoint._init_fn(grad, *blocks, index, channels)
        c._adjoint._init_fn(grad, *(a[:0] for a in blocks), index[:, :0], channels)
        assert not launched
        assert not calls["consumer"]


def test_consumer_adjoint_interpreter(monkeypatch):
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Start a separate process with TRITON_INTERPRET=1")
    pytest.importorskip("triton.backends.intel.compiler")
    from fairchem.core.models.uma.nn import portable_wigner as p
    from fairchem.core.models.uma.nn import xpu_compiled_consumer as c
    from fairchem.core.models.uma.nn.xe_kernels import xe_prediction

    monkeypatch.setenv("TRITON_INTEL_FAST_MATH", "0")
    monkeypatch.setattr(torch.xpu, "device", nullcontext)
    grad, blocks, index = _inputs(70, 137, "cpu", torch.int32)
    ref = p.consumer_adjoint(grad, *blocks, index[1].long(), 128)
    with xe_prediction("wigner") as calls:
        actual = c._adjoint._init_fn(grad, *blocks, index[1], 128)
        assert calls["consumer"] == 1
    torch.testing.assert_close(actual, ref, rtol=2e-5, atol=2e-5)


@pytest.mark.skipif(not torch.xpu.is_available(), reason="Requires Intel XPU")
@pytest.mark.parametrize(
    ("nodes", "edges", "dtype"), [(70, 2443, torch.int32), (216, 9936, torch.int64)]
)
def test_xe_consumer_adjoint(monkeypatch, nodes, edges, dtype):
    from fairchem.core.models.uma.nn import portable_wigner as p
    from fairchem.core.models.uma.nn import xpu_compiled_consumer as c
    from fairchem.core.models.uma.nn.wigner_topology import (
        prepare_topology,
        wigner_prediction,
    )
    from fairchem.core.models.uma.nn.xe_kernels import xe_prediction

    monkeypatch.setenv("TRITON_INTEL_FAST_MATH", "0")
    grad, blocks, index = _inputs(nodes, edges, "xpu", dtype)
    for a in blocks:
        a.requires_grad_()
    ref = p.consumer_adjoint(grad, *blocks, index[1].long(), 128)
    with wigner_prediction("shared") as state, xe_prediction("wigner") as calls:
        carrier = prepare_topology(index, nodes)
        out = c.scatter(*blocks, carrier, nodes, 128)
        actual = torch.autograd.grad(out, blocks, grad)
        assert (state.checks, state.hits, calls["consumer"]) == (1, 2, 1)
    with xe_prediction("off") as calls:
        original = c._adjoint(grad, *blocks, index[1], 128)
        assert not calls["consumer"]
    torch.testing.assert_close(actual, ref, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(actual, original, rtol=2e-5, atol=2e-5)
