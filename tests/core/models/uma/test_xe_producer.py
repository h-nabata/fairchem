"""Xe UMA-S producer VJP, including odd edge tiles and repeated endpoints."""

from __future__ import annotations

import os
from contextlib import nullcontext

import pytest
import torch

from fairchem.core.models.uma.nn.wigner_topology import wigner_prediction
from fairchem.core.models.uma.nn.xe_kernels import xe_prediction


def test_xe_producer_dispatch(monkeypatch):
    pytest.importorskip("triton.backends.intel.compiler")
    from fairchem.core.models.uma.nn import xpu_compiled_producer as producer

    launches = []

    class Capture:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append((self.name, grid, kwargs))

            return launch

    monkeypatch.setattr(torch.xpu, "device", nullcontext)
    monkeypatch.setattr(producer, "_producer_block", Capture("generic"))
    monkeypatch.setattr(producer, "_xe_producer_adjoint", Capture("xe"))
    monkeypatch.setenv("FAIRCHEM_XPU_WIGNER_GRFS", "auto")

    def run(*, channels=128, edges=337, backward=True, fma="off", mode="wigner"):
        launches.clear()
        nodes = torch.empty(64, 9, channels)
        w = torch.empty(edges, 35)
        index = torch.zeros(2, edges, dtype=torch.long)
        with xe_prediction(mode) as counts:
            producer._launch(nodes, index, w, *([None] * 7), backward=backward, fma=fma)
            return counts["producer"]

    assert run() == 1
    assert launches == [
        ("xe", (337,), {"num_warps": warps, "enable_fp_fusion": False})
        for warps in (1, 2, 4)
    ]
    assert run(edges=0) == 0
    assert not launches
    for kwargs in (
        {"mode": "off"},
        {"mode": "so2"},
        {"channels": 64},
        {"backward": False},
        {"fma": "on"},
        {"fma": "explicit"},
    ):
        assert run(**kwargs) == 0
        assert [name for name, _, _ in launches] == ["generic"] * 3
    monkeypatch.setattr(producer, "_large_grf_adjoint", lambda: True)
    assert run() == 0
    assert [name for name, _, _ in launches] == ["generic"] * 3


@pytest.mark.parametrize(
    ("device", "nodes", "edges", "dtype"),
    [
        pytest.param(
            "cpu",
            36,
            41,
            torch.int32,
            marks=pytest.mark.skipif(
                os.environ.get("TRITON_INTERPRET") != "1",
                reason="CPU kernel test requires TRITON_INTERPRET=1",
            ),
        ),
        pytest.param(
            "xpu",
            64,
            641,
            torch.int32,
            marks=pytest.mark.skipif(
                not torch.xpu.is_available(), reason="Requires Intel XPU"
            ),
        ),
        pytest.param(
            "xpu",
            216,
            2381,
            torch.int64,
            marks=pytest.mark.skipif(
                not torch.xpu.is_available(), reason="Requires Intel XPU"
            ),
        ),
    ],
)
def test_xe_producer_gradient(device, nodes, edges, dtype, monkeypatch):
    pytest.importorskip("triton.backends.intel.compiler")
    from fairchem.core.models.uma.nn import portable_wigner as portable
    from fairchem.core.models.uma.nn import xpu_compiled_producer as producer

    monkeypatch.setenv("FAIRCHEM_XPU_WIGNER_GRFS", "auto")
    monkeypatch.setenv("TRITON_INTEL_FAST_MATH", "0")
    rng = torch.Generator().manual_seed(144)
    index = torch.randint(0, nodes, (2, edges + 6), dtype=dtype, generator=rng)
    index[1, ::3] = 3
    index = index.to(device)[:, 2:-4]
    assert index.stride(0) != edges

    def sample(*shape):
        return (torch.randn(shape, generator=rng) * 0.2).to(device).requires_grad_()

    x, w, radial = sample(nodes, 9, 128), sample(edges, 35), sample(edges, 1536)
    ref = portable.producer_reference(x, index, w, radial, 128)
    grad = tuple(sample(*t.shape).detach() for t in ref)
    expected = torch.autograd.grad(ref, (x, w, radial), grad)
    with wigner_prediction("shared"), xe_prediction("wigner") as counts:
        if device == "cpu":
            monkeypatch.setattr(torch.xpu, "device", nullcontext)
            result = producer._adjoint._init_fn(*grad, x, index, w, radial, "off")
        else:
            packed = producer.gather(x, index, w, radial)
            result = torch.autograd.grad(packed, (x, w, radial), grad)
        assert counts["producer"] == 1
        torch.testing.assert_close(result, expected, rtol=2e-5, atol=2e-5)
        index[0, 0] = nodes
        with pytest.raises(ValueError, match="outside"):
            producer._adjoint._init_fn(*grad, x, index, w, radial, "off")
        assert counts["producer"] == 1
