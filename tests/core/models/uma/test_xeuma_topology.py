"""Exercise the production validation path with host tensors and no fake GPU."""

from __future__ import annotations

import pytest
import torch

from fairchem.core.models.uma.nn.portable_wigner import (
    _validate_kernel_indices,
    _wigner_fma,
)
from fairchem.core.models.uma.nn.wigner_topology import (
    kernel_indices,
    prepare_topology,
    wigner_prediction,
)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("compile", [False, True])
def test_validated_topology_is_private_and_per_prediction(dtype, compile):
    def prepare(index):
        matrix = prepare_topology(index, 4)
        return matrix, matrix[1]

    if compile:
        prepare = torch.compile(prepare, backend="aot_eager", fullgraph=True)
    previous = torch.autograd.is_multithreading_enabled()
    for edges in (5, 9, 0, 5):
        source = torch.arange(2 * edges, dtype=dtype).view(edges, 2).T % 4
        with wigner_prediction("shared") as counters:
            assert not torch.autograd.is_multithreading_enabled()
            matrix, target = prepare(source)
            original = source.clone()
            source.fill_(8)
            for _ in range(8):
                torch.testing.assert_close(kernel_indices(matrix, 4), original)
                torch.testing.assert_close(kernel_indices(target, 4), original[1])
            assert (counters.checks, counters.hits) == (1, 16)
            if edges:
                with pytest.raises(ValueError, match="outside"):
                    kernel_indices(source, 4)
                with pytest.raises(ValueError, match="outside"):
                    kernel_indices(matrix, 1)
                target[0] = 4
                with pytest.raises(ValueError, match="outside"):
                    kernel_indices(matrix, 4)
                with pytest.raises(ValueError, match="outside"):
                    kernel_indices(target, 4)
        assert counters.topology is None
        assert torch.autograd.is_multithreading_enabled() == previous


def test_independent_alias_cannot_redirect_snapshot_or_escape_checks():
    original = torch.tensor([[0, 1], [2, 3]])
    external = original.clone()
    alias = torch.empty(0, dtype=torch.long).set_(
        external.untyped_storage(), 0, (2, 2), (2, 1)
    )
    with wigner_prediction("shared"):
        carrier = prepare_topology(external, 4)
        _validate_kernel_indices(external, 4)
        alias[1, 0] = -1
        for fn in (kernel_indices, _validate_kernel_indices, prepare_topology):
            with pytest.raises(ValueError, match="outside"):
                fn(external, 4)
        carrier = prepare_topology(original, 4)
        carrier.data.fill_(-1)
        torch.testing.assert_close(kernel_indices(carrier, 4), original)
        with pytest.raises(ValueError, match="outside"):
            kernel_indices(carrier[0], 4)
    with pytest.raises(ValueError, match="outside"):
        kernel_indices(carrier, 4)


def test_rebuild_nesting_and_inference_mode(monkeypatch):
    monkeypatch.setenv("FAIRCHEM_XPU_WIGNER_FMA", "explicit")
    with wigner_prediction("shared", "on") as outer:
        assert _wigner_fma() == "on"
        first = prepare_topology(torch.tensor([[0], [1]]), 2)
        with wigner_prediction("checked") as inner:
            assert _wigner_fma() == "off"
            kernel_indices(first, 2)
            assert (inner.checks, inner.hits) == (1, 0)
        kernel_indices(first, 2)
        assert outer.hits == 1
        second = prepare_topology(torch.tensor([[1], [0]]), 2)
        kernel_indices(first, 2)
        kernel_indices(second, 2)
        assert (outer.checks, outer.hits) == (3, 2)
        with torch.inference_mode():
            raw = prepare_topology(torch.tensor([[0], [1]]), 2)
            raw.fill_(3)
            with pytest.raises(ValueError, match="outside"):
                kernel_indices(raw, 2)
        assert outer.topology is None
    assert _wigner_fma() == "explicit"


@pytest.mark.skipif(not torch.xpu.is_available(), reason="Requires Intel XPU")
@pytest.mark.parametrize("compile", [False, True])
def test_live_xpu_reuses_snapshot_in_adjoint(compile):
    from fairchem.core.models.uma.nn import xpu_compiled_producer  # noqa: F401
    from fairchem.core.models.uma.nn.portable_wigner import consumer, producer

    def step(x, idx, w, r):
        idx = prepare_topology(idx, x.shape[0])
        buffers = producer(x, idx, w, r, 4)
        return consumer(*buffers, w, idx[1], x.shape[0], 8)

    if compile:
        step = torch.compile(step, fullgraph=True)
    index = torch.tensor([[1, 0, 2], [2, 1, 1]], device="xpu")
    args = (
        torch.randn(3, 9, 4, device="xpu", requires_grad=True),
        index,
        torch.randn(3, 35, device="xpu", requires_grad=True),
        torch.randn(3, 48, device="xpu", requires_grad=True),
    )
    for _ in range(2):
        with wigner_prediction("shared") as counters:
            result = step(*args)
            result.sum().backward()
            assert (counters.checks, counters.hits) == (1, 4)


def test_scoped_tile_views_validate_only_once():
    with wigner_prediction("shared") as state:
        matrix = prepare_topology(torch.arange(26).view(2, 13) % 8, 8)
        for tile in matrix.split(4, dim=1):
            torch.testing.assert_close(kernel_indices(tile, 8), tile)
            torch.testing.assert_close(kernel_indices(tile[1], 8), tile[1])
        assert (state.checks, state.hits) == (1, 8)
        for bad in (matrix[0], matrix[:, ::2], matrix[1, ::2]):
            kernel_indices(bad, 8)
        assert (state.checks, state.hits) == (4, 8)


def test_compiled_dispatch_reuses_indices_across_four_layers(monkeypatch):
    """CPU arithmetic behind the actual operator schemas tests AOT and autograd."""
    pytest.importorskip("triton")
    from fairchem.core.models.uma.nn import (
        portable_wigner as portable,
    )
    from fairchem.core.models.uma.nn import (
        xpu_compiled_consumer as c,
    )
    from fairchem.core.models.uma.nn import (
        xpu_compiled_producer as p,
    )

    def gather(x, idx, w, r, fma="off"):
        idx = p._validate(x, idx, w, r)
        return portable.producer_reference(x, idx, w, r, x.shape[2])

    def scatter(a, b, d, w, idx, n, channels, fma="off"):
        idx = c._validate(a, b, d, w, idx, n, channels)
        return portable.consumer_reference(a, b, d, w, idx, n, channels)

    def gather_grad(a, b, d, x, idx, w, r, fma="off"):
        idx = p._validate(x, idx, w, r)
        return portable.producer_adjoint(a, b, d, x, idx, w, r, x.shape[2])

    def scatter_grad(grad, a, b, d, w, idx, channels, fma="off"):
        idx = c._validate(a, b, d, w, idx, grad.shape[0], channels)
        return portable.consumer_adjoint(grad, a, b, d, w, idx, channels)

    def step(x, idx, w, r, shared):
        if shared:
            idx = prepare_topology(idx, 4)
        for _ in range(4):
            buffers = portable.producer(x, idx, w, r, 4)
            x = portable.consumer(*buffers, w, idx[1], 4, 8)[:, :, :4]
        return x

    monkeypatch.setattr(portable, "_compiled_wigner_enabled", lambda *args: True)
    with torch.library._scoped_library("fairchem_xpu", "IMPL", "CPU") as lib:
        lib.impl("wigner_gather", gather)
        lib.impl("wigner_scatter", scatter)
        lib.impl("wigner_gather_adjoint", gather_grad)
        lib.impl("wigner_scatter_adjoint", scatter_grad)
        compiled = torch.compile(
            step, backend="aot_eager", fullgraph=True, dynamic=True
        )
        for edges in (7, 9):
            x = torch.randn(4, 9, 4, requires_grad=True)
            idx = torch.randint(0, 4, (2, edges))
            w = torch.randn(edges, 35, requires_grad=True)
            r = torch.randn(edges, 48, requires_grad=True)
            for mode in ("checked", "shared"):
                with wigner_prediction(mode) as state:
                    y = compiled(x, idx, w, r, mode == "shared")
                    grad = torch.autograd.grad(y.sum(), (x, w, r))
                if mode == "checked":
                    assert (state.checks, state.hits) == (16, 0)
                    expected = (y, *grad)
                else:
                    assert (state.checks, state.hits) == (1, 16)
                    torch.testing.assert_close((y, *grad), expected)
