"""Exercise tile addressing and snapshot invalidation without a GPU."""

from __future__ import annotations

from contextlib import nullcontext

import pytest
import torch

from fairchem.core.models.uma.nn.wigner_topology import (
    kernel_indices,
    prepare_topology,
    wigner_prediction,
)


@pytest.mark.parametrize("matrix", [True, False])
def test_modified_kernel_view_invalidates_entire_snapshot(matrix):
    original = torch.tensor([[0, 1, 2], [2, 0, 2]])
    with wigner_prediction("shared") as state:
        carrier = prepare_topology(original, 3)
        view = carrier[:, 1:] if matrix else carrier[1]
        kernel_indices(view, 3).fill_(-1)
        # A writer on any private view invalidates both gather and scatter.
        torch.testing.assert_close(kernel_indices(carrier, 3), original)
        torch.testing.assert_close(kernel_indices(carrier[1], 3), original[1])
        assert (state.checks, state.hits) == (3, 1)


def test_carrier_storage_replacement_is_rechecked():
    with wigner_prediction("shared"):
        carrier = prepare_topology(torch.tensor([[0, 1], [1, 0]]), 2)
        carrier.data = torch.full_like(carrier, 2)
        with pytest.raises(ValueError, match="outside"):
            kernel_indices(carrier, 2)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_producer_preserves_tile_storage_and_row_pitch_in_both_directions(
    monkeypatch, dtype
):
    pytest.importorskip("triton")
    from fairchem.core.models.uma.nn import xpu_compiled_producer as producer

    calls = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(
                x, index, w, radial, g0, g1, g2, dx, dw, dr, pitch, *args, **kwargs
            ):
                # Recreate the address calculation of the Triton load, including
                # the tile's nonzero storage offset and the final short tile.
                seen = index.as_strided((2, grid[0]), (pitch, 1))
                torch.testing.assert_close(seen, expected)
                if storage is not None:
                    assert index.untyped_storage() is storage
                calls.append(pitch)

            return launch

    monkeypatch.setattr(producer, "_producer_block", Kernel())
    monkeypatch.setattr(torch.xpu, "device", nullcontext)
    monkeypatch.setattr(producer, "_require_strict_math", lambda: None)

    def run(index):
        x = torch.empty(5, 9, 7)
        w = torch.empty(index.shape[1], 35)
        radial = torch.empty(index.shape[1], 12 * 7)
        packed = producer.gather._init_fn(x, index, w, radial)
        producer._adjoint._init_fn(*packed, x, index, w, radial)

    external = torch.arange(26, dtype=dtype).view(2, 13) % 5
    with wigner_prediction("shared") as state:
        carrier = prepare_topology(external, 5)
        storage = state.topology.snapshot.untyped_storage()
        for tile in carrier.split(4, dim=1):
            expected = tile
            run(tile)
        assert (state.checks, state.hits) == (1, 8)
        assert calls == [13] * 24

    # Other legal layouts must retain their logical values.
    storage = None
    for view in (
        external[:, ::2],
        external.T.contiguous().T,
        external[0].expand(2, -1),
        torch._neg_view(-external),
    ):
        expected = view.clone()
        run(view)
