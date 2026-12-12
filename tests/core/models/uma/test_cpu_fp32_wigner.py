"""Exact CPU FP32 comparisons for the compact Wigner producer and scatter."""

from __future__ import annotations

import pytest
import torch

from fairchem.core.models.uma.nn.portable_wigner import _rotate_blocks, segmented_sum


def _slice_rotation(features, wigner):
    blocks = []
    for start, width, offset in ((0, 1, 0), (1, 3, 1), (4, 5, 10)):
        part = features[:, start : start + width]
        rotation = wigner[:, offset : offset + width * width].reshape(-1, width, width)
        blocks.extend(torch.bmm(rotation, part).unbind(1))
    return blocks


@pytest.mark.parametrize("edges", [0, 1, 67])
def test_degree_split_matches_slicing_including_double_backward(edges):
    generator = torch.Generator().manual_seed(712)
    features = torch.randn(edges, 9, 512, generator=generator)[:, :, ::2]
    wigner = torch.randn(edges, 70, generator=generator)[:, ::2]
    inputs = (features.requires_grad_(), wigner.requires_grad_())

    def evaluate(rotate):
        blocks = rotate(*inputs)
        loss = sum(block.sin().sum() for block in blocks)
        grad = torch.autograd.grad(loss, inputs, create_graph=True)
        hvp = torch.autograd.grad(sum(g.sum() for g in grad), inputs)
        return *blocks, *grad, *hvp

    actual = evaluate(_rotate_blocks)
    expected = evaluate(_slice_rotation)
    for got, reference in zip(actual, expected, strict=True):
        assert torch.equal(got, reference)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("width", [1, 3, 5])
def test_cpu_single_pass_matches_stable_csr_and_owns_indices(monkeypatch, dtype, width):
    monkeypatch.setenv("FAIRCHEM_XPU_WIGNER_CSR_CHUNK_EDGES", "0")
    generator = torch.Generator().manual_seed(328)
    target = torch.randint(7, (2050,), generator=generator, dtype=dtype)[::2]
    target[::2] = 4  # Unsorted, with one hub and two empty rows.
    x = torch.randn(len(target), width, 128, generator=generator, requires_grad=True)
    seed = torch.randn(9, width, 128, generator=generator)
    order = target.argsort(stable=True)
    lengths = torch.bincount(target.long(), minlength=9)
    expected = torch.segment_reduce(
        x.sin().index_select(0, order), "sum", lengths=lengths
    )
    y = segmented_sum(x.sin(), target, 9)
    assert torch.equal(y, expected)
    row_grad = seed.index_select(0, target)
    # An untracked alias edit must not change the target saved for backward.
    target.numpy()[:] = 0
    grad = torch.autograd.grad(y, x, seed, create_graph=True)[0]
    hvp = torch.autograd.grad(grad.sum(), x)[0]
    assert torch.equal(grad, row_grad * x.cos())
    assert torch.equal(hvp, -row_grad * x.sin())
