"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

Check radial tables against the original MLP and its analytic derivatives.
"""

from __future__ import annotations

from math import comb

import pytest
import torch

from fairchem.core.models.uma.nn.quintic_radial import quintic_lookup_reference
from fairchem.core.models.uma.nn.radial import GaussianSmearing, RadialMLP
from fairchem.core.models.uma.nn.unified_radial import UnifiedRadialMLP


@pytest.fixture()
def radial():
    torch.manual_seed(81)
    model = UnifiedRadialMLP([RadialMLP([12, 8, 8, 7]) for _ in range(2)]).eval()
    gaussian = GaussianSmearing(0, 3, num_gaussians=6).eval()
    return model, gaussian, torch.randn(4, 3), torch.randn(4, 3)


def _evaluate(radial, distances, source, target, table):
    model, gaussian, source_embedding, target_embedding = radial
    if table:
        projections = model.forward_quintic(
            distances,
            source,
            target,
            source_embedding,
            target_embedding,
            gaussian,
            3.0,
            intervals=128,
            max_bytes=16 << 20,
            mode="table",
        )
        return torch.stack([layer.materialize() for layer in projections])
    features = torch.cat(
        [gaussian(distances), source_embedding[source], target_embedding[target]], dim=1
    )
    return torch.stack(model(features))


def test_lookup_reproduces_quintic_and_two_derivatives_at_interval_boundaries():
    # Exact local coefficients of (d + offset)**5 in the unit coordinate
    # u = (d - left) / step, including both sides of the middle knot.
    step = 0.25
    offsets = torch.tensor([0.125, -0.25])
    left = offsets[:, None] + step * torch.arange(4)[None, :]
    coefficients = torch.stack(
        [comb(5, k) * left ** (5 - k) * step**k for k in range(6)], dim=2
    ).unsqueeze(-1)
    distance = torch.tensor([0, 0.5 - 1e-5, 0.5, 0.5 + 1e-5, 1.0], requires_grad=True)
    pair = torch.tensor([1, 0, 0, 0, 1])
    value = quintic_lookup_reference(distance, pair, coefficients, 1 / step).flatten()
    (first,) = torch.autograd.grad(value.sum(), distance, create_graph=True)
    (second,) = torch.autograd.grad(first.sum(), distance)
    x = distance.detach() + offsets[pair]
    for observed, expected in zip(
        (value, first, second), (x**5, 5 * x**4, 20 * x**3), strict=True
    ):
        torch.testing.assert_close(observed, expected, rtol=2e-6, atol=2e-7)


def test_directed_pairs_at_nodes_and_interior_have_the_correct_derivatives(radial):
    # 0.9375 is an interior node (40/128 of the cutoff). The first pair and
    # its reverse occur at the same distance, exposing an unordered pair key.
    distances = torch.tensor(
        [1.413, 1.413, 0.0, 0.9375 - 1e-5, 0.9375, 0.9375 + 1e-5, 3.0, -0.12, 3.11],
        requires_grad=True,
    )
    source = torch.tensor([1, 3, 1, 1, 1, 1, 1, 2, 2])
    target = torch.tensor([3, 1, 3, 3, 3, 3, 3, 1, 1])

    def derivatives(table):
        output = _evaluate(radial, distances, source, target, table)
        # Each edge is independent. Per-layer and per-output weights keep the
        # derivative comparison sensitive to the directed learned embeddings.
        weights = torch.arange(1, 15, dtype=output.dtype).reshape(2, 1, 7) / 14
        (first,) = torch.autograd.grad(
            (output * weights).sum(), distances, create_graph=True
        )
        (second,) = torch.autograd.grad(first.sum(), distances)
        return output, first, second

    reference = derivatives(False)
    assert (reference[0][:, 0] - reference[0][:, 1]).abs().max() > 1e-3
    actual = derivatives(True)
    for candidate, expected, atol in zip(
        actual, reference, (2e-6, 3e-6, 3e-5), strict=True
    ):
        torch.testing.assert_close(candidate, expected, rtol=3e-4, atol=atol)
    stats = radial[0].quintic_radial_stats()
    assert stats["table_lookups"] > 0
    assert stats["exact_edges"] >= 2


@pytest.mark.parametrize("mutation", ["source", "target", "packed_weights", "gaussian"])
def test_warm_cache_tracks_live_radial_inputs(radial, mutation):
    model, gaussian, source_embedding, target_embedding = radial
    r = torch.tensor([1.25, 1.923])
    source, target = torch.tensor([1, 2]), torch.tensor([3, 1])
    first = _evaluate(radial, r, source, target, True)
    cold = model.quintic_radial_stats().copy()
    torch.testing.assert_close(_evaluate(radial, r, source, target, True), first)
    warm = model.quintic_radial_stats().copy()
    assert warm["builds"] == cold["builds"]
    assert warm["hits"] > cold["hits"]

    if mutation == "source":
        source_embedding[1].add_(0.75)
    elif mutation == "target":
        target_embedding[3].sub_(0.5)
    elif mutation == "packed_weights":
        model.W1_cat[0].add_(0.35)
    else:
        gaussian.offset.add_(0.1)
    exact = _evaluate(radial, r, source, target, False)
    assert (exact - first).abs().max() > 1e-4
    torch.testing.assert_close(
        _evaluate(radial, r, source, target, True), exact, rtol=2e-5, atol=2e-6
    )


def test_pending_backward_survives_a_change_of_directed_pairs(radial):
    # A later forward can discover new element pairs while a previous force
    # or curvature evaluation still refers to its own table.
    r = torch.tensor([0.81, 2.17], requires_grad=True)
    src, dst = torch.tensor([2, 3]), torch.tensor([0, 1])
    first = _evaluate(radial, r, src, dst, True)
    _evaluate(radial, r.detach(), dst, src, True)
    exact = _evaluate(radial, r, src, dst, False)

    def derivatives(output):
        (slope,) = torch.autograd.grad(output.square().sum(), r, create_graph=True)
        (curvature,) = torch.autograd.grad(slope.sum(), r)
        return slope, curvature

    actual = derivatives(first)
    expected = derivatives(exact)
    torch.testing.assert_close(actual[0], expected[0], rtol=2e-5, atol=3e-6)
    torch.testing.assert_close(actual[1], expected[1], rtol=3e-4, atol=3e-5)
