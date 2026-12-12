"""Keep graph validation on the path that reads the periodicity decision."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from fairchem.core.graph import compute
from fairchem.core.graph import radius_graph_pbc as radius


def _data(periodic):
    return SimpleNamespace(
        pos=torch.tensor([[0.0, 0, 0], [1.0, 0, 0]], requires_grad=True),
        cell=(torch.eye(3) * 5).unsqueeze(0).requires_grad_(),
        pbc=torch.full((1, 3), periodic),
        natoms=torch.tensor([2]),
        batch=torch.zeros(2, dtype=torch.long),
    )


@pytest.mark.parametrize("periodic", [True, False])
def test_single_validation_read_and_shape_based_count(monkeypatch, periodic):
    data = _data(periodic)
    reads = []
    counts = []
    original = torch.Tensor.tolist
    original_cap = radius.get_max_neighbors_mask

    def record(self):
        result = original(self)
        if self.dtype == torch.bool and self.ndim == 1:
            reads.append(result.copy())
        return result

    def cap(*args, **kwargs):
        counts.append(kwargs["_atom_count"])
        return original_cap(*args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "tolist", record)
    monkeypatch.setattr(radius, "get_max_neighbors_mask", cap)
    graph = compute.generate_graph(
        data, 2.5, 16, False, 2, data.pbc, geometry_only=True
    )
    assert counts == [2]
    assert reads == [[True, True, True, periodic]]
    assert graph["edge_index"].shape == (2, 2)
    (grad,) = torch.autograd.grad(graph["edge_distance"].sum(), (data.pos,))
    torch.testing.assert_close(grad, torch.tensor([[-2.0, 0, 0], [2.0, 0, 0]]))


@pytest.mark.parametrize("periodic", [True, False])
def test_geometry_revalidated_after_mutation(periodic):
    data = _data(periodic)
    compute.generate_graph(data, 2.5, 16, False, 2, data.pbc)
    data.natoms.add_(1)
    with pytest.raises(ValueError, match="sum to the atom count"):
        compute.generate_graph(data, 2.5, 16, False, 2, data.pbc)
    data.natoms.sub_(1)
    with torch.no_grad():
        data.pos[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        compute.generate_graph(data, 2.5, 16, False, 2, data.pbc)


def _medium(n, periodic):
    xyz = torch.rand(n, 3, generator=torch.Generator().manual_seed(7104)) * 9
    return SimpleNamespace(
        pos=xyz.requires_grad_(),
        cell=(torch.eye(3) * 10).unsqueeze(0).requires_grad_(),
        pbc=torch.full((1, 3), periodic),
        natoms=torch.tensor([n]),
        batch=torch.zeros(n, dtype=torch.long),
    )


@pytest.mark.parametrize("periodic", [False, True])
def test_dense_cell_counts_preserve_ties_and_cap(monkeypatch, periodic):
    data = _medium(64, periodic)
    # A shell of exact ties exercises the original within-cell sort order.
    with torch.no_grad():
        data.pos[:4] = data.pos.new_tensor([[1, 1, 1], [2, 1, 1], [1, 2, 1], [1, 1, 2]])

    def build():
        return [
            radius.radius_graph_pbc_v2(data, 4.4, 2, strict) for strict in (False, True)
        ]

    with monkeypatch.context() as patch:
        patch.setattr(radius, "_DENSE_GRID_RATIO", 0)
        sparse = build()

    def unexpected(*args, **kwargs):
        pytest.fail("dense grid should not create a dynamic unique output")

    monkeypatch.setattr(torch, "unique_consecutive", unexpected)
    torch.testing.assert_close(build(), sparse, atol=0, rtol=0)


@pytest.mark.parametrize("method", ["cell", "all_pairs", "auto"])
def test_nonperiodic_degree_bound_and_zero_cell_gradient(monkeypatch, method):
    data = _medium(168, False)
    original = radius.get_max_neighbors_mask
    recorded = []

    def cap(*args, **kwargs):
        assert kwargs["_source_count"] == len(data.pos)
        mask, counts = original(*args, **kwargs)
        kwargs.pop("_source_count")
        reference = original(*args, **kwargs)
        torch.testing.assert_close((mask, counts), reference)
        recorded.append(mask.stride(0))
        return mask, counts

    def unexpected(*args, **kwargs):
        pytest.fail("zero shifts should not need image precision detection")

    monkeypatch.setattr(radius, "get_max_neighbors_mask", cap)
    monkeypatch.setattr(compute, "needs_wide_image_math", unexpected)
    graph = compute.generate_graph(
        data,
        3.5,
        len(data.pos),
        False,
        2,
        data.pbc,
        graph_search_method=method,
        geometry_only=True,
    )
    assert recorded == [0]
    row, col = graph["edge_index"]
    expected = data.pos[row] - data.pos[col]
    torch.testing.assert_close(graph["edge_distance_vec"], expected, rtol=0, atol=0)
    force, stress = torch.autograd.grad(
        graph["edge_distance"].sum(),
        (data.pos, data.cell),
        create_graph=True,
    )
    assert torch.isfinite(force).all()
    assert torch.equal(stress, torch.zeros_like(stress))
    (second,) = torch.autograd.grad(force.square().sum(), (data.cell,))
    assert torch.equal(second, torch.zeros_like(second))


def test_single_system_still_rejects_invalid_batch_and_volume():
    data = _medium(216, True)
    data.batch[-1] = 1
    with pytest.raises(ValueError, match="out-of-range"):
        radius.radius_graph_pbc_v2(data, 3.0, 300)
    data.batch[-1] = 0
    with torch.no_grad():
        data.cell[:, 1] = data.cell[:, 0]
    with pytest.raises(ValueError, match="nonsingular finite-volume"):
        radius.radius_graph_pbc_v2(data, 3.0, 300)
