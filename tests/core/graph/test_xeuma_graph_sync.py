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
    assert reads == [[True, True, True, True, periodic]]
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
