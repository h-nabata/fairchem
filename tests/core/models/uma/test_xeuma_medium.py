"""Check CPU FP32 auto tiling against general UMA on systems with 32 to 216 atoms."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from ase.build import bulk, molecule
from xeuma import XeUMACalculator

from fairchem.core.models.uma.escn_md_block import Edgewise
from tests.core.models.uma.uma_nitro.nitro_test_utils import random_checkpoint


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    # Exercise the real loader, MoLE merge and two propagation steps offline.
    path = tmp_path_factory.mktemp("xeuma") / "medium.pt"
    with torch.random.fork_rng(devices=[]):
        model = random_checkpoint(
            num_layers=2,
            num_experts=2,
            sphere_channels=8,
            hidden_channels=16,
            edge_channels=8,
            otf_graph=True,
            always_use_pbc=False,
        )
        torch.save(model, path)
    return path


@pytest.mark.parametrize("size", [32, 60, 144, 216])
def test_medium_fp32_auto_matches_general(checkpoint, size, monkeypatch):
    if size == 60:
        atoms = molecule("C60")
    elif size == 144:
        # Mixed species and coordination numbers, including exposed surfaces.
        water = molecule("H2O")
        water.set_cell([3.1, 3.1, 3.1])
        atoms = water.repeat((4, 4, 3))
    else:
        atoms = bulk("Si", cubic=True).repeat((2, 2, 1) if size == 32 else (3, 3, 3))
    assert len(atoms) == size
    atoms.rattle(stdev=0.025, seed=123)
    atoms.info.update(charge=0, spin=1)
    task = "omat" if atoms.pbc.all() else "omol"
    tolerances = {"energy": size * 1e-5, "forces": 1e-4}
    if task == "omat":
        tolerances["stress"] = 1e-5

    chunks = []
    original = Edgewise.forward_chunk

    def record(self, x_full, x_original_shape, x_edge, edge_index, *args, **kwargs):
        chunks.append(edge_index.shape[1])
        return original(
            self, x_full, x_original_shape, x_edge, edge_index, *args, **kwargs
        )

    monkeypatch.setattr(Edgewise, "forward_chunk", record)

    def evaluate(backend):
        chunks.clear()
        calc = XeUMACalculator(
            checkpoint, task_name=task, device="cpu", backend=backend
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7104)
            calc.calculate(atoms, properties=list(tolerances))
        return calc.results, chunks.copy()

    reference, dense = evaluate("general")
    actual, tiled = evaluate("auto")
    edges = dense[0]
    assert dense == [edges, edges]
    assert (edges <= 2048) == (size == 32)
    assert tiled == [min(2048, edges - i) for i in range(0, edges, 2048)] * 2
    assert np.abs(reference["forces"]).max() > tolerances["forces"]
    for name, limit in tolerances.items():
        assert np.isfinite(reference[name]).all()
        np.testing.assert_allclose(
            actual[name], reference[name], atol=limit, rtol=0, equal_nan=False
        )
