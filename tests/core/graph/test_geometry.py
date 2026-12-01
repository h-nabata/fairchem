"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from ase.geometry.geometry import general_find_mic

from fairchem.core.datasets.atomic_data import AtomicData
from fairchem.core.datasets.collaters.simple_collater import data_list_collater
from fairchem.core.graph.geometry import (
    compute_minkowski_op,
    minimum_image_displacement,
    wrap_positions,
    wrap_positions_torch,
)

_ORTHO_CELL = torch.diag(
    torch.tensor([10.0, 12.0, 8.0], dtype=torch.float64)
).unsqueeze(0)
_TRICLINIC_CELL = torch.tensor(
    [[[10.0, 0.0, 0.0], [3.0, 9.0, 0.0], [0.0, 0.0, 8.0]]], dtype=torch.float64
)
_SKEWED_CELL = torch.tensor(
    [[[6.0, 0.0, 0.0], [5.5, 3.0, 0.0], [2.0, 1.0, 7.0]]], dtype=torch.float64
)


def _assert_matches_general_find_mic(
    dr: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    batch: torch.Tensor,
    minkowski_op: torch.Tensor | None = None,
    atol: float = 1e-10,
) -> None:
    result = minimum_image_displacement(dr, cell, pbc, batch, minkowski_op=minkowski_op)
    pbc_per_atom = pbc[batch]
    cell_per_atom = cell[batch]

    for i in range(dr.shape[0]):
        expected, _ = general_find_mic(
            dr[i].numpy()[None],
            cell_per_atom[i].numpy(),
            pbc=pbc_per_atom[i].numpy(),
        )
        np.testing.assert_allclose(
            result[i].numpy(),
            expected[0],
            atol=atol,
            err_msg=f"atom {i}: got {result[i].numpy()}, expected {expected[0]}",
        )


# ── Correctness against ASE general_find_mic ──


@pytest.mark.parametrize(
    "cell, pbc, dr",
    [
        pytest.param(
            _ORTHO_CELL,
            torch.tensor([[True, False, True]]),
            torch.tensor([[6.0, 7.0, 5.0], [-7.0, 3.0, 0.0]], dtype=torch.float64),
            id="orthorhombic-partial-pbc",
        ),
        pytest.param(
            _SKEWED_CELL,
            torch.tensor([[True, True, True]]),
            torch.tensor(
                (torch.manual_seed(42), torch.randn(5, 3, dtype=torch.float64) * 5)[1]
            ),
            id="highly-skewed-triclinic",
        ),
    ],
)
def test_minimum_image_matches_general_find_mic(cell, pbc, dr):
    batch = torch.zeros(dr.shape[0], dtype=torch.long)
    _assert_matches_general_find_mic(dr, cell, pbc, batch)


@pytest.mark.parametrize("cell", [_ORTHO_CELL, _SKEWED_CELL])
@pytest.mark.parametrize("per_atom_flags", [False, True])
def test_shared_cell_wraps_all_vectors_without_explicit_batch(cell, per_atom_flags):
    dr = torch.tensor(
        [[12.2, 0.1, 1.0], [18.0, 7.7, -3.5], [-13.1, 0.5, 27.0]], dtype=cell.dtype
    )
    flags = torch.tensor([[True, True, False]])
    pbc = torch.cat((flags, ~flags, flags)) if per_atom_flags else flags
    expected = torch.cat(
        [
            minimum_image_displacement(
                vector[None], cell, flag[None], torch.zeros(1, dtype=torch.long)
            )
            for vector, flag in zip(dr, pbc.expand(len(dr), -1), strict=True)
        ]
    )
    torch.testing.assert_close(minimum_image_displacement(dr, cell, pbc), expected)


@pytest.mark.parametrize("pbc", [[True, False, False], [True, True, False]])
def test_minimum_image_ignores_large_common_nonperiodic_norm(pbc):
    cell = torch.tensor([[[1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 9.0]]])
    dr = torch.tensor([[0.2, 0.2, 10000.0]])
    torch.testing.assert_close(
        minimum_image_displacement(dr, cell, torch.tensor(pbc)), dr
    )


def test_minimum_image_promotes_displacements_with_higher_precision_cell():
    dr = torch.tensor([[12.0, 0.0, 0.0], [23.0, 0.0, 0.0]], dtype=torch.float32)
    expected = torch.tensor([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=torch.float64)
    torch.testing.assert_close(
        minimum_image_displacement(dr, _ORTHO_CELL, torch.tensor([True, False, False])),
        expected,
    )


@pytest.mark.parametrize("complete", [False, True])
def test_wrapping_narrow_skew_cell_with_another_incomplete_cell(complete):
    cells = torch.tensor(
        [
            [[1.0, 0.0, 0.0], [1.0, 1e-4, 0.0], [0.0, 0.0, 2.0 if complete else 0.0]],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
        ]
    )
    pos = torch.tensor([[3.0, 0.00015, 0.4], [0.1, 3.0, 2.0]], requires_grad=True)
    pbc = torch.tensor([[True, True, complete], [True, True, False]])
    wrapped = wrap_positions_torch(pos, cells, pbc)
    expected = torch.tensor([[1.0, 0.00005, 0.4], [0.1, 0.0, 2.0]])
    torch.testing.assert_close(wrapped, expected)
    torch.testing.assert_close(
        torch.autograd.grad(wrapped.sum(), pos)[0], torch.ones_like(pos)
    )


# ── Precomputed minkowski_op ──


def test_precomputed_op_matches_on_the_fly():
    batch = torch.zeros(4, dtype=torch.long)
    pbc = torch.tensor([[True, True, True]])
    torch.manual_seed(7)
    dr = torch.randn(4, 3, dtype=torch.float64) * 3

    result_fly = minimum_image_displacement(dr, _TRICLINIC_CELL, pbc, batch)
    op = compute_minkowski_op(_TRICLINIC_CELL, pbc)
    result_pre = minimum_image_displacement(
        dr, _TRICLINIC_CELL, pbc, batch, minkowski_op=op
    )

    torch.testing.assert_close(result_pre, result_fly)


def test_precomputed_op_matches_general_find_mic():
    batch = torch.zeros(3, dtype=torch.long)
    pbc = torch.tensor([[True, True, True]])
    torch.manual_seed(99)
    dr = torch.randn(3, 3, dtype=torch.float64) * 4
    op = compute_minkowski_op(_SKEWED_CELL, pbc)

    _assert_matches_general_find_mic(dr, _SKEWED_CELL, pbc, batch, minkowski_op=op)


def test_fp64_minimum_image_preserves_tiny_shear_for_large_displacements():
    cell = torch.tensor(
        [[[1.0, 0.0, 0.0], [5e-11, 1.0, 0.0], [0.0, 0.0, 1.0]]],
        dtype=torch.float64,
    )
    dr = torch.tensor([[0.25, 1_000_000.25, 0.2]], dtype=torch.float64)
    pbc = torch.ones((1, 3), dtype=torch.bool)
    batch = torch.zeros(1, dtype=torch.long)
    _assert_matches_general_find_mic(dr, cell, pbc, batch, atol=1e-10)


# ── Multi-system batch ──


def test_mixed_cells_in_batch():
    cell = torch.cat([_ORTHO_CELL, _TRICLINIC_CELL], dim=0)
    pbc = torch.tensor([[True, True, True], [True, True, True]])
    batch = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    dr = torch.tensor(
        [[6.0, 0.0, 0.0], [0.5, 0.5, 0.5], [3.0, 2.0, 1.0], [1.0, -1.0, 0.0]],
        dtype=torch.float64,
    )
    _assert_matches_general_find_mic(dr, cell, pbc, batch)


# ── Collation ──


def _make_sample(n_atoms, cell, pbc):
    return AtomicData.from_dict(
        {
            "pos": torch.randn(n_atoms, 3),
            "atomic_numbers": torch.ones(n_atoms, dtype=torch.long),
            "cell": cell.view(1, 3, 3),
            "pbc": pbc.view(1, 3),
            "natoms": torch.tensor([n_atoms]),
            "edge_index": torch.empty((2, 0), dtype=torch.long),
            "cell_offsets": torch.empty((0, 3)),
            "nedges": torch.tensor([0]),
            "charge": torch.tensor([0]),
            "spin": torch.tensor([0]),
            "fixed": torch.zeros(n_atoms, dtype=torch.long),
            "tags": torch.zeros(n_atoms, dtype=torch.long),
            "sid": ["s"],
            "dataset": "test",
            "minkowski_op": compute_minkowski_op(cell.view(1, 3, 3), pbc.view(1, 3)),
        }
    )


def test_collated_batch_matches_general_find_mic():
    pbc = torch.tensor([True, True, True])
    d1 = _make_sample(3, _TRICLINIC_CELL.squeeze(0), pbc)
    d2 = _make_sample(
        2, torch.diag(torch.tensor([12.0, 12.0, 12.0], dtype=torch.float64)), pbc
    )
    batch = data_list_collater([d1, d2], otf_graph=True)

    dr = torch.tensor(
        [
            [8.0, 1.0, 0.0],
            [0.5, 0.5, 0.5],
            [-5.0, 6.0, 4.5],
            [7.0, 0.0, 0.0],
            [0.0, -3.0, 3.0],
        ],
        dtype=torch.float64,
    )
    _assert_matches_general_find_mic(
        dr,
        batch.cell.double(),
        batch.pbc,
        batch.batch,
        minkowski_op=batch.minkowski_op.double(),
    )


@pytest.mark.parametrize("rotated", [False, True])
def test_large_fp32_periodic_displacements_match_wide_input(rotated):
    # Rotate the wire onto y to also exercise a non-diagonal basis.
    basis = torch.diag(torch.tensor([3.0, 6.0, 7.0]))
    pos = torch.tensor([[1e8, 0.25, 1.0], [0.25, 1.0, 2.0]])
    if rotated:
        basis = basis.roll(1, dims=-1)
        pos = pos.roll(1, dims=-1)
    pos.requires_grad_()
    basis.requires_grad_()
    flags = torch.tensor([[True, False, False]])
    for op in (
        lambda x, c: wrap_positions(x, c, flags[0]),
        lambda x, c: wrap_positions_torch(
            x, c.expand(len(x), -1, -1), flags.expand(len(x), -1)
        ),
        lambda x, c: minimum_image_displacement(x, c, flags),
    ):
        got = op(pos, basis)
        ref = op(pos.double(), basis.double())
        torch.testing.assert_close(got, ref.float())
        got_grads = torch.autograd.grad(got.square().sum(), (pos, basis))
        ref_grads = torch.autograd.grad(ref.square().sum(), (pos, basis))
        for actual, expected in zip(got_grads, ref_grads, strict=True):
            torch.testing.assert_close(actual, expected)


def test_wide_image_device_uses_the_specific_xpu_capability(monkeypatch):
    from types import SimpleNamespace

    from fairchem.core.graph.geometry import wide_image_device

    def properties(index):
        if index == 3:
            raise RuntimeError("device properties unavailable")
        if index == 2:
            return SimpleNamespace()
        return SimpleNamespace(has_fp64=index == 1)

    monkeypatch.setattr(torch.xpu, "get_device_properties", properties)
    cpu = torch.device("cpu")
    assert wide_image_device(torch.device("xpu:0")) == cpu
    assert wide_image_device(torch.device("xpu:1")) == torch.device("xpu:1")
    assert wide_image_device(torch.device("xpu:2")) == cpu
    assert wide_image_device(torch.device("xpu:3")) == cpu
    assert wide_image_device(cpu) == cpu
    assert wide_image_device(torch.device("cuda:2")) == torch.device("cuda:2")
    assert wide_image_device(torch.device("mps")) == cpu
    monkeypatch.setattr(torch.xpu, "current_device", lambda: 1)
    assert wide_image_device(torch.device("xpu")) == torch.device("xpu:1")

    # Compile one caller for different ordinals with opposite capabilities.
    # The result must remain specific to the device even on a CPU-only host.
    def dispatch(value, index):
        target = wide_image_device(torch.device("xpu", index))
        return value + (2 if target.type == "xpu" else 1)

    compiled = torch.compile(dispatch, backend="eager", fullgraph=True, dynamic=False)
    for index, expected in ((0, 1), (1, 2), (0, 1)):
        assert compiled(torch.tensor(0), index).item() == expected
    monkeypatch.delattr(torch.xpu, "get_device_properties")
    assert wide_image_device(torch.device("xpu:1")) == cpu


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires an Intel XPU")
def test_native_xpu_wide_image_device_and_compiled_precision():
    from fairchem.core.graph.geometry import wide_image_device

    device = torch.device("xpu", torch.xpu.current_device())
    if not getattr(torch.xpu.get_device_properties(device), "has_fp64", False):
        pytest.skip("requires native FP64")
    assert wide_image_device(device) == device

    def residual(value):
        return (value.to(wide_image_device(value.device), torch.float64) - 1).to(
            value.device
        )

    value = torch.tensor(1 + 2.0**-40, device=device, dtype=torch.float64)
    compiled = torch.compile(residual, backend="eager", fullgraph=True)
    assert compiled(value).item() == 2.0**-40
