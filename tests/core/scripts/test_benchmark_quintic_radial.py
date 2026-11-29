"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from ase.build import bulk
from ase.io import write

from fairchem.core.scripts.benchmark_quintic_radial import (
    _checked_route,
    _inputs,
    _parity,
    main,
)
from tests.core.regression_suite import tiny_model


def test_explicit_and_fused_evidence_cannot_be_interchanged():
    stats = {"table_lookups": 3, "fused_lookups": 0, "table_bytes": 4096, "pairs": 1}
    assert _checked_route("table", {}, stats, 3) == stats
    with pytest.raises(RuntimeError):
        _checked_route("fused", {}, stats, 1)
    with pytest.raises(RuntimeError):
        _checked_route("table", stats, stats, 1)
    with pytest.raises(RuntimeError):
        _checked_route("off", {}, stats, 1)


def test_benchmark_reports_tolerance_excess_and_rejects_nonfinite():
    expected = {"energy": np.asarray(1.0)}
    assert not _parity(expected, {"energy": np.asarray(1.01)}, {"energy": 0.001})[
        "passed"
    ]
    with pytest.raises(FloatingPointError):
        _parity(expected, {"energy": np.asarray(float("nan"))}, {"energy": 1})
    with pytest.raises(SystemExit):
        main(["--checkpoint", "unused", "--energy-atol", "nan"])


def test_md_and_validation_cells(tmp_path):
    path = tmp_path / "md.traj"
    slab = bulk("Cu", cubic=True)
    slab.pbc = [True, True, False]
    write(path, slab)
    args = SimpleNamespace(
        structure=path, validation_structure=None, stress=True, seed=1, temperature=300
    )
    _, small, source, _ = _inputs(args)
    assert source == "MD initial coordinates"
    np.testing.assert_equal(small.pbc, slab.pbc)
    write(path, slab.repeat((3, 3, 1)))
    with pytest.raises(ValueError, match="Provide --validation-structure"):
        _inputs(args)
    validation_path = tmp_path / "small.traj"
    write(validation_path, slab)
    args.validation_structure = validation_path
    assert len(_inputs(args)[1]) == len(slab)
    slab.set_cell([4, 4, 0])
    write(path, slab)
    with pytest.raises(ValueError, match="nonzero MD cell volume"):
        _inputs(args)


@pytest.mark.parametrize("baseline", ["general", "umas_fast_portable"])
def test_quintic_cpu_benchmark_through_cli(tmp_path, monkeypatch, baseline):
    # The portable conversion needs lmax=mmax=2; use tiny random MoLE weights.
    config = tiny_model._model_config()
    config["backbone"].update(lmax=2, mmax=2, num_experts=2, cutoff=3.0)
    monkeypatch.setattr(tiny_model, "_model_config", lambda: config)
    checkpoint = tiny_model.write_tiny_checkpoint(tmp_path / "tiny.pt")
    structure = tmp_path / "structure.traj"
    atoms = bulk("MgO", "rocksalt", a=4.22) if baseline == "general" else bulk("Si")
    atoms.positions[0] += [0.03, 0.04, -0.02]
    write(structure, atoms)
    output = tmp_path / "report.json"
    main(
        [
            "--checkpoint",
            str(checkpoint),
            "--device",
            "cpu",
            "--structure",
            str(structure),
            "--modes",
            "off",
            "table",
            "--steps",
            "2",
            "--warmup",
            "1",
            "--intervals",
            "128",
            "--stress",
            "--output",
            str(output),
            *(["--baseline-backend", baseline] if baseline != "general" else []),
        ]
    )
    result = json.loads(output.read_text())
    assert result["passed"]
    for phase in ("md", "validation"):
        assert result["modes"]["off"][phase]["execution_backend"] == baseline
        assert result["modes"]["off"][phase]["route"]["table_lookups"] == 0
        assert (
            result["modes"]["table"][phase]["execution_backend"] == "umas_fast_portable"
        )
    assert result["inputs"]["validation_source"] == "MD initial coordinates"
    assert (
        len({r["pid"] for mode in result["modes"].values() for r in mode.values()}) == 4
    )
    md = result["modes"]["table"]["md"]
    assert md["force_evaluations"] >= 4
    assert md["max_displacement_angstrom"] > 0
    assert md["allocator_windows"]["steady"]["after"] is None
    assert md["route"]["table_bytes"] > 0
    assert md["route"]["table_lookups"] > md["warm_route"]["table_lookups"]
    assert md["kernel_launches"]["steady"] == {"forward": 0, "vjp": 0}
    parity = result["comparisons"]["table"]
    assert parity["md"]["passed"]
    assert parity["validation"]["passed"]
    assert parity["md"]["properties"]["stress"]["shape"] == [3, 3]
    assert parity["validation"]["properties"]["hessian"]["shape"] == [6, 6]
