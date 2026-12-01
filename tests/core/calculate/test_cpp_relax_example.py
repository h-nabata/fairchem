"""Exercise the CPP relaxation example without downloading model weights."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import molecule
from ase.calculators.calculator import Calculator, all_changes
from ase.io import write

from benchmarks.omol.cpp_relax import main, molecular_terms, relax, validate


class HarmonicCalculator(Calculator):
    implemented_properties = ("energy", "forces")

    def __init__(self, target):
        super().__init__()
        self.target = target
        self.call_seconds = []
        self.calls = []

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        displacement = atoms.positions - self.target
        self.results = {
            "energy": float(np.square(displacement).sum() / 2),
            "forces": -displacement,
        }
        self.calls.append(atoms.positions.copy())
        self.call_seconds.append(0.0)


def test_ethane_bonded_graph():
    bonds, angles, torsions = molecular_terms(molecule("C2H6"))
    assert (len(bonds), len(angles), len(torsions)) == (7, 12, 9)


@pytest.mark.parametrize("optimizer", ["lbfgs", "ase-ff"])
def test_timed_relaxation_includes_initial_force_and_metric(tmp_path, optimizer):
    initial = molecule("CH4")
    reference = initial.positions.copy()
    initial.positions[1] *= 1.12
    positions = initial.positions.copy()
    calc = HarmonicCalculator(reference)
    final, result = relax(initial, calc, "cpu", tmp_path, optimizer, 0.004, 200)
    np.testing.assert_equal(initial.positions, positions)
    np.testing.assert_equal(calc.calls[0], calc.calls[1])
    assert result["initial_calculator_calls"] == 1
    assert result["calculator_calls"] == result["nsteps"] + 1 == len(calc.calls) - 1
    assert result["converged"]
    assert result["final_fmax_eV_A"] < 0.004
    assert final.get_potential_energy() == result["final_energy_eV"]
    if optimizer == "ase-ff":
        metric = result["metric"]
        assert (metric["bonds"], metric["angles"], metric["torsions"]) == (4, 6, 0)
        assert 0 < metric["setup_s"] <= result["relaxation_s"]
    else:
        assert result["metric"] is None


def test_output_directory_is_exclusive(tmp_path):
    xyz = tmp_path / "input.xyz"
    write(xyz, molecule("CH4"))
    weight = tmp_path / "checkpoint.pt"
    weight.touch()
    directory = tmp_path / "existing"
    directory.mkdir()
    sentinel = directory / "relax.log"
    sentinel.write_text("keep")
    with pytest.raises(FileExistsError):
        main(
            [
                "--xyz",
                str(xyz),
                "--model",
                str(weight),
                "--output",
                str(directory),
                "--optimizer",
                "ase-ff",
            ]
        )
    assert sentinel.read_text() == "keep"


def test_unsupported_metric_inputs():
    periodic = molecule("CH4")
    periodic.pbc = True
    with pytest.raises(ValueError, match="nonperiodic"):
        validate(periodic, 0.03, 1)
    with pytest.raises(ValueError, match="hydrocarbon"):
        validate(molecule("H2O"), 0.03, 1)
    with pytest.raises(ValueError, match="positive"):
        validate(molecule("CH4"), np.nan, 1)


@pytest.mark.parametrize("kind", ["cuda", "xpu"])
def test_accelerator_selection_and_timing_sync(kind, monkeypatch):
    from unittest.mock import Mock

    import torch

    from benchmarks.omol.cpp_relax import benchmark_device, synchronize

    backend = torch.get_device_module(kind)
    monkeypatch.setattr(backend, "is_available", lambda: True)
    monkeypatch.setattr(backend, "device_count", lambda: 2)
    synchronize_device = Mock()
    monkeypatch.setattr(backend, "synchronize", synchronize_device)
    assert benchmark_device(kind) == f"{kind}:0"
    explicit = benchmark_device(f"{kind}:1")
    assert explicit == f"{kind}:1"
    synchronize(explicit)
    synchronize_device.assert_called_once_with(explicit)
    with pytest.raises(ValueError):
        benchmark_device(f"{kind}:2")
    with pytest.raises(ValueError):
        benchmark_device(f"{kind}:256")
    monkeypatch.setattr(backend, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        benchmark_device(kind)


@pytest.mark.parametrize(
    ("key", "wrong"), [("charge", 1), ("spin", 3), ("spin_multiplicity", 3)]
)
def test_explicit_extxyz_metadata_rejected_before_model_loading(tmp_path, key, wrong):
    atoms = molecule("CH4")
    atoms.info[key] = wrong
    path = tmp_path / "input.xyz"
    write(path, atoms, format="extxyz")
    with pytest.raises(ValueError, match=key):
        main(
            [
                "--xyz",
                str(path),
                "--model",
                "unused.pt",
                "--optimizer",
                "ase-ff",
                "--output",
                str(tmp_path / "out"),
            ]
        )


def test_linear_acetylene_metric(tmp_path):
    from ase import Atoms

    # Stretch the central triple bond into the geometry-only bond window.
    atoms = Atoms(
        "HCCH", positions=[[0, 0, 0], [0, 0, 1.06], [0, 0, 2.31], [0, 0, 3.37]]
    )
    target = atoms.positions.copy()
    atoms.positions[-1, 2] += 0.08
    bonds, angles, torsions = molecular_terms(atoms)
    assert (len(bonds), len(angles), len(torsions)) == (3, 0, 0)
    _, result = relax(
        atoms, HarmonicCalculator(target), "cpu", tmp_path, "ase-ff", 0.01, 100
    )
    assert result["converged"]
    assert result["metric"]["nnz"] > 0
    assert np.isfinite(result["final_fmax_eV_A"])


def test_stock_optimizer_accepts_neutral_mixed_elements(tmp_path):
    atoms = molecule("H2O")
    target = atoms.positions.copy()
    atoms.positions[1, 0] += 0.05
    validate(atoms, 0.01, 100, "lbfgs")
    _, result = relax(
        atoms, HarmonicCalculator(target), "cpu", tmp_path, "lbfgs", 0.01, 100
    )
    assert result["converged"]
    with pytest.raises(ValueError, match="hydrocarbon"):
        validate(atoms, 0.01, 100, "ase-ff")
    atoms.info["charge"] = -1
    with pytest.raises(ValueError, match="charge"):
        validate(atoms, 0.01, 100, "lbfgs")
