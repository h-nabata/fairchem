"""C02 line search against an exact, independent harmonic potential."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.constraints import FixAtoms
from xeuma import XeUMACalculator
from xeuma.search import armijo_step

from fairchem.core.calculate import pretrained_mlip


class _Harmonic:
    supports_requested_properties = True

    def __init__(self):
        self.dataset_to_tasks = {
            "omol": [SimpleNamespace(property=p) for p in ("energy", "forces")]
        }
        self.inference_settings = SimpleNamespace(nitro=False)
        self.calls = []
        self.invalid = None
        backbone = SimpleNamespace(
            blocks=(), regress_config=SimpleNamespace(direct_forces=False)
        )
        self.model = SimpleNamespace(module=SimpleNamespace(backbone=backbone))

    def validate_atoms_data(self, atoms, task_name):
        assert task_name == "omol"
        atoms.info.update(charge=0, spin=1)
        atoms.info["history"].append(2)

    def predict(self, batch, *, requested_properties):
        assert requested_properties == ("energy", "forces")
        assert (batch.spin == 1).all()
        self.calls.append(batch.num_graphs)
        energies = batch.pos.new_zeros(batch.num_graphs).index_add(
            0, batch.batch, 0.5 * batch.pos.square().sum(-1)
        )
        forces = -batch.pos
        if batch.num_graphs > 1:
            if self.invalid == "nan":
                forces[-1, 2] = torch.nan
            if self.invalid == "shape":
                energies = energies[:-1]
        return {"energy": energies[:, None], "forces": forces}


@pytest.fixture()
def system(monkeypatch):
    predictor = _Harmonic()
    monkeypatch.setattr(
        pretrained_mlip, "get_predict_unit", lambda *args, **kwargs: predictor
    )
    calc = XeUMACalculator(device="cpu")
    atoms = Atoms("H2", positions=[[1, 0, 0], [0, 2, 0]], info={"history": [1]})
    return calc, atoms


def test_largest_armijo_step_uses_one_batch_and_preserves_ase_input(system):
    calc, atoms = system
    atoms.calc = calc
    initial = atoms.get_positions()
    direction = atoms.get_forces()
    step = armijo_step(calc, atoms, direction, alphas=(3, 0.25, 2, 1.5))
    assert calc.predictor.calls == [1, 4]
    assert step.accepted
    assert step.alpha == 1.5
    assert step.candidate_energies == (10.0, 1.40625, 2.5, 0.625)
    assert step.energy == 0.625
    np.testing.assert_array_equal(step.atoms.positions, -0.5 * initial)
    np.testing.assert_array_equal(step.forces, 0.5 * initial)
    assert step.atoms.calc is None
    step.atoms.info["history"].append(3)
    assert atoms.info == {"history": [1]}
    np.testing.assert_array_equal(atoms.positions, initial)
    assert atoms.get_potential_energy() == 2.5
    assert calc.predictor.calls == [1, 4]


def test_sufficient_decrease_can_reject_lower_energy(system):
    calc, atoms = system
    step = armijo_step(calc, atoms, -atoms.positions, alphas=(1.5, 2.0), c1=0.5)
    assert not step.accepted
    assert step.alpha == 0
    assert step.energy == 2.5
    np.testing.assert_array_equal(step.forces, -atoms.positions)
    np.testing.assert_array_equal(step.atoms.positions, atoms.positions)
    assert step.atoms is not atoms


@pytest.mark.parametrize("alphas", [(), (0,), (-1,), (np.nan,), (np.inf,)])
def test_invalid_alphas_fail_before_prediction(system, alphas):
    calc, atoms = system
    with pytest.raises(ValueError, match="alphas"):
        armijo_step(calc, atoms, -atoms.positions, alphas=alphas)
    assert not calc.predictor.calls


def test_reject_invalid_inputs_and_constraints(system):
    calc, atoms = system
    with pytest.raises(ValueError, match="c1"):
        armijo_step(calc, atoms, -atoms.positions, c1=1)
    with pytest.raises(ValueError, match="direction"):
        armijo_step(calc, atoms, np.zeros(3))
    with pytest.raises(ValueError, match="direction"):
        armijo_step(calc, atoms, np.full((2, 3), np.nan))
    atoms.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="unconstrained"):
        armijo_step(calc, atoms, -atoms.positions)
    assert not calc.predictor.calls


def test_non_descent_direction_and_incompatible_models_skip_trials(system):
    calc, atoms = system
    with pytest.raises(ValueError, match="descent"):
        armijo_step(calc, atoms, atoms.positions)
    backbone = calc.predictor.model.module.backbone
    backbone._mole_batch_size_dependent = True
    with pytest.raises(ValueError, match="Batch-dependent"):
        armijo_step(calc, atoms, -atoms.positions)
    backbone._mole_batch_size_dependent = False
    backbone.regress_config.direct_forces = True
    with pytest.raises(ValueError, match="energy-derived"):
        armijo_step(calc, atoms, -atoms.positions)
    assert calc.predictor.calls == [1]


@pytest.mark.parametrize("kind,match", [("nan", "finite"), ("shape", "shapes")])
def test_invalid_trial_output_does_not_change_input(system, kind, match):
    calc, atoms = system
    initial = atoms.get_positions()
    calc.predictor.invalid = kind
    with pytest.raises(ValueError, match=match):
        armijo_step(calc, atoms, -initial)
    np.testing.assert_array_equal(atoms.positions, initial)
