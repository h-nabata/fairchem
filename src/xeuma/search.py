"""Experimental C02 batched line search for unconstrained ASE geometries."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from fairchem.core.calculate.ase_calculator import _owned_prediction_array
from fairchem.core.datasets.atomic_data import atomicdata_list_to_batch
from fairchem.core.models.uma.nn.wigner_topology import wigner_prediction

if TYPE_CHECKING:
    from ase import Atoms

    from xeuma import XeUMACalculator


@dataclass(frozen=True)
class ArmijoStep:
    """The selected geometry and its E/F, plus trial energies in input order."""

    atoms: Atoms
    alpha: float
    energy: float
    forces: np.ndarray
    candidate_energies: tuple[float, ...]

    @property
    def accepted(self) -> bool:
        return self.alpha > 0


def _evaluate_batch(calc, atoms, positions):
    frames = []
    for pos in positions:
        frame = atoms.copy()
        frame.info = deepcopy(atoms.info)
        frame.set_positions(pos)
        calc.predictor.validate_atoms_data(frame, calc.task_name)
        frames.append(calc.a2g(frame))
    batch = atomicdata_list_to_batch(frames)
    with wigner_prediction(calc._mode, calc.fma) as state:
        values = calc.predictor.predict(
            batch, requested_properties=("energy", "forces")
        )
    calc.last_validation = {"checks": state.checks, "hits": state.hits}
    energies = _owned_prediction_array(values["energy"], "energy")
    forces = _owned_prediction_array(values["forces"], "forces")
    k = len(frames)
    if energies.shape not in {(k,), (k, 1)} or forces.shape != (k * len(atoms), 3):
        raise ValueError("Unexpected shapes for batched energies or forces")
    return energies.reshape(k).astype(np.float64), forces.reshape(k, len(atoms), 3)


def armijo_step(
    calc: XeUMACalculator,
    atoms: Atoms,
    direction: np.ndarray,
    *,
    alphas=(0.25, 0.5, 1.0, 1.5, 2.0),
    c1: float = 1e-4,
) -> ArmijoStep:
    """Try one batched Armijo backtracking step without editing the input.

    Supply an (N, 3) descent displacement in Å. The initial E/F can come
    from the calculator cache. All candidate E/F are computed in one batch.
    Select the largest positive scale satisfying sufficient decrease.
    If none passes, return alpha=0 and an unchanged copy. Returned atoms
    have no calculator attached. The caller manages the optimizer history.
    """
    if atoms.constraints:
        raise ValueError("Armijo search requires unconstrained atoms")
    if not len(atoms) or not np.isfinite(atoms.positions).all():
        raise ValueError("Expected nonempty atoms with finite positions")
    if not 0 < c1 < 1:
        raise ValueError("c1 must be between zero and one")
    scales = np.asarray(alphas)
    if (
        scales.ndim != 1
        or not scales.size
        or scales.dtype.kind not in "iuf"
        or not np.isfinite(scales).all()
        or (scales <= 0).any()
    ):
        raise ValueError("alphas must be a nonempty list of finite positive scales")
    delta = np.asarray(direction)
    if (
        delta.shape != atoms.positions.shape
        or delta.dtype.kind not in "iuf"
        or not np.isfinite(delta).all()
    ):
        raise ValueError("direction must be finite with shape (N, 3)")
    with np.errstate(over="raise", invalid="raise"):
        scales = scales.astype(np.float64, copy=False)
        delta = delta.astype(np.float64, copy=False)
        positions = atoms.positions + scales[:, None, None] * delta
    result = atoms.copy()
    result.info = deepcopy(atoms.info)
    forces = calc.get_forces(result)
    energy = calc.get_potential_energy(result)
    slope = -float(np.sum(forces * delta, dtype=np.float64))
    if not np.isfinite(slope) or slope >= 0:
        raise ValueError("Expected a finite descent direction")
    backbone = calc.predictor.model.module.backbone
    if getattr(backbone, "_mole_batch_size_dependent", False) and scales.size > 1:
        raise ValueError(
            "Batch-dependent MoLE weights cannot compare independent trials"
        )
    if backbone.regress_config.direct_forces:
        raise ValueError("Armijo search requires energy-derived forces")
    trial_e, trial_f = _evaluate_batch(calc, result, positions)
    candidates = tuple(trial_e.tolist())
    # Require strict improvement even if the Armijo bound rounds back to E.
    valid = (trial_e < energy) & (trial_e - energy <= c1 * scales * slope)
    if not valid.any():
        return ArmijoStep(result, 0.0, energy, forces, candidates)
    i = np.argmax(np.where(valid, scales, 0.0))
    result.set_positions(positions[i])
    return ArmijoStep(
        result, float(scales[i]), candidates[i], trial_f[i].copy(), candidates
    )
