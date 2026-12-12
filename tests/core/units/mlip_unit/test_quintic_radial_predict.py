"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

Conservative prediction through the public API with a tabulated radial MLP.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from ase import Atoms

from fairchem.core.units.mlip_unit.api.inference import InferenceSettings
from fairchem.core.units.mlip_unit.predict import MLIPPredictUnit
from tests.core.models.uma.uma_nitro.nitro_test_utils import batch, random_checkpoint


def _predictor(checkpoint, device, mode):
    return MLIPPredictUnit(
        str(checkpoint),
        device=device,
        inference_settings=InferenceSettings(
            execution_mode="umas_fast_portable",
            merge_mole=True,
            activation_checkpointing=False,
            tf32=False,
            quintic_radial_mode=mode,
            quintic_radial_intervals=1024,
            hessian_chunk_size=3,
        ),
    )


@pytest.mark.parametrize(
    "device,mode", [("cpu", "table"), ("xpu", "table"), ("xpu", "fused")]
)
def test_periodic_predictions_match_direct_radial_mlp(tmp_path, device, mode):
    if device == "xpu" and not torch.xpu.is_available():
        pytest.skip("Requires a real Intel XPU")
    checkpoint = tmp_path / "small_uma.pt"
    torch.save(
        random_checkpoint(
            num_layers=2,
            sphere_channels=8,
            hidden_channels=16,
            edge_channels=8,
            num_distance_basis=8,
            lmax=2,
            mmax=2,
            cutoff=2.6,
        ),
        checkpoint,
    )
    # H and C interact across the x boundary; all three atom types contribute
    # to directed pairs. Skew lattice vectors exercise stress shear entries.
    atoms = Atoms(
        "HCO",
        positions=[[0.2, 0.1, 0.3], [3.44, 0.55, 0.48], [1.15, 1.05, 0.85]],
        cell=[[3.8, 0, 0], [0.4, 4.8, 0], [0.35, 0.2, 5.1]],
        pbc=True,
    )
    direction = torch.tensor([[0.4, -0.2, 0.1], [-0.1, 0.3, 0.2], [0.2, -0.3, 0.15]])

    def evaluate(predictor, properties, displacement=0.0, shear=0.0):
        structure = atoms.copy()
        if shear:
            deformation = np.eye(3)
            deformation[0, 1] = deformation[1, 0] = shear / 2
            structure.set_cell(atoms.cell @ deformation, scale_atoms=True)
        data = batch((structure, "omat"))
        data.pos += displacement * direction
        data["hessian_vector"] = direction
        return predictor.predict(data, requested_properties=properties)

    tolerances = {
        "energy": 2e-6,
        "forces": 3e-6,
        "stress": 3e-7,
        "hessian": 2e-5,
        "hessian_vector_product": 2e-5,
    }
    properties = tuple(tolerances)
    reference = evaluate(_predictor(checkpoint, device, "off"), properties)
    candidate = _predictor(checkpoint, device, mode)
    result = evaluate(candidate, properties)
    radial = candidate.model.module.backbone._unified_radial_mlp
    stats = radial.quintic_radial_stats()
    assert stats[f"{mode}_lookups"] > 0
    assert stats["pairs"] > 1
    assert stats["table_bytes"] > 0
    for name, atol in tolerances.items():
        assert reference[name].abs().max() > atol
        torch.testing.assert_close(result[name], reference[name], rtol=3e-4, atol=atol)

    hessian = result["hessian"].reshape(9, 9)
    hvp = result["hessian_vector_product"].reshape(3, 3)
    torch.testing.assert_close(hessian, hessian.T, rtol=3e-4, atol=2e-5)
    torch.testing.assert_close(
        hessian @ direction.to(hessian).flatten(), hvp.flatten(), rtol=3e-4, atol=2e-5
    )
    # Displace the atoms in both directions while holding the cell fixed. The
    # directional derivative of the force is the negative of the Hessian-vector product.
    step = 0.002
    plus = evaluate(candidate, ("forces",), step)["forces"]
    minus = evaluate(candidate, ("forces",), -step)["forces"]
    torch.testing.assert_close(hvp, (minus - plus) / (2 * step), rtol=8e-3, atol=6e-5)

    # Under an affine symmetric xy shear, dE/d(shear) = volume * sigma_xy.
    plus = evaluate(candidate, ("energy",), shear=step)["energy"]
    minus = evaluate(candidate, ("energy",), shear=-step)["energy"]
    fd_stress = ((plus - minus) / (2 * step * atoms.get_volume())).squeeze()
    shear_stress = result["stress"].reshape(3, 3)[0, 1]
    torch.testing.assert_close(
        shear_stress, fd_stress.to(shear_stress), rtol=8e-3, atol=5e-7
    )
