"""Time a neutral singlet molecular relaxation with UMA and ASE LBFGS."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import replace
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from time import perf_counter

import ase
import numpy as np
import torch
from ase.data import covalent_radii
from ase.io import read, write
from ase.optimize import LBFGS
from ase.optimize.precon import FF
from ase.utils.ff import Angle, Bond, Dihedral
from scipy.sparse.linalg import LinearOperator, factorized
from scipy.spatial import cKDTree

from fairchem.core import FAIRChemCalculator
from fairchem.core.common.distutils import (
    parse_device,
    resolve_cuda_device,
    resolve_xpu_device,
)
from fairchem.core.units.mlip_unit import load_predict_unit
from fairchem.core.units.mlip_unit.api.inference import (
    inference_settings_high_precision,
)


def molecular_terms(atoms):
    """Infer C-C and C-H bonds and their angle and torsion terms."""
    radii = covalent_radii[atoms.numbers]
    pairs = cKDTree(atoms.positions).query_pairs(
        2.4 * max(radii), output_type="ndarray"
    )
    distances = np.linalg.norm(
        atoms.positions[pairs[:, 0]] - atoms.positions[pairs[:, 1]], axis=1
    )
    ideal = radii[pairs].sum(axis=1)
    connected = [[] for _ in atoms]
    bonds = []
    # Pick a hydrogen's closest match to the covalent distance in crowded regions.
    for k in np.argsort(abs(distances - ideal)):
        i, j = pairs[k]
        if not 0.8 * ideal[k] <= distances[k] <= 1.2 * ideal[k]:
            continue
        if atoms.numbers[i] == atoms.numbers[j] == 1:
            continue
        if any(atoms.numbers[a] == 1 and connected[a] for a in (i, j)):
            continue
        connected[i].append(j)
        connected[j].append(i)
        bonds.append(Bond(i, j, 40.0, distances[k]))

    triples = [
        (i, j, k)
        for j, neighbors in enumerate(connected)
        for i, k in combinations(neighbors, 2)
    ]
    i, j, k = np.array(triples, dtype=int).reshape(-1, 3).T
    left, right = (
        atoms.positions[i] - atoms.positions[j],
        atoms.positions[k] - atoms.positions[j],
    )
    normals = np.linalg.norm(np.cross(left, right), axis=1)
    # A collinear triple defines neither an angle derivative nor a torsion plane.
    # Compare the sine to sqrt(machine epsilon), independent of bond length.
    valid = normals > np.sqrt(np.finfo(float).eps) * np.linalg.norm(
        left, axis=1
    ) * np.linalg.norm(right, axis=1)
    angles = []
    planes = set()
    for (i, j, k), defined in zip(triples, valid):
        if defined:
            angles.append(Angle(i, j, k, 4.0, 0.0))
            planes.update(((i, j, k), (k, j, i)))

    torsions = []
    for j, neighbors in enumerate(connected):
        for k in neighbors:
            if j < k:
                torsions.extend(
                    Dihedral(i, j, k, end, 0.4)
                    for i in neighbors
                    if (i, j, k) in planes
                    for end in connected[k]
                    if end != i and (j, k, end) in planes
                )
    return bonds, angles, torsions


class HydrocarbonLBFGS(LBFGS):
    """Use a fixed sparse inverse Hessian for ASE's initial LBFGS metric."""

    def __init__(self, atoms, **kwargs):
        if ase.__version__.split(".")[:2] != ["3", "29"]:
            raise RuntimeError("The bonded metric uses ASE 3.29.x LBFGS state.H0")
        super().__init__(atoms, **kwargs)
        self.metric_info = None

    def step(self, forces=None):
        if self.metric_info is None:
            started = perf_counter()
            # ASE FF uses inverse-cell and minimum-image operations internally.
            # The MLIP sees the original coordinates and cell.
            reference = self.atoms.copy()
            reference.center(vacuum=30.0)
            bonds, angles, torsions = molecular_terms(reference)
            precon = FF(
                bonds=bonds,
                angles=angles,
                dihedrals=torsions,
                hessian="reduced",
                c_stab=0.4,
                solver="direct",
            )
            precon.make_precon(reference)
            matrix = precon.P.tocsc()
            if not np.isfinite(matrix.data).all():
                raise ValueError(
                    "Undefined bonded metric for these internal coordinates"
                )
            self.state.H0 = LinearOperator(
                matrix.shape, matvec=factorized(matrix), dtype=np.float64
            )
            self.metric_info = {
                "bonds": len(bonds),
                "angles": len(angles),
                "torsions": len(torsions),
                "nnz": int(matrix.nnz),
                "setup_s": perf_counter() - started,
            }
        return super().step(forces)


def benchmark_device(name):
    if name == "cpu":
        return name
    requested = parse_device(name)
    # Bare accelerator names select the first visible GPU.
    target = torch.device(requested.type, 0) if requested.index is None else requested
    if requested.type == "cuda":
        return resolve_cuda_device(target)
    if requested.type == "xpu":
        return resolve_xpu_device(target)
    raise ValueError("device must be cpu, cuda[:N] or xpu[:N]")


def synchronize(device):
    if device != "cpu":
        torch.get_device_module(device).synchronize(device)


class TimedCalculator(FAIRChemCalculator):
    def __init__(self, predictor, device):
        super().__init__(predictor, task_name="omol")
        self.target_device = device
        self.call_seconds = []

    def calculate(self, *args, **kwargs):
        synchronize(self.target_device)
        started = perf_counter()
        super().calculate(*args, **kwargs)
        synchronize(self.target_device)
        self.call_seconds.append(perf_counter() - started)


def validate(atoms, fmax, steps, optimizer="ase-ff"):
    if not np.isfinite(fmax) or fmax <= 0 or steps < 1:
        raise ValueError("fmax must be finite and positive and steps at least one")
    if len(atoms) == 0 or not np.isfinite(atoms.positions).all():
        raise ValueError("Expected a finite, nonempty structure")
    if atoms.pbc.any() or atoms.constraints:
        raise ValueError("Expected an unconstrained, nonperiodic molecule")
    if (atoms.numbers < 1).any():
        raise ValueError("Expected atoms with positive atomic numbers")
    if optimizer == "ase-ff" and (
        not set(atoms.numbers).issubset({1, 6}) or 6 not in atoms.numbers
    ):
        raise ValueError(
            "The ase-ff metric requires a hydrocarbon with only C and H atoms"
        )
    for key, expected in (
        ("charge", 0),
        ("spin", 1),
        ("multiplicity", 1),
        ("spin_multiplicity", 1),
    ):
        if key in atoms.info:
            value = np.asarray(atoms.info[key])
            if (
                value.ndim
                or not np.issubdtype(value.dtype, np.number)
                or value.item() != expected
            ):
                raise ValueError(f"A neutral singlet requires {key}={expected}")
    if sum(atoms.numbers) % 2:
        raise ValueError("A neutral singlet requires an even electron count")


def relax(initial, calc, device, output, optimizer, fmax, steps):
    """Warm one copy; start the timed trajectory with a fresh calculator cache."""
    warm = initial.copy()
    warm.calc = calc
    start = perf_counter()
    warm.get_forces()
    synchronize(device)
    warmup_s = perf_counter() - start

    atoms = initial.copy()
    atoms.calc = calc
    calc.reset()
    calc.call_seconds.clear()
    algorithm = HydrocarbonLBFGS if optimizer == "ase-ff" else LBFGS
    with algorithm(
        atoms, trajectory=str(output / "relax.traj"), logfile=str(output / "relax.log")
    ) as opt:
        start = perf_counter()
        initial_forces = atoms.get_forces()
        initial_energy = float(atoms.get_potential_energy())
        if len(calc.call_seconds) != 1:
            raise RuntimeError(
                "The timed initial energy and forces must share one prediction"
            )
        converged = bool(opt.run(fmax=fmax, steps=steps))
        final_energy = float(atoms.get_potential_energy())
        final_forces = atoms.get_forces()
        synchronize(device)
        relaxation_s = perf_counter() - start
    if not all(
        np.isfinite(v).all()
        for v in (
            atoms.positions,
            initial_forces,
            initial_energy,
            final_forces,
            final_energy,
        )
    ):
        raise FloatingPointError("Non-finite coordinates, energy or forces")
    result = {
        "optimizer": optimizer,
        "warmup_s": warmup_s,
        "relaxation_s": relaxation_s,
        "nsteps": opt.nsteps,
        "converged": converged,
        "fmax_eV_A": fmax,
        "initial_energy_eV": initial_energy,
        "final_energy_eV": final_energy,
        "initial_fmax_eV_A": float(np.linalg.norm(initial_forces, axis=1).max()),
        "final_fmax_eV_A": float(np.linalg.norm(final_forces, axis=1).max()),
        "initial_calculator_calls": 1,
        "calculator_calls": len(calc.call_seconds),
        "calculator_s": sum(calc.call_seconds),
        "metric": getattr(opt, "metric_info", None),
    }
    return atoms, result


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--xyz", type=Path, required=True, help="One nonperiodic XYZ structure"
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Local UMA checkpoint with an OMol head",
    )
    parser.add_argument("--device", default="cpu", help="cpu, cuda[:N] or xpu[:N]")
    parser.add_argument("--optimizer", choices=("lbfgs", "ase-ff"), required=True)
    parser.add_argument(
        "--fmax", type=float, default=0.03, help="Maximum force in eV/Å"
    )
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument(
        "--execution-mode",
        choices=("general", "umas_fast_pytorch", "umas_fast_portable"),
        default="umas_fast_pytorch",
        help="FAIRChem numerical backend",
    )
    parser.add_argument(
        "--edge-chunk-size",
        type=int,
        help="Pad to a multiple of this edge count during inference",
    )
    parser.add_argument(
        "--compile", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    args = parser.parse_args(argv)
    start = perf_counter()
    try:
        device = benchmark_device(args.device)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    if args.edge_chunk_size is not None and args.edge_chunk_size < 1:
        parser.error("--edge-chunk-size must be positive")
    structures = read(args.xyz, index=":", format="extxyz")
    if len(structures) != 1:
        parser.error("expected one XYZ frame")
    atoms = structures[0]
    validate(atoms, args.fmax, args.steps, args.optimizer)
    atoms.info.update(charge=0, spin=1)
    if not args.model.is_file():
        parser.error("model must name an existing checkpoint file")
    # Reserve the destination before writing trajectory or log files.
    args.output.mkdir(exist_ok=False, parents=True)
    try:
        info = {
            "xyz_sha256": sha256(args.xyz),
            "checkpoint_sha256": sha256(args.model),
            "formula": atoms.get_chemical_formula(),
            "natoms": len(atoms),
            "charge": 0,
            "spin": 1,
            "task": "omol",
            "device": device,
            "torch_threads": torch.get_num_threads(),
            "requested_compile": args.compile,
            "execution_mode": args.execution_mode,
            "edge_chunk_size": args.edge_chunk_size,
            "compiled_wigner_requested": os.environ.get("FAIRCHEM_XPU_COMPILED_WIGNER")
            == "1",
            "max_steps": args.steps,
            "versions": {
                lib: version(lib)
                for lib in ("ase", "torch", "numpy", "scipy", "fairchem-core")
            },
        }
        settings = replace(
            inference_settings_high_precision(),
            compile=args.compile,
            execution_mode=args.execution_mode,
            edge_chunk_size=args.edge_chunk_size,
        )
        t0 = perf_counter()
        predictor = load_predict_unit(
            path=str(args.model), inference_settings=settings, device=device, workers=1
        )
        synchronize(device)
        info["model_load_s"] = perf_counter() - t0
        calc = TimedCalculator(predictor, device)
        final, result = relax(
            atoms, calc, device, args.output, args.optimizer, args.fmax, args.steps
        )
        placements = {str(p.device) for p in predictor.model.parameters()}
        if placements != {device}:
            raise RuntimeError(f"Unexpected model parameter placement {placements}")
        info["effective_inference_settings"] = str(predictor.inference_settings)
        info["effective_compile"] = bool(predictor.inference_settings.compile)
        info["compiled_model"] = hasattr(predictor.model, "_orig_mod")
        info["device_name"] = (
            torch.get_device_module(device).get_device_name(device)
            if device != "cpu"
            else "CPU"
        )
        write(args.output / "final.xyz", final, format="extxyz")
        total = perf_counter() - start
        info.update(
            result,
            total_s=total,
            status="converged" if result["converged"] else "step_limit",
        )
        with (args.output / "result.json").open("x") as out:
            json.dump(info, out, indent=2, allow_nan=False)
            out.write("\n")
    except Exception as error:
        with (args.output / "error.json").open("x") as out:
            json.dump(
                {"type": type(error).__name__, "message": str(error)}, out, indent=2
            )
        raise
    print(
        f"{info['status']} after {info['nsteps']} updates; relaxation {info['relaxation_s']:.3f} s, total {total:.3f} s"
    )
    return 0 if result["converged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
