"""Time one C02 trial batch and compare with independent ASE E/F."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from xeuma import XeUMACalculator
from xeuma.search import armijo_step

from benchmarks.xeuma.bench import LIMITS, _digest, _input


def run(model, device, repeats, *, structure="benzene36"):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    xpu = torch.device(device).type == "xpu"
    if xpu and torch.xpu.device_count() != 1:
        raise RuntimeError("isolate one idle XPU for this benchmark")
    calc = XeUMACalculator(model=model, device=device)
    atoms = _input(structure)
    atoms.info.update(spin=1, charge=0)
    scales = (1.0, 0.5, 0.25, 1.5, 2.0)
    seed = 314159

    def single(frame):
        calc.reset()
        torch.manual_seed(seed)
        f = calc.get_forces(frame)
        return calc.get_potential_energy(frame), f

    initial, force = single(atoms)
    direction = 0.01 * force.astype(np.float64)
    reference = {}
    for alpha in scales:
        frame = atoms.copy()
        frame.positions += alpha * direction
        reference[alpha] = single(frame)
    # All timed steps start from the same cached initial energy and forces.
    reference[0.0] = single(atoms)
    rows = []
    for k in (1, 2, 4, 5):
        alphas = scales[:k]
        samples = []
        energy_error = force_error = 0.0
        accepted = []
        for i in range(repeats + 1):
            torch.manual_seed(seed)
            if xpu:
                torch.xpu.synchronize(device)
            start = perf_counter()
            step = armijo_step(calc, atoms, direction, alphas=alphas)
            if xpu:
                torch.xpu.synchronize(device)
            elapsed = 1000 * (perf_counter() - start)
            if i:
                samples.append(elapsed)
                accepted.append(step.alpha)
            else:
                warmup = elapsed
            for a, value in zip(alphas, step.candidate_energies, strict=True):
                energy_error = max(
                    energy_error, abs(value - reference[a][0]) / len(atoms)
                )
            force_error = max(
                force_error, float(np.abs(step.forces - reference[step.alpha][1]).max())
            )
        rows.append(
            {
                "k": k,
                "alphas": alphas,
                "selected_alphas": accepted,
                "warmup_ms": warmup,
                "samples_ms": samples,
                "median_ms": float(np.median(samples)),
                "p95_ms": float(np.percentile(samples, 95)),
                "max_candidate_energy_error_ev_per_atom": energy_error,
                "max_selected_force_error_ev_per_angstrom": force_error,
                "within_A_limits": energy_error <= LIMITS["energy"]
                and force_error <= LIMITS["forces"],
            }
        )
    report = {
        "scope": "One Armijo step with cached initial E/F and one batch of K trial E/F",
        "model_sha256": _digest(model),
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "device": device,
        "backend": calc.backend,
        "task": calc.task_name,
        "precision": "fp32",
        "seed": seed,
        "structure": structure,
        "natoms": len(atoms),
        "positions_angstrom": atoms.positions.tolist(),
        "initial_energy_ev": initial,
        "direction_angstrom": direction.tolist(),
        "results": rows,
    }
    if structure == "water":
        report["water_positions_angstrom"] = report["positions_angstrom"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--structure",
        choices=("benzene36", "c60", "c120", "water"),
        default="benzene36",
        help="default: benzene36 (water reproduces the original benchmark)",
    )
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    report = run(args.model, args.device, args.repeats, structure=args.structure)
    print(json.dumps(report, indent=2, allow_nan=False))
    if not all(row["within_A_limits"] for row in report["results"]):
        raise SystemExit("batched vs independent ASE difference exceeds A limits")


if __name__ == "__main__":
    main()
