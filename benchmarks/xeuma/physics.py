"""Molecular and periodic diagnostics with the same trained model as the E/F run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ase import units
from ase.md.verlet import VelocityVerlet
from scipy.spatial.transform import Rotation
from xeuma import XeUMACalculator

from benchmarks.xeuma.bench import _digest, _input


def diagnostics(model, device, *, tile, three_m, structure="benzene36"):
    if torch.device(device).type == "xpu" and torch.xpu.device_count() != 1:
        raise RuntimeError("isolate one idle XPU for this benchmark")
    options = dict(
        model=model,
        device=device,
        edge_tile=tile,
        recompute="all" if tile else "none",
        three_m=three_m,
        neighbor_skin=0.4,
    )
    frame = _input(structure)
    frame.info.update(charge=0, spin=1)
    frame.calc = calc = XeUMACalculator(**options, hessian=True)
    torch.manual_seed(7104)

    def ef(atoms, calculator):
        f = calculator.get_forces(atoms)
        return calculator.get_potential_energy(atoms), f.astype(float)

    e, f = ef(frame, calc)
    h = calc.get_property("hessian", frame).astype(float)
    rotation = Rotation.from_rotvec([0.3, -0.5, 0.1]).as_matrix()
    transformed = frame.copy()
    transformed.positions[:] = frame.positions @ rotation.T + [1.0, -2.0, 0.5]
    e2, f2 = ef(transformed, calc)

    def central(step, calculator):
        num_f, num_h = [], []
        for i in range(frame.positions.size):
            plus = frame.copy()
            minus = frame.copy()
            plus.positions.flat[i] += step
            minus.positions.flat[i] -= step
            ep, fp = ef(plus, calculator)
            em, fm = ef(minus, calculator)
            num_f.append((em - ep) / (2 * step))
            num_h.append((fm - fp).ravel() / (2 * step))
        return np.asarray(num_f), np.asarray(num_h).T

    def fd_error(fn, hn):
        return {
            "force_max_eV_A": float(np.max(np.abs(f.ravel() - fn))),
            "hessian_max_eV_A2": float(np.max(np.abs(h - hn))),
        }

    # Check sensitivity to both truncation and FP32 cancellation.
    small = fd_error(*central(0.002, calc))
    f1, h1 = central(0.008, calc)
    f2_fd, h2 = central(0.016, calc)
    fourth = fd_error((4 * f1 - f2_fd) / 3, (4 * h1 - h2) / 3)

    # A short, initially stationary NVE sanity check, with finite displacement
    # from the equilibrium structure. No thermostat or velocity rescaling.
    dynamics = VelocityVerlet(frame, timestep=0.25 * units.fs)
    total = []
    dynamics.attach(lambda: total.append(float(frame.get_total_energy())), interval=1)
    dynamics.run(20)
    frame.calc = None
    del dynamics, calc
    si = _input("si64")
    crystal = XeUMACalculator(**options, task_name="omat")

    def efs(frame):
        crystal.calculate(frame, properties=["energy", "forces", "stress"])
        return [
            np.asarray(crystal.results[k], dtype=float)
            for k in ("energy", "forces", "stress")
        ]

    baseline = efs(si)
    moved = si.copy()
    moved.positions[1] += si.cell[0]
    wrapped = efs(moved)
    # Move a site more than half the skin so candidate reuse must be invalidated.
    moved.positions[1, 0] += 0.31
    efs(moved)
    rebuilt = efs(si)

    def delta(other):
        de, df, ds = (
            float(np.abs(x - y).max()) for x, y in zip(baseline, other, strict=True)
        )
        return {"energy_eV_atom": de / len(si), "force_eV_A": df, "stress_eV_A3": ds}

    return {
        "model_sha256": _digest(model),
        "torch": str(torch.__version__),
        "device": device,
        "threads": torch.get_num_threads(),
        "tile": tile,
        "three_m": three_m,
        "skin_A": 0.4,
        f"{structure}_omol": {
            "natoms": len(frame),
            "rigid_motion_energy_eV_atom": abs(e - e2) / len(frame),
            "rotated_force_max_error_eV_A": float(np.max(np.abs(f @ rotation.T - f2))),
            "net_force_eV_A": float(np.linalg.norm(f.sum(axis=0))),
            "central_0.002_A": small,
            "five_point_0.008_A": fourth,
            "hessian_asymmetry_eV_A2": float(np.max(np.abs(h - h.T))),
            "nve_step_fs": 0.25,
            "nve_total_energy_eV": total,
            "nve_final_minus_initial_eV": total[-1] - total[0],
            "nve_max_abs_delta_eV": float(np.max(np.abs(np.subtract(total, total[0])))),
        },
        "si64_omat": {
            "one_cell_shift": delta(wrapped),
            "return_after_skin_exceeded": delta(rebuilt),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--structure", choices=("benzene36", "water"), default="benzene36"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--edge-tile", type=int)
    parser.add_argument("--three-m", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            diagnostics(
                args.model,
                args.device,
                tile=args.edge_tile,
                three_m=args.three_m,
                structure=args.structure,
            ),
            indent=2,
            allow_nan=False,
        )
    )
