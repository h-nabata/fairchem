"""Measure strict FP32 periodic UMA inference and ASE velocity-Verlet dynamics."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from ase import Atoms, units
from ase.build import bulk
from ase.md.verlet import VelocityVerlet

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


def make_supercell(element, repeat):
    rng = np.random.default_rng(314159)
    if element == "Ar":
        if repeat % 2:
            raise ValueError("Ar requires an even repeat for its eight-atom motif")
        cell = Atoms("Ar", positions=[[0, 0, 0]], cell=[4.6] * 3, pbc=True).repeat(
            (2,) * 3
        )
        side = repeat // 2
    else:
        cell = bulk("Si", "diamond", a=5.43, cubic=True)
        side = repeat
    cell.positions += rng.normal(0, 0.012, size=cell.positions.shape)
    atoms = cell.repeat((side,) * 3)
    velocities = rng.normal(0, 0.003, size=atoms.positions.shape)
    atoms.set_velocities(velocities - velocities.mean(axis=0))
    return atoms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Local UMA checkpoint with the OMat task",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New output directory"
    )
    parser.add_argument("--device", default="cpu", help="cpu, xpu:N or cuda:N")
    parser.add_argument("--element", choices=("Ar", "Si"), default="Si")
    parser.add_argument(
        "--repeat",
        type=int,
        default=3,
        help="Repeats of the conventional Si or one-atom Ar cell per axis",
    )
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument(
        "--backend",
        choices=("general", "umas_fast_pytorch", "umas_fast_portable"),
        default="general",
    )
    parser.add_argument(
        "--checkpoint-edges",
        type=int,
        metavar="N",
        help="Recompute general-backend activations in chunks of N edges",
    )
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--neighbor-skin", type=float, default=0.0)
    args = parser.parse_args()
    if min(args.repeat, args.steps, args.samples) <= 0:
        parser.error("repeat, steps and samples must be positive")
    if args.checkpoint_edges is not None and (
        args.backend != "general"
        or not 1 <= args.checkpoint_edges <= torch.iinfo(torch.int64).max
    ):
        parser.error(
            "--checkpoint-edges requires the general backend and a positive int64 count"
        )
    if not args.model.is_file():
        parser.error("model must name a local checkpoint")
    if not np.isfinite(args.neighbor_skin) or args.neighbor_skin < 0:
        parser.error("neighbor-skin must be finite and nonnegative")
    device = parse_device(args.device)
    if device.type not in {"cpu", "cuda", "xpu"} or (
        device.type == "cpu" and device.index is not None
    ):
        parser.error("device must be cpu, cuda[:N] or xpu[:N]")
    if device.type == "xpu":
        device = torch.device(resolve_xpu_device(device))
    elif device.type == "cuda":
        device = torch.device(resolve_cuda_device(device))
    accelerator = getattr(torch, device.type) if device.type != "cpu" else None

    def seed_phase(seed):
        # Fix the random per-edge frames on the model device. CPU and XPU
        # generators can still produce different sequences for the same seed.
        torch.random.default_generator.manual_seed(seed)
        if accelerator is not None:
            with accelerator.device(device):
                accelerator.manual_seed(seed)

    def sync():
        if accelerator is not None:
            accelerator.synchronize(device)

    atoms = make_supercell(args.element, args.repeat)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    positions = atoms.positions.copy()
    velocities = atoms.get_velocities().copy()
    with args.model.open("rb") as checkpoint:
        digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    cfg = replace(
        inference_settings_high_precision(),
        compile=args.compile,
        execution_mode=args.backend,
        neighbor_skin=args.neighbor_skin,
    )
    if args.checkpoint_edges is not None:
        cfg = replace(
            cfg,
            activation_checkpointing=True,
            activation_checkpoint_chunk_size=args.checkpoint_edges,
        )
    sync()
    started = perf_counter()
    predictor = load_predict_unit(
        path=str(args.model), device=str(device), workers=1, inference_settings=cfg
    )
    atoms.calc = FAIRChemCalculator(predictor, task_name="omat")
    sync()
    load_s = perf_counter() - started
    if accelerator is not None:
        accelerator.reset_peak_memory_stats(device)
    seed_phase(314159)
    started = perf_counter()
    forces = atoms.get_forces()
    energy = atoms.get_potential_energy()
    sync()
    first_s = perf_counter() - started
    stress = atoms.get_stress()
    np.savez_compressed(
        output / "initial.npz",
        positions=positions,
        cell=atoms.cell.array,
        velocities=velocities,
        forces=forces,
        energy=energy,
        stress=stress,
    )
    seed_phase(314160)
    for _ in range(2):
        atoms.calc.reset()
        atoms.get_forces()
    sync()
    if accelerator is not None:
        accelerator.reset_peak_memory_stats(device)
    samples = []
    for _ in range(args.samples):
        atoms.calc.reset()
        started = perf_counter()
        atoms.get_forces()
        sync()
        samples.append(perf_counter() - started)
    seed_phase(314161)
    atoms.calc.reset()
    atoms.get_forces()
    sync()
    md = VelocityVerlet(atoms, 0.5 * units.fs, logfile=None)
    energies = [float(atoms.get_total_energy())]
    steps = []
    for _ in range(args.steps):
        started = perf_counter()
        md.run(1)
        sync()
        steps.append(perf_counter() - started)
        energies.append(float(atoms.get_total_energy()))
    np.savez_compressed(
        output / "final.npz",
        positions=atoms.positions,
        forces=atoms.get_forces(),
        velocities=atoms.get_velocities(),
        energy=atoms.get_potential_energy(),
    )
    report = dict(
        model_sha256=digest,
        settings=str(predictor.inference_settings),
        device=str(device),
        device_name=accelerator.get_device_name(device)
        if accelerator is not None
        else "CPU",
        parameter_devices=sorted({str(p.device) for p in predictor.model.parameters()}),
        torch=str(torch.__version__),
        ase=version("ase"),
        torch_threads=torch.get_num_threads(),
        wigner_requested=os.environ.get("FAIRCHEM_XPU_COMPILED_WIGNER") == "1",
        natoms=len(atoms),
        element=args.element,
        repeat=args.repeat,
        seed=314159,
        timestep_fs=0.5,
        torch_phase_seeds={"initial": 314159, "static": 314160, "md": 314161},
        load_s=load_s,
        first_energy_forces_s=first_s,
        static_s=samples,
        static_median_s=median(samples),
        md_step_s=steps,
        md_median_s=median(steps),
        md_atoms_per_s=len(atoms) * len(steps) / sum(steps),
        total_energy_eV=energies,
        max_energy_excursion_eV_per_atom=max(abs(e - energies[0]) for e in energies)
        / len(atoms),
        peak_allocated_bytes=accelerator.max_memory_allocated(device)
        if accelerator is not None
        else None,
        peak_reserved_bytes=accelerator.max_memory_reserved(device)
        if accelerator is not None
        else None,
    )
    (output / "result.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
