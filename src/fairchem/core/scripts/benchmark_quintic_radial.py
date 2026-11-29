"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

Compare direct, tabulated and fused UMA radial inference on identical inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from ase.build import bulk
from ase.calculators.calculator import all_changes
from ase.io import read
from ase.io.jsonio import encode
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

from fairchem.core.calculate.ase_calculator import FAIRChemCalculator
from fairchem.core.calculate.pretrained_mlip import resolve_checkpoint
from fairchem.core.common.distutils import parse_device
from fairchem.core.datasets.atomic_data import AtomicData
from fairchem.core.models.uma.nn.execution_backends import get_execution_backend
from fairchem.core.scripts.benchmark_md import run_md
from fairchem.core.scripts.compare_series_b import (
    _allocator,
    _error_report,
    _snapshot,
    _synchronize,
)
from fairchem.core.units.mlip_unit import load_predict_unit
from fairchem.core.units.mlip_unit.api.inference import inference_settings_xpu

MODES = ("off", "table", "fused")
TOLERANCES = {"energy": 1e-3, "forces": 1e-4, "stress": 1e-5, "hessian": 1e-3}
MAX_HESSIAN_ATOMS = 32


def _checked_route(mode, before, after, evaluations):
    for name in ("table_lookups", "fused_lookups"):
        actual = after[name] - before.get(name, 0)
        expected = name == f"{mode}_lookups"
        if (expected and actual < evaluations) or (not expected and actual != 0):
            raise RuntimeError(
                f"{mode}: unexpected {name}={actual} in {evaluations} evaluations"
            )
    if mode != "off" and not (after["table_bytes"] > 0 and after["pairs"] > 0):
        raise RuntimeError(f"{mode}: no resident radial table")
    return after


def _route(predictor):
    backbone = predictor.model.module.backbone
    if predictor.inference_settings.execution_mode == "general":
        # The general backend does not create a unified radial module.
        return dict.fromkeys(
            (
                "builds",
                "hits",
                "table_lookups",
                "fused_lookups",
                "exact_edges",
                "pairs",
                "table_bytes",
            ),
            0,
        )
    radial = backbone._unified_radial_mlp
    return radial.quintic_radial_stats().copy()


def _assert_prepared(predictor, mode, backend):
    s = predictor.inference_settings
    if not (
        s.merge_mole
        and s.execution_mode == backend
        and type(predictor.model.module.backbone.backend)
        is type(get_execution_backend(backend))
        and s.quintic_radial_mode == mode
        and s.base_precision_dtype == torch.float32
        and not (s.nitro or s.tf32 or s.compile or s.activation_checkpointing)
        and not any(p.requires_grad for p in predictor.model.parameters())
    ):
        raise RuntimeError(
            "Predictor left the requested frozen, merged FP32 backend configuration"
        )


class _MDCalculator(FAIRChemCalculator):
    """Ask for the same observables once at each NVE force evaluation."""

    def __init__(self, predictor, task, properties, warmup, counts):
        super().__init__(predictor, task_name=task)
        self.md_properties = properties
        self.warmup = warmup
        self.counts = counts
        self.require_fused = predictor.inference_settings.quintic_radial_mode == "fused"
        self.warm_counts = {}
        self.calls = 0
        self.initial_values = {}
        self.warm_route = {}

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        before = self.counts.copy()
        super().calculate(atoms, self.md_properties, system_changes)
        if self.require_fused and any(
            self.counts[key] <= before[key] for key in ("forward", "vjp")
        ):
            raise RuntimeError(
                "Fused MD evaluation did not execute both native forward and backward kernels"
            )
        self.calls += 1
        if self.calls == 1:
            values = {k: torch.as_tensor(self.results[k]) for k in self.md_properties}
            self.initial_values = {
                k: v.cpu().numpy().copy()
                for k, v in _snapshot(
                    values, self.md_properties, len(self.atoms)
                ).items()
            }
        if self.calls == self.warmup + 1:
            self.warm_route = _route(self.predictor)
            self.warm_counts = self.counts.copy()
        if (
            "stress" in self.md_properties
            and not np.isfinite(self.results["stress"]).all()
        ):
            raise FloatingPointError("Nonfinite MD stress")


def _worker(phase, mode, args, checkpoint, atoms):
    from fairchem.core.models.uma.nn.xpu_quintic_radial import (
        count_quintic_kernel_launches,
    )

    with count_quintic_kernel_launches() as counts:
        return _measure(phase, mode, args, checkpoint, atoms, counts)


def _measure(phase, mode, args, checkpoint, atoms, counts):
    device = parse_device(args.device)
    if device.type == "xpu":
        if not torch.xpu.is_available():
            raise RuntimeError("Intel XPU is unavailable")
        device = torch.device(
            "xpu", torch.xpu.current_device() if device.index is None else device.index
        )
    elif mode == "fused":
        raise RuntimeError("The fused benchmark requires Intel XPU")
    validation = phase == "validation"
    backend = args.baseline_backend if mode == "off" else "umas_fast_portable"
    settings = replace(
        inference_settings_xpu(),
        execution_mode=backend,
        quintic_radial_mode=mode,
        quintic_radial_intervals=args.intervals,
        quintic_radial_max_bytes=args.max_bytes,
        hessian_vmap=False,
        predict_untrained_forces={args.task},
        predict_untrained_stress={args.task} if validation or args.stress else set(),
        predict_untrained_hessian={args.task} if validation else set(),
    )
    _synchronize(device)
    before_load = _allocator(device, reset=True)
    start = time.perf_counter()
    predictor = load_predict_unit(
        checkpoint.path,
        device=str(device),
        inference_settings=settings,
        seed=args.seed,
        atom_refs=checkpoint.atom_refs,
        form_elem_refs=checkpoint.form_elem_refs,
    )
    _synchronize(device)
    report = {
        "pid": os.getpid(),
        "device": str(device),
        "device_name": torch.xpu.get_device_name(device)
        if device.type == "xpu"
        else platform.machine(),
        "load_seconds": time.perf_counter() - start,
        "load_allocator": {"before": before_load, "after": _allocator(device)},
    }
    if validation:
        predictor.validate_atoms_data(atoms, args.task)
        batch = AtomicData.from_ase(
            atoms, task_name=args.task, r_data_keys=["charge", "spin"]
        )
        props = tuple(TOLERANCES)
        _synchronize(device)
        before = _allocator(device, reset=True)
        start = time.perf_counter()
        predictions = predictor.predict(batch, requested_properties=props)
        _synchronize(device)
        report["evaluation_seconds"] = time.perf_counter() - start
        report["evaluation_allocator"] = {"before": before, "after": _allocator(device)}
        values = {
            k: v.cpu().numpy().copy()
            for k, v in _snapshot(predictions, props, len(atoms)).items()
        }
        report["route"] = _checked_route(mode, {}, _route(predictor), 1)
        if mode == "fused" and counts["forward"] == 0:
            raise RuntimeError(
                "Hessian prediction did not execute native fused forward"
            )
        report["kernel_launches"] = counts.copy()
    else:
        props = ("energy", "forces", "stress") if args.stress else ("energy", "forces")
        calc = _MDCalculator(predictor, args.task, props, args.warmup, counts)
        report.update(
            run_md(
                atoms,
                calc,
                device=str(device),
                steps=args.steps,
                warmup=args.warmup,
                seed=args.seed,
                temperature_K=args.temperature,
                timestep_fs=args.timestep_fs,
                timing_block=1,
                aggregate_only=True,
            )
        )
        values = calc.initial_values
        report["properties"] = list(props)
        motion = np.linalg.norm(calc.atoms.positions - atoms.positions, axis=1)
        report["max_displacement_angstrom"] = float(motion.max())
        report["force_evaluations"] = calc.calls
        report["kernel_launches"] = {
            "first_and_warmup": calc.warm_counts,
            "steady": {k: v - calc.warm_counts[k] for k, v in counts.items()},
        }
        if calc.calls < 1 + args.warmup + args.steps or not motion.any():
            raise RuntimeError(
                "NVE steps did not advance the geometry and evaluate new forces"
            )
        report["warm_route"] = _checked_route(
            mode, {}, calc.warm_route, args.warmup + 1
        )
        report["route"] = _checked_route(
            mode, calc.warm_route, _route(predictor), args.steps
        )
    if mode != "fused" and any(counts.values()):
        raise RuntimeError(f"Unexpected native quintic launch in {mode} mode")
    _assert_prepared(predictor, mode, backend)
    report["execution_backend"] = predictor.inference_settings.execution_mode
    return report, values


def _inputs(args):
    atoms = (
        read(args.structure, index=0)
        if args.structure
        else bulk("Si", cubic=True).repeat((2, 2, 2))
    )
    if not len(atoms):
        raise ValueError("MD structure is empty")
    if args.stress and not (math.isfinite(atoms.cell.volume) and atoms.cell.volume > 0):
        raise ValueError("--stress requires a finite, nonzero MD cell volume")
    momentum_source = "input"
    if "momenta" not in atoms.arrays:
        momentum_source = "maxwell_boltzmann"
        MaxwellBoltzmannDistribution(
            atoms, temperature_K=args.temperature, rng=np.random.default_rng(args.seed)
        )
    atoms.calc = None
    if args.validation_structure:
        validation = read(args.validation_structure, index=0)
        source = "validation_structure"
    elif len(atoms) <= MAX_HESSIAN_ATOMS and atoms.pbc.any() and atoms.cell.volume > 0:
        validation, source = atoms.copy(), "MD initial coordinates"
    elif args.structure:
        raise ValueError(
            "Provide --validation-structure for a small periodic cell representative of "
            f"the custom MD input (at most {MAX_HESSIAN_ATOMS} atoms, nonzero cell volume)"
        )
    else:
        validation, source = bulk("Si"), "distorted primitive Si"
        validation.positions[0] += [0.03, -0.01, 0.02]
    if not (
        1 <= len(validation) <= MAX_HESSIAN_ATOMS
        and validation.pbc.any()
        and math.isfinite(validation.cell.volume)
        and validation.cell.volume > 0
    ):
        raise ValueError(
            f"Hessian validation requires a cell with at least one periodic axis, 1-{MAX_HESSIAN_ATOMS} atoms and positive volume"
        )
    validation.calc = None
    return atoms, validation, source, momentum_source


def _parity(reference, candidate, tolerances):
    if reference.keys() != candidate.keys():
        raise ValueError("Candidate and reference properties differ")
    errors = _error_report(
        {k: torch.from_numpy(v) for k, v in reference.items()},
        {k: torch.from_numpy(v) for k, v in candidate.items()},
    )
    for name, row in errors.items():
        row["absolute_tolerance"] = tolerances[name]
        row["passed"] = row["max_absolute_error"] <= tolerances[name]
    return {
        "passed": all(row["passed"] for row in errors.values()),
        "properties": errors,
    }


def _run(args):
    tolerances = {name: getattr(args, f"{name}_atol") for name in TOLERANCES}
    report = {
        "passed": False,
        "requested_modes": args.modes,
        "configuration": vars(args).copy(),
        "torch_version": str(torch.__version__),
        "kernel_environment": {
            k: v for k, v in os.environ.items() if k.startswith("FAIRCHEM_XPU_")
        },
        "modes": {},
        "comparisons": {},
        "failures": [],
    }
    try:
        # Resolve once so all workers, including registered checkpoints with
        # companion atomic references, receive identical inputs.
        checkpoint = resolve_checkpoint(args.checkpoint)
        report["checkpoint_path"] = str(checkpoint.path)
        atoms, validation, source, momentum_source = _inputs(args)
        report["inputs"] = {
            "validation_source": source,
            "initial_momenta": momentum_source,
        }
        structures = {"md": atoms, "validation": validation}
        for phase, structure in structures.items():
            report["inputs"][phase] = {
                "natoms": len(structure),
                "formula": structure.get_chemical_formula(),
                "sha256": hashlib.sha256(encode(structure).encode()).hexdigest(),
            }
        reference = {}
        for mode in args.modes:
            result = report["modes"][mode] = {}
            for phase, structure in structures.items():
                try:
                    # A separate process for the small-cell Hessian avoids both
                    # stale fixed-composition weights and perturbing MD allocator peaks.
                    with ProcessPoolExecutor(
                        max_workers=1, mp_context=multiprocessing.get_context("spawn")
                    ) as executor:
                        summary, values = executor.submit(
                            _worker, phase, mode, args, checkpoint, structure
                        ).result()
                    result[phase] = summary
                    if mode == "off":
                        reference[phase] = values
                    elif phase in reference:
                        comparison = _parity(reference[phase], values, tolerances)
                        if phase == "md":
                            baseline = report["modes"]["off"]["md"]
                            comparison["baseline_over_candidate_mean_step_time"] = (
                                baseline["step_mean_ms"] / summary["step_mean_ms"]
                            )
                            if (
                                summary["allocator_windows"]["steady"]["after"]
                                is not None
                            ):
                                comparison["steady_peak_change_bytes"] = {
                                    key: summary["allocator_windows"]["steady"][
                                        "after"
                                    ][key]
                                    - baseline["allocator_windows"]["steady"]["after"][
                                        key
                                    ]
                                    for key in (
                                        "peak_allocated_bytes",
                                        "peak_reserved_bytes",
                                    )
                                }
                        report["comparisons"].setdefault(mode, {})[phase] = comparison
                        if not comparison["passed"]:
                            report["failures"].append(
                                f"{mode}/{phase}: numerical tolerance exceeded"
                            )
                except Exception as exc:
                    report["failures"].append(
                        f"{mode}/{phase}: {type(exc).__name__}: {exc}"
                    )
        report["passed"] = not report["failures"]
    except Exception as exc:
        report["failures"].append(f"{type(exc).__name__}: {exc}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Registered model name or local checkpoint path",
    )
    parser.add_argument(
        "--structure", help="First ASE frame, default 64-atom periodic silicon"
    )
    parser.add_argument(
        "--validation-structure",
        help="Small periodic ASE structure for the full Hessian (at most 32 atoms)",
    )
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--task", default="omat")
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    parser.add_argument(
        "--baseline-backend",
        choices=("general", "umas_fast_portable"),
        default="general",
        help="off mode uses the standard XPU general backend by default; choose umas_fast_portable to measure the lookup change alone",
    )
    parser.add_argument("--intervals", type=int, default=1024)
    parser.add_argument("--max-bytes", type=int, default=256 * 2**20)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument(
        "--temperature",
        type=float,
        default=300.0,
        help="K, for structures without momenta",
    )
    parser.add_argument("--timestep-fs", type=float, default=0.5)
    parser.add_argument(
        "--stress",
        action="store_true",
        help="Also evaluate stress at every MD force call",
    )
    for name, tolerance in TOLERANCES.items():
        parser.add_argument(f"--{name}-atol", type=float, default=tolerance)
    parser.add_argument("--output", default="quintic-radial-benchmark.json")
    args = parser.parse_args(argv)
    if (
        args.modes[0] != "off"
        or len(set(args.modes)) != len(args.modes)
        or len(args.modes) < 2
    ):
        parser.error("Select off first and one or both distinct candidate modes")
    if parse_device(args.device).type not in ("cpu", "xpu"):
        parser.error("Expected a CPU or Intel XPU device")
    if (
        args.steps < 1
        or args.warmup < 0
        or args.intervals < 1
        or args.max_bytes < 1
        or args.seed < 0
        or not math.isfinite(args.temperature)
        or args.temperature < 0
        or not math.isfinite(args.timestep_fs)
        or args.timestep_fs <= 0
        or any(
            not math.isfinite(getattr(args, f"{k}_atol"))
            or getattr(args, f"{k}_atol") < 0
            for k in TOLERANCES
        )
    ):
        parser.error("Invalid simulation, table or tolerance setting")
    report = _run(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
