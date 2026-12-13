"""Measure one isolated XeUMA configuration with optional paired accuracy checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ase.build import bulk, molecule
from ase.io import read

LIMITS = {"energy": 1e-5, "forces": 1e-4, "stress": 1e-5, "hessian": 1e-3}
PROPERTIES = {
    "e": ("energy",),
    "ef": ("forces", "energy"),
    "efs": ("stress", "forces", "energy"),
    "hessian": ("hessian",),
}


def _digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


_CELLS = {f"si{8 * n**3}": ("Si", "diamond", 5.43, (n,) * 3) for n in range(1, 6)}
_CELLS["nacl288"] = ("NaCl", "rocksalt", 5.64, (3, 3, 4))
_MOLECULES = {
    "water": ("H2O", 1, 0.0),
    "ammonia": ("NH3", 1, 0.0),
    "benzene": ("C6H6", 1, 0.0),
    "benzene36": ("C6H6", 3, 3.6),
    "c60": ("C60", 1, 0.0),
    "c120": ("C60", 2, 10.2),
}
_BUILTIN = {*_CELLS, *_MOLECULES}


def _input(name):
    if name in _CELLS:
        formula, lattice, a, repeats = _CELLS[name]
        atoms = bulk(formula, lattice, a=a, cubic=True).repeat(repeats)
        atoms.positions[0, 0] += 0.04
    elif name in _MOLECULES:
        formula, count, spacing = _MOLECULES[name]
        atoms = molecule(formula)
        for i in range(1, count):
            layer = molecule(formula)
            layer.translate([0.4 * i, 0.0, spacing * i])
            atoms += layer
        atoms.positions[1] += [0.023, -0.004, 0.011]
    else:
        atoms = read(name)
    return atoms


def compare(values, reference, natoms):
    errors = {}
    for key, actual in values.items():
        expected = reference[key]
        if actual.shape != expected.shape or not np.isfinite(expected).all():
            raise ValueError(f"incompatible reference for {key}")
        errors[key] = float(np.max(np.abs(actual.astype(float) - expected)))
    if "energy" in errors:
        errors["energy"] /= natoms
    return {
        "max_abs_error": errors,
        "within_A_limits": all(v <= LIMITS[k] for k, v in errors.items()),
    }


def run(args):
    xe_kernels = getattr(args, "xe_kernels", None)
    so2_fusion = getattr(args, "so2_fusion", None)
    so2_prepack = getattr(args, "so2_prepack", None)
    if args.backend == "fork" and so2_prepack:
        raise ValueError("fork does not support --so2-prepack")
    if args.backend == "fork" and so2_fusion:
        raise ValueError("fork does not support --so2-fusion")
    if args.backend == "fork" and xe_kernels not in (None, "off"):
        raise ValueError("fork only supports --xe-kernels off")
    device = torch.device(args.device)
    xpu = device.type == "xpu"
    if xpu and torch.xpu.device_count() != 1:
        raise RuntimeError("isolate one idle XPU for this benchmark")
    if args.warmup < 1 or args.repeats < 1:
        raise ValueError("warmup and repeats must be positive")
    atoms = _input(args.structure)
    if args.task == "omol":
        atoms.info.setdefault("charge", 0)
        if "spin_multiplicity" not in atoms.info:
            atoms.info.setdefault("spin", 1)
    props = PROPERTIES[args.properties]
    contract = {
        "model_sha256": _digest(args.model),
        "input_sha256": (
            _digest(Path(args.structure))
            if args.structure not in _BUILTIN
            else hashlib.sha256(
                b"".join(
                    getattr(atoms, attr).tobytes()
                    for attr in ("numbers", "positions", "pbc")
                )
                + atoms.cell.array.tobytes()
            ).hexdigest()
        ),
        "task": args.task,
        "natoms": len(atoms),
        "properties": list(props),
        "seeds": list(
            range(args.seed + args.warmup, args.seed + args.warmup + args.repeats)
        ),
    }

    def sync():
        if xpu:
            torch.xpu.synchronize(device)

    t0 = perf_counter()
    if args.backend == "fork":
        # This CLI can run against the unmodified fork by putting that
        # checkout's src/ first on PYTHONPATH, without importing xeuma.
        from dataclasses import replace

        from fairchem.core import FAIRChemCalculator
        from fairchem.core.calculate import pretrained_mlip
        from fairchem.core.units.mlip_unit.api.inference import (
            inference_settings_high_precision,
        )

        if (source := os.getenv("XEUMA_EXPECT_SOURCE")) and (
            not Path(pretrained_mlip.__file__)
            .resolve()
            .is_relative_to(Path(source).resolve())
        ):
            raise RuntimeError(
                "Imported fairchem outside the requested baseline checkout"
            )
        if (
            args.precision != "fp32"
            or args.edge_tile is not None
            or args.fma != "off"
            or args.three_m
            or args.recompute != "none"
        ):
            raise ValueError("fork is the untiled FP32 reference")
        settings = replace(
            inference_settings_high_precision(),
            execution_mode="umas_fast_portable",
            compile=args.compile,
            edge_chunk_size=args.edge_chunk_size,
            neighbor_skin=args.neighbor_skin,
            predict_untrained_hessian={args.task} if "hessian" in props else set(),
            hessian_vmap="hessian" not in props,
        )
        unit = pretrained_mlip.get_predict_unit(
            str(args.model), device=str(device), inference_settings=settings, workers=1
        )
        calc = FAIRChemCalculator(unit, task_name=args.task)
    else:
        from xeuma import XeUMACalculator

        # Keep the checkout's own default, including older calculators that
        # predate this keyword, when the benchmark specifies no policy.
        kernel_options = {} if xe_kernels is None else {"xe_kernels": xe_kernels}
        if so2_prepack is not None:
            kernel_options["so2_prepack"] = so2_prepack
        if so2_fusion is not None:
            kernel_options["so2_fusion"] = so2_fusion
        calc = XeUMACalculator(
            model=args.model,
            device=str(device),
            task_name=args.task,
            backend=args.backend,
            compile=args.compile,
            precision=args.precision,
            three_m=args.three_m,
            fma=args.fma,
            edge_chunk_size=args.edge_chunk_size,
            neighbor_skin=args.neighbor_skin,
            hessian="hessian" in props,
            joint_forces=False,
            edge_tile=args.edge_tile,
            recompute=args.recompute,
            **kernel_options,
        )
    atoms.calc = calc
    sync()
    load_s = perf_counter() - t0

    def evaluate():
        # One call even for stress. Only read values from that invocation.
        calc.calculate(atoms, properties=props)
        return {k: calc.results[k] for k in props}

    samples = []
    checks = []
    outputs = {key: [] for key in props}
    for i in range(args.warmup + args.repeats):
        calc.reset()
        torch.manual_seed(args.seed + i)
        if xpu and i == args.warmup:
            torch.xpu.reset_peak_memory_stats(device)
        sync()
        start = perf_counter()
        if args.properties == "ef":
            # Reproduce PR 15: force first, cached energy second.
            result = {
                "forces": atoms.get_forces(),
                "energy": atoms.get_potential_energy(),
            }
        else:
            result = evaluate()
        sync()
        samples.append(1000 * (perf_counter() - start))
        if not all(np.isfinite(v).all() for v in result.values()):
            raise FloatingPointError("non-finite model result")
        if i >= args.warmup:
            checks.append(getattr(calc, "last_validation", {}))
            for key in props:
                outputs[key].append(result[key])

    values = {key: np.asarray(items) for key, items in outputs.items()}
    times = samples[args.warmup :]
    report = {
        "contract": contract,
        "torch": str(torch.__version__),
        "device": str(device),
        "threads": torch.get_num_threads(),
        "backend": getattr(calc, "backend", "fork"),
        "xe_kernels": getattr(calc, "xe_kernels", "off"),
        "so2_fusion": getattr(calc, "so2_fusion", False),
        "so2_prepack": getattr(calc, "so2_prepack", False),
        "last_xe_calls": dict(getattr(calc, "last_xe_calls", {})),
        "precision": args.precision,
        "compile": args.compile,
        "edge_chunk_size": args.edge_chunk_size,
        "neighbor_skin": args.neighbor_skin,
        "edge_tile": getattr(calc, "edge_tile", args.edge_tile),
        "recompute": args.recompute,
        "fma": args.fma,
        "grfs": os.environ.get("FAIRCHEM_XPU_WIGNER_GRFS", "auto"),
        "three_m": args.three_m,
        "load_s": load_s,
        "warmup_ms": samples[: args.warmup],
        "samples_ms": times,
        "median_ms": statistics.median(times),
        "p95_ms": float(np.percentile(times, 95)),
        "wigner_validation": checks,
        "graph_blocks_including_warmup": calc.graph_counts()
        if args.backend != "fork"
        else {},
    }
    if xpu:
        report.update(
            gpu=torch.xpu.get_device_name(device),
            peak_allocated_bytes=torch.xpu.max_memory_allocated(device),
            peak_reserved_bytes=torch.xpu.max_memory_reserved(device),
        )
    if sys.platform.startswith("linux"):
        import resource

        report["process_peak_rss_bytes"] = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        )
    if args.reference:
        with np.load(args.reference, allow_pickle=False) as ref:
            if json.loads(str(ref["contract"])) != contract:
                raise ValueError(
                    "reference must match checkpoint, structure, task, outputs and seeds"
                )
            report.update(compare(values, ref, len(atoms)))
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        args.out / "values.npz", **values, contract=json.dumps(contract)
    )
    if args.profile:
        from benchmarks.xeuma.sync_audit import profile_once

        calc.reset()
        torch.manual_seed(args.seed + args.warmup)
        profile = profile_once(evaluate, device, trace_path=args.out / "trace.json.gz")
        (args.out / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    (args.out / "bench.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(report, allow_nan=False), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, required=True, help="trusted local UMA checkpoint"
    )
    parser.add_argument(
        "--structure",
        default="c60",
        help=f"{', '.join(sorted(_BUILTIN))} or ASE file (default: c60)",
    )
    parser.add_argument("--task", default="omol")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--properties", choices=PROPERTIES, default="ef")
    parser.add_argument("--backend", default="auto")
    parser.add_argument(
        "--xe-kernels",
        choices=("off", "so2", "wigner", "all", "auto"),
        help="Xe kernel policy (default follows the calculator)",
    )
    parser.add_argument(
        "--so2-fusion",
        action=argparse.BooleanOptionalAction,
        help="Override automatic fusion of the SO(2) projection bias and inter-layer gate",
    )
    parser.add_argument(
        "--so2-prepack",
        action=argparse.BooleanOptionalAction,
        help="Reuse frozen FP32 SO(2) GEMM operands on the Xe Wigner path",
    )
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--edge-chunk-size", type=int)
    parser.add_argument("--edge-tile", type=int)
    parser.add_argument(
        "--recompute", choices=("none", "alternate", "all"), default="none"
    )
    parser.add_argument("--neighbor-skin", type=float, default=0)
    parser.add_argument("--three-m", action="store_true")
    parser.add_argument("--fma", choices=("off", "on", "explicit"), default="off")
    parser.add_argument("--seed", type=int, default=7100)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="paired run's values.npz")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")
    report = run(args)
    if report.get("within_A_limits") is False:
        raise SystemExit("outside provisional A limits")
    if (
        report["backend"] == "graph"
        and not report["graph_blocks_including_warmup"]["replay_count"]
    ):
        raise SystemExit("no XPU block replay observed")
    if (
        report["backend"] == "shared"
        and args.properties != "hessian"
        and any(not row["hits"] for row in report["wigner_validation"])
    ):
        raise SystemExit("shared validation was not exercised")


if __name__ == "__main__":
    main()
