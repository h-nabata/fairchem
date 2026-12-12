"""Run paired, process-isolated UMA-S FP32 measurements across ASE structures."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

MEDIUM = {
    "benzene36": 36,
    "c60": 60,
    "si64": 64,
    "rubrene": 70,
    "c120": 120,
    "valinomycin": 168,
    "si216": 216,
    "nacl288": 288,
}
LEGACY = (
    "water",
    "ammonia",
    "benzene",
    "si8",
    "si64",
    "si216",
    "si1000",
    "rubrene",
    "valinomycin",
    "cpp",
)


def cases(args):
    for label in MEDIUM if args.suite == "medium" else LEGACY:
        if label in ("rubrene", "valinomycin", "cpp"):
            path = getattr(args, label)
            if path is None:
                continue
            if args.suite == "medium":
                from ase.io import read

                frame = read(path)
                if len(frame) != MEDIUM[label] or frame.pbc.any():
                    raise ValueError(
                        f"{label} requires a nonperiodic {MEDIUM[label]}-atom structure"
                    )
            structure = str(path.resolve())
        else:
            structure = label
        yield label, structure, label.startswith(("si", "nacl"))


def medium_metrics(summary):
    # Give each structure one vote, independent of its cost or sample count.
    ratios = {}
    for label, row in summary.items():
        n = row["contract"]["natoms"]
        if not 30 <= n <= 300 or MEDIUM.get(label) != n:
            raise ValueError(f"Unexpected medium system {label} ({n} atoms)")
        ratios[label] = row["speedup"]
    return {
        "systems": list(ratios),
        "geometric_mean_speedup": statistics.geometric_mean(ratios.values()),
        "minimum_speedup": min(ratios.values()),
        "slower_systems": [label for label, ratio in ratios.items() if ratio < 1],
    }


def summarize(before, after):
    if (
        before["contract"] != after["contract"]
        or before["precision"] != "fp32"
        or after["precision"] != "fp32"
        or not after["within_A_limits"]
        or before["device"] != after["device"]
        or before["threads"] != after["threads"]
        or before["compile"] != after["compile"]
        or before["edge_chunk_size"] != after["edge_chunk_size"]
        or before["neighbor_skin"] != after["neighbor_skin"]
    ):
        raise ValueError("Inconsistent measurements or excessive numerical error")
    return {
        "contract": before["contract"],
        "reference_ms": before["samples_ms"],
        "candidate_ms": after["samples_ms"],
        "reference_median_ms": before["median_ms"],
        "candidate_median_ms": after["median_ms"],
        "reference_p95_ms": before["p95_ms"],
        "candidate_p95_ms": after["p95_ms"],
        "speedup": before["median_ms"] / after["median_ms"],
        "reference_rss_bytes": before["process_peak_rss_bytes"],
        "candidate_rss_bytes": after["process_peak_rss_bytes"],
        "max_abs_error": after["max_abs_error"],
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--suite",
        choices=("medium", "legacy"),
        help="30 to 300 atoms by default, or the original size sweep with --cpp",
    )
    parser.add_argument("--cpp", type=Path, help="CPP input for the legacy sweep")
    parser.add_argument("--rubrene", type=Path)
    parser.add_argument("--valinomycin", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "xpu:0"), default="cpu")
    parser.add_argument("--baseline-src", type=Path, help="original fork src/ for CPU")
    parser.add_argument(
        "--backend", choices=("shared", "checked", "graph"), default="shared"
    )
    parser.add_argument("--fma", choices=("off", "on", "explicit"), default="off")
    args = parser.parse_args(argv)
    if args.suite is None:
        args.suite = "legacy" if args.cpp else "medium"
    if (args.suite == "legacy") != (args.cpp is not None):
        parser.error("--cpp is required for legacy and excluded from medium")
    cpu = args.device == "cpu"
    if cpu:
        if (
            not args.baseline_src
            or not (args.baseline_src / "fairchem/core/__init__.py").is_file()
        ):
            parser.error(
                "CPU comparisons require --baseline-src pointing to a fork checkout"
            )
        if args.fma != "off" or args.backend != "shared":
            parser.error("the kernel options are XPU-only")
    elif args.baseline_src or (args.backend == "graph" and args.fma != "off"):
        parser.error("XPU comparisons use checked as reference, graph requires FMA off")
    return args


def main():
    args = parse_args()
    cpu = args.device == "cpu"
    inputs = list(cases(args))
    args.out.mkdir(parents=True, exist_ok=False)
    summary = {}
    for label, structure, periodic in inputs:
        warmup, repeats = (4, 30)
        if cpu and args.suite == "medium":
            warmup, repeats = (2, 7)
        elif cpu:
            warmup, repeats = {
                "cpp": (1, 4),
                "si216": (1, 4),
                "si1000": (1, 3),
                "valinomycin": (1, 5),
                "rubrene": (2, 7),
                "si64": (2, 7),
                "si8": (2, 7),
            }.get(label, (2, 51))
        common = [
            sys.executable,
            "-m",
            "benchmarks.xeuma.bench",
            "--model",
            str(args.model),
            "--device",
            args.device,
            "--structure",
            structure,
            "--task",
            "omat" if periodic else "omol",
            "--properties",
            "efs" if periodic else "ef",
            "--seed",
            str(7104 - warmup),
            "--warmup",
            str(warmup),
            "--repeats",
            str(repeats),
        ]
        if label == "cpp":
            common += ["--edge-chunk-size", "1056"]
        if not cpu:
            common.append("--compile")
        baseline = args.out / f"reference-{label}"
        candidate = args.out / f"candidate-{label}"
        env = os.environ.copy()
        if cpu:
            src = str(args.baseline_src.resolve())
            env["PYTHONPATH"] = os.pathsep.join([src, env.get("PYTHONPATH", "")])
            env["XEUMA_EXPECT_SOURCE"] = src
        else:
            env["FAIRCHEM_XPU_WIGNER_GRFS"] = "auto"
        subprocess.run(
            [
                *common,
                "--backend",
                "fork" if cpu else "checked",
                "--out",
                str(baseline),
            ],
            check=True,
            env=env,
        )
        subprocess.run(
            [
                *common,
                "--backend",
                "auto" if cpu else args.backend,
                "--fma",
                args.fma,
                "--reference",
                str(baseline / "values.npz"),
                "--out",
                str(candidate),
            ],
            check=True,
        )
        summary[label] = summarize(
            json.loads((baseline / "bench.json").read_text()),
            json.loads((candidate / "bench.json").read_text()),
        )
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.suite == "medium":
        metrics = medium_metrics(summary)
        (args.out / "medium.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
