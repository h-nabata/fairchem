"""Run paired, process-isolated UMA-S FP32 measurements across ASE structures."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def cases(args):
    yield "water", "water"
    yield "ammonia", "ammonia"
    yield "benzene", "benzene"
    for n in (8, 64, 216, 1000):
        yield f"si{n}", f"si{n}"
    for name in ("rubrene", "valinomycin", "cpp"):
        if path := getattr(args, name):
            yield name, str(path)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cpp", type=Path, required=True)
    parser.add_argument("--rubrene", type=Path)
    parser.add_argument("--valinomycin", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "xpu:0"), default="cpu")
    parser.add_argument("--baseline-src", type=Path, help="original fork src/ for CPU")
    parser.add_argument(
        "--backend", choices=("shared", "checked", "graph"), default="shared"
    )
    parser.add_argument("--fma", choices=("off", "on", "explicit"), default="off")
    args = parser.parse_args()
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
    args.out.mkdir(parents=True, exist_ok=False)
    summary = {}
    for label, structure in cases(args):
        periodic = label.startswith("si")
        warmup, repeats = (4, 30)
        if cpu:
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


if __name__ == "__main__":
    main()
