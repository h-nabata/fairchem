"""Disassemble the UMA-S Wigner kernels offline for Arc Pro B70.

With Intel Triton 3.9 and ocloc on PATH, run from a source checkout::

    TRITON_INTEL_FAST_MATH=0 python benchmarks/xeuma/wigner_isa.py --sweep > isa.csv
    TRITON_INTEL_FAST_MATH=0 python benchmarks/xeuma/wigner_isa.py --xe > xe.csv

Uses a recorded B70 compiler target. The instruction counts are static per
kernel binary. They do not include execution frequency, memory traffic or time.
The live driver may select other GRFs or compile a different binary.
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from fairchem.core.models.uma.nn.xpu_compiled_consumer import (
    _edge_slabs,
    _edge_slabs_adjoint,
    _fma_options,
    _xe_scatter_adjoint,
)
from fairchem.core.models.uma.nn.xpu_compiled_producer import (
    _producer_block,
    _xe_producer_adjoint,
)
from fairchem.core.models.uma.nn.xpu_so2 import _xe_so2_mm
from fairchem.core.models.uma.nn.xpu_so2_gate import _gate_backward, _gate_forward
from fairchem.core.models.uma.nn.xpu_wigner_kernels import _require_strict_math

# Compiler properties from the fork's B70 Triton cache, driver 1.17.39395+13.
# Including the already-resolved extensions avoids a live Level Zero query.
_TARGET = GPUTarget(
    "xpu",
    {
        "name": "Intel(R) Arc(TM) Pro B70 Graphics",
        "architecture": 21483225088,
        "device_id": 0xE223,
        "arch": "bmg",
        "platform_name": "Intel(R) oneAPI Unified Runtime over Level-Zero V2",
        "vendor": "Intel(R) Corporation",
        "version": "20.2.0",
        "driver_version": "1.17.39395+13",
        "gpu_eu_count": 256,
        "gpu_subslice_count": 32,
        "local_mem_size": 131072,
        "max_num_sub_groups": 64,
        "max_work_group_size": 1024,
        "sub_group_sizes": [16, 32],
        "core_clock_rate": 2800000,
        "has_fp64": True,
        "has_subgroup_matrix_multiply_accumulate": True,
        "has_2d_block_io": True,
        "has_bfloat16_conversion": True,
        "__intel_already_queried_extensions__": True,
    },
    32,
)
_DEVICE = "bmg-g31"


def _variants(sweep):
    # C=128 and 16-byte aligned pointers. E stays dynamic as in the launcher.
    yield _edge_slabs, 4, dict(C=128, BLOCK=128)
    yield _edge_slabs_adjoint, 4, dict(C=128, BLOCK=128, EDGE_TILE=8)
    for backward in (False, True):
        for degree, start, width, offset in ((0, 0, 1, 0), (1, 1, 3, 1), (2, 4, 5, 10)):
            warps = [1] if backward else [2]
            if sweep and backward and degree:
                warps.extend((2, 4))
            for count in warps:
                yield (
                    _producer_block,
                    count,
                    dict(
                        DEGREE=degree,
                        START=start,
                        WIDTH=width,
                        OFFSET=offset,
                        ROWS=triton.next_power_of_2(width),
                        C=128,
                        BLOCK=256,
                        BACKWARD=backward,
                    ),
                )


def _xe_variants():
    # The m=0 bias is an FP32 pointer for the fused SO(2) gate.
    yield _gate_forward, 4, dict(BLOCK=128)
    yield _gate_backward, 4, dict(BLOCK=128)
    yield _xe_scatter_adjoint, 1, {}
    for degree, start, width, offset in ((0, 0, 1, 0), (1, 1, 3, 1), (2, 4, 5, 10)):
        yield (
            _xe_producer_adjoint,
            (1, 2, 4)[degree],
            dict(DEGREE=degree, START=start, WIDTH=width, OFFSET=offset),
        )
    for k, n in ((512, 256), (256, 128), (256, 256), (128, 128)):
        for adjoint in (False, True):
            yield (
                _xe_so2_mm,
                4,
                dict(
                    K=n if adjoint else k,
                    N=k if adjoint else n,
                    ADJOINT=adjoint,
                    WIDE=False,
                    BLOCK_M=32,
                    BLOCK_N=32,
                    BLOCK_K=8,
                ),
            )


def _compile(fn, warps, constants, mode, grf_mode):
    options = _fma_options(mode)
    explicit = options.pop("EXPLICIT_FMA")
    if "EXPLICIT_FMA" in fn.arg_names:
        constants = {**constants, "EXPLICIT_FMA": explicit}
    if fn is _xe_so2_mm:
        options["num_stages"] = 1
    signature = {}
    attrs = {}
    for index, name in enumerate(fn.arg_names):
        if name in constants:
            signature[name] = "constexpr"
        elif name == "row_stride":
            signature[name] = "i32"
            attrs[(index,)] = [["tt.divisibility", 16]]
        elif name in ("INDEX_STRIDE", "edges"):
            signature[name] = "i32"
        else:
            signature[name] = "*i64" if name == "INDEX" else "*fp32"
            attrs[(index,)] = [["tt.divisibility", 16]]
    src = ASTSource(fn, signature, constants, attrs)
    return triton.compile(
        src,
        target=_TARGET,
        options={"num_warps": warps, "grf_mode": grf_mode, **options},
    )


def _ocloc(*args, cwd=None):
    result = subprocess.run(
        ["ocloc", *args],
        cwd=cwd,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if result.returncode:
        raise RuntimeError(result.stdout)
    return result.stdout.strip()


def _inspect(kernel):
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        (work / "kernel.spv").write_bytes(kernel.asm["spv"])
        _ocloc(
            "compile",
            "-file",
            "kernel.spv",
            "-o",
            "kernel.bin",
            "-spirv_input",
            "-device",
            _DEVICE,
            "-options",
            kernel.metadata.build_flags.strip(),
            cwd=work,
        )
        _ocloc("disasm", "-file", "kernel.bin", "-device", _DEVICE, cwd=work)
        dump = work / "dump"
        info = (dump / ".ze_info").read_text()
        (assembly,) = dump.glob(".text.*.asm")
        # Filter on FP32 destination to exclude integer MADs in address arithmetic.
        ops = Counter(
            re.findall(
                r"\b(add|mul|mad)\s+\(\d+\|M\d+\)\s+\S+:f\b", assembly.read_text()
            )
        )
        if not ops:
            raise RuntimeError("No FP32 arithmetic found in the kernel disassembly")
        fields = dict(re.findall(r"\b(simd_size|grf_count|spill_size):\s+(\d+)", info))
        return {
            "simd": fields["simd_size"],
            "grf": fields["grf_count"],
            "spill_bytes_per_thread": fields.get("spill_size", 0),
            "add_f32": ops["add"],
            "mul_f32": ops["mul"],
            "mad_f32": ops["mad"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="also vary GRFs and producer adjoint subgroup counts",
    )
    parser.add_argument(
        "--xe",
        action="store_true",
        help="include the specialized Wigner and SO(2) kernels at production settings",
    )
    args = parser.parse_args()
    _require_strict_math()
    version = _ocloc("--version")
    rows = []
    grf_variants = ("default", "256") if args.sweep else ("default",)
    with triton.knobs.intel.scope():
        triton.knobs.intel.device_arch = "bmg"
        for fn, warps, constants in _variants(args.sweep):
            for mode in ("off", "on", "explicit"):
                rows.extend(
                    {
                        "triton": triton.__version__,
                        "ocloc": version,
                        "target": _DEVICE,
                        "kernel": fn.__name__,
                        "channels": constants["C"],
                        "degree": constants.get("DEGREE", ""),
                        "backward": constants.get(
                            "BACKWARD", fn is _edge_slabs_adjoint
                        ),
                        "num_warps": warps,
                        "grf_mode": grf_mode,
                        "fma": mode,
                        **_inspect(_compile(fn, warps, constants, mode, grf_mode)),
                    }
                    for grf_mode in grf_variants
                )
        if args.xe:
            for fn, warps, constants in _xe_variants():
                gemm = fn is _xe_so2_mm
                grf = "256" if gemm else "default"
                rows.append(
                    dict(
                        triton=triton.__version__,
                        ocloc=version,
                        target=_DEVICE,
                        kernel=fn.__name__,
                        channels="" if gemm else 128,
                        degree=constants.get("DEGREE", ""),
                        backward=constants.get("ADJOINT", fn is not _gate_forward),
                        num_warps=warps,
                        grf_mode=grf,
                        fma="off",
                        **_inspect(_compile(fn, warps, constants, "off", grf)),
                        K=constants.get("K", ""),
                        N=constants.get("N", ""),
                    )
                )
            for row in rows:
                row.setdefault("K", "")
                row.setdefault("N", "")
    output = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    output.writeheader()
    output.writerows(rows)


if __name__ == "__main__":
    main()
