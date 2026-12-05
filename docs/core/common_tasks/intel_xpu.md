# Experimental Intel XPU inference

This branch adds single-device UMA inference through PyTorch's native `xpu`
backend, with strict FP32 and an opt-in FP64 preset. The [XPU audit](intel_xpu_reaudit_20261122.md)
reports isolated CPU and hardware measurements with their test conditions.
For the optional compiled FP32 Wigner operations and gradient paths, see the
[Series A guide](intel_xpu_series_a.md#compiled-fp32-wigner-operations-on-intel-xpu).

## Environment

Intel lists Arc Pro B70 with Ubuntu 24.04/26.04 in its
[PyTorch prerequisites](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-15.html).
The documented current combination is PyTorch 2.15 and OMIX 0.4.0. Consult the
[OMIX installation guide](https://dgpu-docs.intel.com/installation-guides/installing-omix.html)
for the exact supported OS revisions and driver packages. Ubuntu 26.10 is not
listed in that matrix. Do not replace a working system driver merely to install
this Python package.

Use an isolated environment. The XPU wheel supplies its Python runtime
dependencies; Intel advises against sourcing `oneapi/setvars.sh` when using
prebuilt wheels because it can introduce version conflicts. IPEX is not
required. From this repository:

```bash
UV_PROJECT_ENVIRONMENT="$PWD/.venv-xpu" uv sync --locked --project packages/fairchem-core-xpu --python 3.12
.venv-xpu/bin/python -c 'import torch; print(torch.__version__, torch.xpu.is_available())'
```

The Intel-only package uses the same source tree and import names as
`fairchem-core`. Its metadata pins the XPU build of PyTorch and moves CUDA
graph v3, NVIDIA D3 and Nitro dependencies into the optional `nvidia` extra.
The Intel and NumPy 1.26 wheels carry `xpu` and `numpy126` PEP 440 local
version identifiers. All three dependency variants can share a wheelhouse. Specify the exact local version or wheel path
when selecting between artifacts from that directory. Regression CLI outputs
can be redirected with `FAIRCHEM_REGRESSION_ROOT`. Installed wheels outside
a checkout default to `$XDG_STATE_HOME/fairchem/regression` (normally
`~/.local/state/fairchem/regression`); Git-based Slurm campaigns still require
a checkout.

Use a separate environment for each build. The regular package still installs
its CUDA dependencies. Its default uv group remains `cu130`; select
`--no-default-groups --group xpu` on the regular project if you also need
the standard dependency set with Intel PyTorch. A lock in either project
applies to that specific project.

## FP32 calculation

After obtaining access to the [UMA checkpoints](https://huggingface.co/facebook/UMA)
and authenticating with the Hugging Face CLI, run:

```python
from ase.build import molecule

from fairchem.core import FAIRChemCalculator, pretrained_mlip

predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p2p1",
    device="xpu:0",
    inference_settings="xpu",
)
atoms = molecule("H2O")
atoms.info.update(charge=0, spin_multiplicity=1)
atoms.calc = FAIRChemCalculator(predictor, task_name="omol")
print(atoms.get_potential_energy())
print(atoms.get_forces())
```

For OMol, `spin_multiplicity` is $2S+1$. Use 1 for a singlet and 3 for a
triplet. The legacy key `spin` remains supported. If both are supplied,
their integer values must agree.

The `xpu` preset uses the general PyTorch backend, internal neighbor graph v2,
FP32 parameters, no TF32, no Nitro and eager execution. It merges the linear
experts for repeated evaluation of a fixed composition/task/charge/spin;
the existing consistency checks restore the unmerged path if those inputs
change. This avoids repeatedly evaluating all experts, but a B70 speedup has
not been measured. `device="xpu:1"` selects a second Intel GPU explicitly.

CUDA Nitro, `umas_fast_gpu`, graph v3, TF32 and multi-worker graph parallelism
are outside this implementation. Unsupported XPU settings raise an error.
If XPU is unavailable, an explicit XPU request raises an error instead of
silently running on the CPU. On a mixed NVIDIA/Intel host, explicitly select
`xpu:0`: automatic device selection retains CUDA preference.
Explicit XPU availability, ordinal and parallel-worker checks run before the
public pretrained loader downloads a checkpoint.

Do not wrap conservative UMA calculations in `torch.inference_mode()`: forces,
stress and Hessians require autograd. The predictor rejects that context before
preparing the model. An outer `torch.no_grad()` context is supported because the
conservative prediction section explicitly enables gradients and then restores
the caller's state.

FP32 here describes the network's base precision. UMA accumulates system
energies and virial terms in FP64. The fork also computes each structure's
charge and spin channel corrections in FP64 before returning the corrected
channels in the network dtype. This reduces accumulation error when a
periodic cell is replicated many times. The
validation script probes FP64 `index_add` and its backward operation as well
as reporting the device's `has_fp64` property when available.
Wrapped periodic graphs use physical lattice images and the original Cartesian endpoints for edge geometry.
Large image translations use FP64 on XPU devices that report `has_fp64`, with a CPU fallback.
Images beyond the consecutive-integer range of FP64 use local integer differences to preserve short bonds.

MoLE merging now preserves the loaded parameter and buffer dtypes, including
mixed FP32/FP64 buffers. Synthetic CPU FP64 merged/unmerged calculations are
covered by regression tests. Select `inference_settings="xpu-fp64"` to run the network in double precision.
The loader checks the required device operations. For each checkpoint and
driver, compare energy, forces and stress against a CPU FP64 reference before
using this mode for production calculations.

## Optional quintic radial tables for UMA-S

For repeated MD evaluations of a frozen UMA-S checkpoint, the portable
FP32 backend can replace the hidden part of the message-passing radial MLPs
with a lookup for each layer and ordered element pair. For example, a Pd→O
edge and an O→Pd edge use separate tables. The initial edge-degree MLP and
the final learned linear projections still run. This extends radial
tabulation to the learned hidden features, following the idea in
[JET-MLIPs](https://arxiv.org/abs/2611.31865).

```python
from dataclasses import replace

from fairchem.core import pretrained_mlip
from fairchem.core.units.mlip_unit.api.inference import inference_settings_xpu

settings = replace(
    inference_settings_xpu(),
    execution_mode="umas_fast_portable",
    quintic_radial_mode="table",
    quintic_radial_intervals=1024,
)
predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p2", device="xpu:0", inference_settings=settings
)
```

| `quintic_radial_mode` | Evaluation |
| --- | --- |
| `"off"` (default) | Evaluate the learned radial MLP directly. |
| `"table"` | Evaluate the piecewise polynomial with PyTorch and differentiate it with autograd. |
| `"fused"` | Use Intel Triton for lookup and for the usual force/stress backward pass. Curvature requests use a differentiable polynomial adjoint. |

The table builder fits values and first and second distance derivatives at
both ends of each interval in FP64, then stores six FP32 coefficients per
hidden channel. In exact arithmetic the polynomial is twice continuously
differentiable. Rounding the coefficients introduces a small numerical
error, so check forces, stress and Hessians against `"off"` for the intended
checkpoint. At 1,024 intervals and 128 hidden channels, the coefficients
occupy 3 MiB per layer per ordered pair. `quintic_radial_max_bytes` defaults
to 256 MiB. Include the initial table construction when comparing short runs.

Run the three-way comparison on one B70 using the same UMA-S checkpoint
and a periodic ASE-readable structure:

```bash
python -m fairchem.core.scripts.benchmark_quintic_radial \
    --checkpoint /path/to/uma-s-1p2.pt --device xpu:0 \
    --structure system.extxyz --validation-structure small-cell.extxyz \
    --modes off table fused --intervals 1024 --warmup 5 --steps 50 \
    --stress --output quintic-md.json
```

Use a small periodic validation cell for the full Cartesian Hessian. By
default, `off` uses the existing XPU preset's `general` backend. To isolate
the cost of the radial MLP alone, add `--baseline-backend umas_fast_portable`;
all three modes then use the same backend. Both comparisons use strict FP32
with identical starting coordinates and velocities. Each mode runs in a
fresh process. The JSON records the backend, cold-start cost, warm MD timing
and peak allocated and reserved memory tracked by PyTorch's XPU allocator.
Compare numerical errors on the shared validation geometry before interpreting
the timings on the larger MD system.

## Hardware acceptance test

From the repository root, use the environment created above:

```bash
.venv-xpu/bin/python -m fairchem.core.scripts.validate_xpu --help
.venv-xpu/bin/python -m fairchem.core.scripts.validate_xpu \
    --device xpu:0 --stress --compare-merged --output b70-xpu-validation.json
```

The report distinguishes CPU reference calculations from actual XPU execution.
It checks tensor placement, finite outputs, energy/force agreement, optional
periodic stress, a force component against a central energy difference, and
optional merged/unmerged agreement. Timings synchronize XPU and force fresh
ASE calculations so that the calculator cache is not mistaken for GPU speed.
Every warmup and timed evaluation checks output shapes and finite values; these
checks are included in the reported timings. With `--stress`, all six Voigt
components are also checked independently against energy strain derivatives on
CPU and each requested XPU mode. `--stress-fd-step` defaults to `0.001` and
`--stress-fd-tolerance` to `5e-4` eV/Å³. These new finite-difference criteria do
not change the stricter CPU/XPU stress comparison tolerance.
Warmup and repeated timings are separate. Tolerances are numerical acceptance
criteria for these small tests, not the model's error relative to DFT.
The JSON records command options and, on an exception, `active_check` identifies
the structure, device, merge setting and failing stage.

Each XPU case also records `xpu_memory.windows` for model loading, first
evaluation, warmup and repeated evaluation. Synchronized snapshots give
allocated/reserved bytes and their peaks, with peaks reset before each window.
These counters cover this process's PyTorch allocator on the selected GPU,
including allocations already present at the window's start. They exclude
CPU memory, other processes and non-PyTorch allocations. Model preparation and
the first GPU transfer are lazy, so the first-evaluation window can be much
larger than the loading window. Counter reads are outside the timed interval;
the cache is not flushed between timed repetitions.

On failure the tool releases its own calculator/predictor references and
attempts to release unused cached blocks. It records cleanup errors separately
from the original failure. Live tensors retained by exception tracebacks are
not guaranteed to be freed until those exceptions are handled.

The default cases are a molecule and a small distorted periodic crystal.
They do not establish production suitability for large slabs, long molecular
dynamics trajectories, other tasks, Hessians or finite-difference vibrational
frequencies. In particular, validate the displacement and force noise at the
step size used in a scientific workflow.

Compilation can be tested separately with the script's `--compile` option.
PyTorch supports XPU compilation, but UMA's graph construction, dynamic shapes
and derivative paths still require real-device validation. Keep eager mode
as the initial correctness reference. This branch does not claim that XPU
matches NVIDIA Nitro throughput.

## Other interfaces and optional backends

The TorchSim wrapper preserves an explicit `xpu:<index>` and keeps the concrete
ordinal resolved by its predictor. Its automatic selection prefers CUDA, then
XPU, then CPU. The wrapper uses the unmerged `batch` settings for heterogeneous
systems. Dispatch tests do not establish that all TorchSim integrators or
optional kernels work on Intel GPUs.

Ray Serve, `InferenceBatcher`, multiplexed `ModelSpec` serving, and automatic
batch-size probing do not implement XPU resource allocation in this branch.
Explicit XPU requests are rejected rather than scheduled as CPU jobs or given
unmeasured CPU timing defaults. Local independent single-device predictors
remain available.

The nvalchemiops/Warp D3 implementation supports CPU and CUDA, not XPU. To add
D3 to an XPU UMA calculator, select `device="cpu"` on `DFTD3Calculator`; this
does not change the UMA calculator's device. Selecting XPU for D3 raises an
error before optional-backend import or parameter download.

Portable UMA model registration no longer imports Nitro/Triton implementation
packages. The NVIDIA neighbor-list module and `fairchem_cpp` are loaded only
when their respective paths are used. This avoids otherwise unrelated CUDA
binary failures blocking ordinary UMA imports. The regular manifest retains the upstream CUDA dependencies. The Intel manifest
provides optional NVIDIA packages in the `nvidia` extra.

## Source-level regression coverage

Additional CPU/simulated-device tests cover:

- Public loader rejection before checkpoint download and XPU ordinal retention
  through TorchSim.
- Importing public UMA APIs and registering models when optional CUDA extensions
  raise a shared-library error; retrying model registration after a failure.
- Explicit periodic-boundary overrides, mixed-periodicity batches and
  `always_use_pbc` batch shapes. Neighbor lists are compared with known cells
  and the existing independent ASE references.
- Device-derived autocast protection in normalization layers and CPU Dynamo
  full-graph tracing of those layers with gradient comparison.
- Nested override precedence without mutating the caller, CPU preparation of
  FP32 MoLE from double-precision inputs, and protection against ambient CPU
  autocast rounding merged weights.
- Conservative prediction under `no_grad`, clear rejection of `inference_mode`,
  and no CUDA TF32 state mutation during XPU inference.
- Forces-only Hessians in evaluation mode, checked against a quadratic energy
  with an exact Hessian for both loop and vectorized differentiation.
- Validation-tool shape checks, nonfinite outputs during timing, six-component
  stress finite differences, and restoration after failed evaluations.

These tests use synthetic weights and CPU kernels where numerical values are
required. FakeTensor checks test device/shape/dtype propagation, not Intel
kernel execution. Real-XPU tests are skipped on CPU-only hosts.
The [source-audit validation record](intel_xpu_validation.md) lists the exact
test selections, results and remaining coverage gaps.

## Portable performance and memory changes

The general PyTorch path now gathers Wigner coefficients directly instead of
multiplying by two dense permutation matrices. Graph v2 stores occupied cells
and expands actual candidate counts rather than padding every cell to the
densest cell. Compact grids use a bounded direct lookup; sparse grids use a
search over occupied cell IDs.
Neighbor limiting sorts only atoms above the configured cap, avoiding a
distance table padded to the maximum degree for every atom in an unequal batch.
The existing strict/non-strict and degeneracy rules are preserved.

Unmerged MoLE checkpoint chunks mix only the systems they touch. Single-system
outputs avoid redundant concatenation, and dataset routing reuses masks on the
output device. Input tensors are privately copied with device/dtype conversion
in one operation, without moving the caller's batch in place. Recoverable
fallbacks release failed-model references before allocating a replacement.

The merged `xpu` preset bypasses unmerged MoLE work during ordinary repeated
evaluation; chunk-specific gains apply to unmerged/batched or checkpointed
paths. These changes remove identified allocations and operations, but their
combined B70 latency and peak-memory effect still require hardware measurement.
The [performance audit](intel_xpu_performance.md) documents allocation metrics,
regression coverage and derivative fixes.

## Upstream scope

The existing [Aurora XPU proposal, PR #2182](https://github.com/facebookresearch/fairchem/pull/2182)
addresses a broader Intel GPU environment. This branch is an independent,
narrow single-device FP32 implementation. Before proposing a merge, compare
with that PR's current state, attach real B70 correctness and timing reports,
and run the applicable CPU/CUDA regression matrix. The dependency-range change
and the validation utility can be reviewed separately from the device-routing
change. Upstream acceptance and the contributor license agreement remain
maintainer/contributor decisions.
