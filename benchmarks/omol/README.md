# OMol force accuracy and runtime

![Force MAE versus ASE NVE runtime](omol_force_mae_vs_speed.png)

This benchmark compares official ASE calculators on molecular force accuracy
and MD throughput. Force MAE is measured on all 2,720,091 unique ωB97M-V
structures in the public OMol25 validation set. Runtime is the mean wall time
of an ASE `VelocityVerlet` NVE step for a 1,000-atom diamond Si cell, shown as
MD speed in ns/day at a 1 fs timestep.

The timing runs used one NVIDIA H200 per model. The initial force evaluation
and 200 warm-up steps are excluded. Each result is the mean of the following
100 steps, with CUDA synchronized around every measured step. UMA-S uses Nitro
(its hollow marker is turbo in `fairchem-core==2.22.0`), UMA-M uses multigpu
mode (formerly turbo), MACE and SevenNet use CuEq, OrbMol-v2 uses its compile
option, and DPA4 uses its H200-frozen AOTInductor archive with level-2 Triton
kernels.

MACE-MH-1 only supports neutral singlets, so its accuracy point uses 1,071,880
structures (39.4% of the validation set). SevenNet-Omni was trained without
charged OMol25 structures, so its point uses all 1,142,859 neutral structures
(42.0%); neutral systems are routed to its low- or high-spin modality from
their electron count and spin multiplicity. Charge and spin multiplicity are
passed to every calculator for every evaluated structure.

Energy MAE benchmarks show similar results. When benchmarking energies, some
care should be taken due to the fact that MACE-MH-1 (OMol head) uses different
energy baselines compared to the other models.

## Reproducing the benchmark

Preferably use a separate environment for each model family. The plotted runs
used Python 3.12, PyTorch 2.13.0 (2.11.0 for DPA4), ASE 3.29.0, `fairchem-core==2.22.0`,
`orb-models==0.7.0`, `mace-torch==0.3.16`, `sevenn==0.13.0`, `deepmd-kit==3.2.0`,
and `upet==0.2.7.dev2+g788225b15`.

Download each model from its official release and place the checkpoint in one
directory (by default, `./checkpoints`). The expected filenames are listed in
[`speed.py`](speed.py). UMA is downloaded through the FairChem model registry.

Run one timing case with:

```bash
python benchmarks/omol/speed.py uma_s results/uma_s_speed.json
```

(where you can swap out `uma_s` for other models as well; `uma_s_multigpu` times
UMA-S in multigpu mode)

For DPA4 timings, freeze each `.pt` checkpoint to the expected `.pt2` filename
on the target GPU with `DP_TRITON_INFER=2 dp --pt freeze` first.

For the accuracy benchmark, download the seven `co_*.parquet` files from the
public OMol25 validation release and prepare the ωB97M-V selection once:

```bash
python benchmarks/omol/force_mae.py prepare \
  /path/to/OMol25_validation /path/to/prepared_data
```

The prepared data has 800 shards. A full evaluation may run in one process, or
be divided among independent one-GPU jobs. For example, splitting the workflow
into 200 parts and running part 0 looks like this:

```bash
python benchmarks/omol/force_mae.py run \
  uma_s /path/to/prepared_data results/uma_s_0.json \
  --part 0 --parts 200
```

You will also have to run all parts from 1 to 199 separately.

You should then merge the outputs after all jobs finish:

```bash
python benchmarks/omol/force_mae.py merge \
  results/uma_s.json results/uma_s_*.json
```

Currently, PET requires the corrected nvalchemi neighbor capacity
`ceil(max(128, cutoff**3))`, without a factor of `len(system)`. MACE-POLAR-1-M
requires the nonperiodic reciprocal-grid fix that skips construction of an
unused k-grid when all periodic-boundary flags are false.

## Molecular structure relaxation with ASE

`cpp_relax.py` compares stock ASE LBFGS with an optional geometry-dependent initial inverse Hessian. Stock `--optimizer lbfgs` accepts neutral singlet, unconstrained, nonperiodic molecules supported by the supplied OMol checkpoint, including molecules with C, H, N and O. The `ase-ff` metric is specific to hydrocarbons. Supply a single XYZ frame and a local UMA checkpoint with the OMol task, such as UMA-S-1.2.1. Obtain the checkpoint from its publisher under its applicable license. The example reads the supplied file directly. If the XYZ metadata specifies charge or spin multiplicity, it must agree with the neutral singlet settings.

With this fork installed, the two commands below use identical FP32 `umas_fast_pytorch` inference settings. Run each in a new output directory. Use `--device cpu` for a CPU reference and `--no-compile` for eager evaluation. On an NVIDIA host with a CUDA-enabled PyTorch build, repeat each command with `--device cuda:0` and a fresh output directory to measure the same optimizer on the RTX 5070 Ti. Bare `cuda` and `xpu` select visible device zero. Local hardware validation covers CPU and Intel Arc Pro B70. CUDA device selection and synchronization have unit-test coverage with mocked devices; RTX 5070 Ti timings require a run on that card. The bonded metric requires ASE 3.29.x for its LBFGS `state.H0` interface and uses SciPy sparse factorization. The example was tested with ASE 3.29.0.

```bash
python benchmarks/omol/cpp_relax.py --xyz input.xyz --model uma-s-1p2p1.pt \
  --device xpu:0 --optimizer lbfgs --fmax 0.03 --compile --output runs/cpp-lbfgs
python benchmarks/omol/cpp_relax.py --xyz input.xyz --model uma-s-1p2p1.pt \
  --device xpu:0 --optimizer ase-ff --fmax 0.03 --compile --output runs/cpp-ff
```

Both runs use the same energy and forces from UMA. The optional metric infers bonds from distances within 0.8 to 1.2 times the sum of covalent radii, assigns one C–H bond per hydrogen at most, and constructs angles and torsions from the resulting connectivity. Collinear triples have undefined angular derivatives, so their angle and torsion terms are omitted from the metric. ASE builds a reduced bonded Hessian with stretch, bend, torsion and diagonal constants of 40 eV/Å², 4 eV/rad², 0.4 eV/rad² and 0.4 eV/Å², respectively. The first optimization step factors this matrix once. Subsequent steps reuse its inverse as the initial metric for the usual LBFGS history update. The optimization path and local minimum can change. For a scientific comparison check final energy, forces and geometry in addition to elapsed time.

The script warms one copy of the initial structure, resets ASE's result cache, then times a fresh copy starting with a joint force and energy prediction. The default convergence criterion is a maximum atomic force below 0.03 eV/Å, with a cap of 10,000 updates (override with `--steps`). `result.json` records the input and checkpoint SHA-256 digests, versions, device, optimizer, energy, maximum force, step and prediction counts. `relaxation_s` includes metric setup and all force evaluations in the optimizer. `total_s` spans input reading, hashing, model loading, warm-up, optimization and final XYZ writing. `metric.setup_s` is already included in `relaxation_s`. Compare the two accelerators with the same optimizer and inference settings.

The final coordinates, energy and forces are written to `final.xyz` in extended XYZ format. The ASE trajectory and optimizer log are saved as `relax.traj` and `relax.log`. To independently check an endpoint, recompute its energy and forces with the original OMol model on CPU at the recorded coordinates. The process exits with status 1 if the requested step cap is reached before convergence and retains the final structure and JSON result.


To benchmark the compiled Intel Wigner operations using the same optimizer and input, run the portable numerical backend first with the environment flag unset, then repeat in a fresh directory with the flag enabled. For example:

```bash
FAIRCHEM_XPU_COMPILED_WIGNER=1 python benchmarks/omol/cpp_relax.py \
  --xyz input.xyz --model uma-s-1p2p1.pt --device xpu:0 --optimizer lbfgs \
  --execution-mode umas_fast_portable --edge-chunk-size 1056 --compile \
  --output runs/cpp-lbfgs-wigner
```

Choose the optional edge bucket for the structure being measured and use the same bucket in the control. The [Intel XPU Series A guide](../../docs/core/common_tasks/intel_xpu_series_a.md) describes the kernel requirements and gradient paths.
