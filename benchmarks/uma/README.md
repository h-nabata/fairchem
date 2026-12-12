# FP32 periodic UMA dynamics

Use a local UMA checkpoint with the OMat task, such as UMA-S-1.2.1 from its publisher under the FAIR Chemistry License. The example constructs a displaced diamond Si or simple cubic Ar supercell and runs ASE velocity Verlet with a 0.5 fs timestep. The eight-atom motif repeats in space. The initial displacement and velocities use a fixed NumPy seed. Before the first prediction, static sampling, and MD, the script seeds PyTorch on the CPU and the selected accelerator. It recomputes the initial MD force after reseeding, so changing the number of static samples does not change the MD starting force. CPU and accelerator generators can produce different sequences. The Si and Ar series have different neighbor counts and should be compared separately.

Run from the repository root with the selected checkout installed and an empty output path. The following commands use a reserved Intel XPU.

```bash
python benchmarks/uma/periodic_md.py --device xpu:0 --model /path/to/uma-s-1p2p1.pt \
  --backend umas_fast_portable --element Si --repeat 5 --output results/si-control
FAIRCHEM_XPU_COMPILED_WIGNER=1 python benchmarks/uma/periodic_md.py \
  --device xpu:0 --model /path/to/uma-s-1p2p1.pt --backend umas_fast_portable \
  --element Si --repeat 5 --output results/si-wigner
```

The two commands use the same input and backend. For a kernel revision compare two installed source revisions with the flag enabled in both processes. Set `--device cpu --backend general` for a CPU reference. Use `--compile` to include first-use compilation and a fresh compiler cache for cold timing. `--neighbor-skin` enables the existing optional neighbor-list cache. A Si repeat of 5 gives 1,000 atoms. An Ar repeat of 28 gives 21,952 atoms. Larger dense Si runs can require considerably more memory.

`result.json` gives load time, first joint energy/force time, synchronized static and MD timings, maximum NVE energy excursion per atom, and peak PyTorch memory allocated/reserved during the static and MD measurements. The physical device, PyTorch/driver stack, source commit and CPU affinity should be recorded alongside the result when comparing machines. The Wigner field records the requested policy. A kernel trace is necessary to verify individual operators. `initial.npz` contains positions, cell, velocities, energy (eV), forces (eV/Å) and ASE Voigt stress (eV/Å³). `final.npz` contains the endpoint. Use the same starting positions, model and settings for a numerical comparison and independently rescore when the optimizer or precision changes.


For dense periodic systems, the general backend supports activation checkpointing. It saves inputs and recomputes parts of the forward pass during analytic differentiation. Set `--backend general --checkpoint-edges 16384` for 16,384 edges per embedding or message-passing chunk. Use `--checkpoint-edges 131072` to compare against the standard chunk size on the same input. Measure memory alongside MD time. The neighbor list, node features and other model tensors also consume memory.
