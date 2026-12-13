"""Experimental ASE interface to the Xe-optimized UMA-S inference path."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from fairchem.core import FAIRChemCalculator
from fairchem.core.calculate import pretrained_mlip
from fairchem.core.models.uma.nn.so2_layers import set_so2_three_m
from fairchem.core.models.uma.nn.wigner_topology import wigner_prediction
from fairchem.core.models.uma.nn.xe_kernels import xe_prediction
from fairchem.core.units.mlip_unit.api.inference import (
    inference_settings_high_precision,
    validate_checkpoint_chunk_size,
)
from fairchem.core.units.mlip_unit.api.series_b import SeriesBSettings

if TYPE_CHECKING:
    from pathlib import Path


def _resolve_xe_kernels(mode, device, backend, fma, three_m):
    compatible = backend in ("shared", "checked") and fma == "off" and not three_m
    if mode == "auto":
        if (
            compatible
            and backend == "shared"
            and torch.xpu.is_available()
            and "B70" in torch.xpu.get_device_name(device)
        ):
            return "wigner"
        return "off"
    if mode not in ("off", "so2", "wigner", "all"):
        raise ValueError("xe_kernels must be auto, off, so2, wigner or all")
    if mode != "off" and not compatible:
        raise ValueError("Xe kernels require FP32 XPU with FMA and 3M disabled")
    return mode


class XeUMACalculator(FAIRChemCalculator):
    """Run UMA-S with one private predictor. No global environment edits.

    'auto' uses checked, prediction-scoped Wigner kernels on XPU and
    differentiable portable PyTorch on CPU. 'checked' rechecks every kernel.
    On CPU, eager FP32 auto limits each edge workspace to 2048 edges.
    Choose 'portable' with edge_tile=None to run without splitting.
    'graph' requests numeric block replay on XPU using capture-safe PyTorch.
    'portable' forces reference Wigner operations. 'general' uses the fork's
    general backend. Reduced GEMMs require an explicit precision selection.

    xe_kernels='auto' enables the 128-channel Xe Wigner adjoints for shared
    FP32 on B70. 'off' restores the previous kernels. 'so2' selects the
    experimental packed GEMM alone, and 'all' includes both. last_xe_calls
    reports operations executed during the latest uncached evaluation.

    On B70, automatic eager inference fuses the gate between the two SO(2)
    projections. Set so2_fusion=False to disable just this step. Compiled
    inference keeps the previous gate unless so2_fusion=True is requested.
    so2_prepack enables reuse of the frozen SO(2) GEMM operands in
    compiled inference and skips redundant same-stream waits in eager mode.
    An explicit xe_kernels choice preserves its original behavior unless
    so2_fusion=True is also requested with xe_kernels='wigner'.
    """

    def __init__(
        self,
        model: str | Path = "uma-s-1p2p1",
        task_name: str = "omol",
        device: str = "xpu:0",
        precision: str = "fp32",
        backend: str = "auto",
        *,
        compile: bool = False,
        edge_chunk_size: int | None = None,
        neighbor_skin: float = 0.0,
        edge_tile: int | None = None,
        recompute: str = "none",
        fma: str = "off",
        three_m: bool = False,
        joint_forces: bool = True,
        hessian: bool = False,
        xe_kernels: str = "auto",
        so2_fusion: bool | None = None,
        so2_prepack: bool | None = None,
    ):
        if not all(isinstance(flag, bool) for flag in (three_m, joint_forces, hessian)):
            raise TypeError("three_m, joint_forces and hessian must be boolean")
        kind = torch.device(device).type
        if kind not in {"xpu", "cpu"}:
            raise ValueError("XeUMA supports CPU and XPU")
        if precision not in ("fp32", "bf16", "bf16_3prod", "bf16_split2"):
            raise ValueError("unsupported XeUMA precision")
        reduced = precision != "fp32"
        if backend == "auto":
            if (
                kind == "cpu"
                and not (reduced or compile or hessian or three_m)
                and edge_tile is None
                and recompute == "none"
            ):
                edge_tile = 2048
            backend = (
                "general" if reduced else ("shared" if kind == "xpu" else "portable")
            )
        if backend not in ("shared", "checked", "portable", "general", "graph"):
            raise ValueError("unsupported XeUMA backend")
        if reduced and (backend != "general" or hessian):
            raise ValueError("Series B requires general mode without Hessians")
        if three_m and backend == "general":
            raise ValueError("3M requires packed SO(2) weights")
        if backend == "graph" and (kind != "xpu" or edge_tile is not None):
            raise ValueError("graph requires XPU and untiled message passing")
        if backend in ("shared", "checked") and kind != "xpu":
            raise ValueError("compiled Wigner kernels require XPU")
        automatic = xe_kernels == "auto"
        xe_kernels = _resolve_xe_kernels(xe_kernels, device, backend, fma, three_m)
        if so2_fusion is None:
            # The compiled graph already fuses much of the gate. On B70
            # replacing it increased latency for smaller edge sets.
            so2_fusion = automatic and not compile and xe_kernels == "wigner"
        if not isinstance(so2_fusion, bool):
            raise TypeError("so2_fusion must be boolean or None")
        if so2_fusion and xe_kernels != "wigner":
            raise ValueError("so2_fusion requires the FP32 Xe Wigner path")
        if so2_prepack is None:
            so2_prepack = automatic and xe_kernels == "wigner"
        if not isinstance(so2_prepack, bool):
            raise TypeError("so2_prepack must be boolean or None")
        if so2_prepack and xe_kernels != "wigner":
            raise ValueError("so2_prepack requires the FP32 Xe Wigner path")
        self.so2_prepack = so2_prepack
        self.so2_fusion = so2_fusion
        self.xe_kernels = xe_kernels
        self.last_xe_calls = {}
        edge_tile = validate_checkpoint_chunk_size(edge_tile)
        if recompute not in ("none", "all", "alternate"):
            raise ValueError("recompute must be none, all or alternate")
        if edge_tile is None and recompute != "none":
            raise ValueError("recompute requires edge_tile")
        if edge_tile is not None and backend == "general":
            raise ValueError("edge_tile requires a portable UMA-S backend")
        self.edge_tile = edge_tile
        self.backend = backend
        self._mode = backend if backend in ("shared", "checked") else "reference"
        self.fma = fma
        self.joint_forces = joint_forces
        self.last_validation = {}
        with wigner_prediction(self._mode, fma), xe_prediction(
            xe_kernels, fusion=so2_fusion, prepack=so2_prepack
        ):
            settings = replace(
                inference_settings_high_precision(),
                execution_mode="general"
                if backend == "general"
                else "umas_fast_portable",
                compile=compile,
                xpu_graph=backend == "graph",
                compile_scope="blocks" if backend == "graph" else "model",
                edge_chunk_size=edge_chunk_size,
                neighbor_skin=neighbor_skin,
                predict_untrained_hessian={task_name} if hessian else set(),
                hessian_vmap=not hessian,
                series_b=SeriesBSettings(
                    gemm_precision=precision,
                    low_precision_emulation=kind == "cpu" and reduced,
                ),
            )
            if self._mode != "reference":
                # Register the opaque ops before Dynamo sees the first forward.
                from fairchem.core.models.uma.nn import (
                    xpu_compiled_producer,  # noqa: F401
                )

                if so2_fusion:
                    from fairchem.core.models.uma.nn import xpu_so2_gate  # noqa: F401

                if xe_kernels in ("so2", "all"):
                    from fairchem.core.models.uma.nn import xpu_so2  # noqa: F401

            unit = pretrained_mlip.get_predict_unit(
                str(model), device=device, inference_settings=settings, workers=1
            )
            if three_m and not set_so2_three_m(unit.model):
                raise ValueError("no compatible UMA SO(2) orders")
            if edge_tile is not None:
                for i, block in enumerate(unit.model.module.backbone.blocks):
                    layer = block.edge_wise
                    if recompute == "all" or (recompute == "alternate" and i % 2 == 0):
                        layer.activation_checkpoint_chunk_size = edge_tile
                    else:
                        layer.edge_tile = edge_tile
            super().__init__(unit, task_name=task_name)

    def graph_counts(self):
        """Cumulative block counts, including eager fallbacks and warmup."""
        runtimes = getattr(self.predictor, "_numeric_runtimes", ())
        return {
            field: sum(getattr(runtime, field) for runtime in runtimes)
            for field in (
                "call_count",
                "capture_count",
                "capture_failure_count",
                "replay_count",
            )
        }

    @classmethod
    def from_model_checkpoint(cls, name_or_path, **kwargs):
        return cls(model=name_or_path, **kwargs)

    def _calculate(self, atoms, properties, system_changes):
        # ASE commonly asks for energy before forces. Evaluate both once, while
        # retaining an explicit energy-only route and the parent cache checks.
        if (
            self.joint_forces
            and set(properties) <= {"energy", "free_energy"}
            and "forces" in self.implemented_properties
            and not torch.is_inference_mode_enabled()
        ):
            properties = (*properties, "forces")
        higher = "hessian" in properties or "hessian_vector_product" in properties
        mode, fma = ("reference", "off") if higher else (self._mode, self.fma)
        with (
            wigner_prediction(mode, fma) as state,
            xe_prediction(
                "off" if higher else getattr(self, "xe_kernels", "off"),
                fusion=not higher and getattr(self, "so2_fusion", False),
                prepack=not higher and getattr(self, "so2_prepack", False),
            ) as calls,
        ):
            super()._calculate(atoms, properties, system_changes)
        self.last_xe_calls = calls
        self.last_validation = {"checks": state.checks, "hits": state.hits}
