"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

Explicit, inference-only approximations for ordinary learned Linear layers.

These experimental B-series operations are disabled unless requested. Geometry,
SO3 contractions, functional linears and fused backends are outside this module's
coverage. Reduced GEMMs round activations, so their straight-through derivatives
are approximations; energy conservation and accuracy require application tests.

Native reduced GEMMs use FP16/BF16 operands and FP32 outputs. CPU emulation rounds
the operands but computes in FP32: it is a numerical reference, not acceleration.
Backward deliberately uses FP32 GEMM and reconstructed rounded frozen weights.
Finite checks synchronize accelerators on every forward call. No speedup is
promised, including for weight dequantization and unfused split GEMMs.
"""

from __future__ import annotations

import fnmatch
import math
from contextvars import ContextVar
from numbers import Real

import torch
from torch import nn
from torch.nn import functional as F

GEMM_PRECISIONS = frozenset(
    {"fp32", "bf16", "fp16", "bf16_3prod", "bf16_split2", "bf16_split3"}
)


_FORWARD_CHECKS = ContextVar("fairchem_approximate_linear_finite_checks", default=None)


def _require_finite(tensor: torch.Tensor, name: str) -> None:
    finite = torch.isfinite(tensor).all()
    checks = _FORWARD_CHECKS.get()
    if checks is not None:
        checks.append((name, finite))
    elif not bool(finite):
        raise FloatingPointError(f"ApproximateLinear: non-finite {name}")


def _validate_state_metadata(state_dict, key, expected) -> None:
    state = state_dict.get(key)
    if (
        not isinstance(state, dict)
        or state.keys() != expected.keys()
        or any(type(state[name]) is not type(value) for name, value in expected.items())
        or state != expected
    ):
        raise RuntimeError(f"ApproximateLinear metadata does not match: {key}")


def _validate_state_tensor(state_dict, key, shape, dtype, *, positive=False) -> None:
    tensor = state_dict.get(key)
    if (
        not isinstance(tensor, torch.Tensor)
        or isinstance(tensor, nn.Parameter)
        or tensor.layout != torch.strided
        or tensor.is_meta
        or tensor.requires_grad
        or tensor.shape != shape
        or tensor.dtype != dtype
    ):
        raise RuntimeError(
            f"ApproximateLinear state {key} must be a materialized, frozen "
            f"{dtype} buffer with shape {tuple(shape)}"
        )
    if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
        raise RuntimeError(f"ApproximateLinear state {key} must be finite")
    if positive and not bool((tensor > 0).all()):
        raise RuntimeError(f"ApproximateLinear state {key} must be positive")


def _validate_state_keys(state_dict, prefix, expected) -> None:
    unexpected = {key for key in state_dict if key.startswith(prefix)} - {
        prefix + name for name in expected
    }
    if unexpected:
        raise RuntimeError(
            f"ApproximateLinear unexpected state keys: {sorted(unexpected)}"
        )


def _preflight_approximate_state(module, state_dict, prefix, *args) -> None:
    """
    Validate converted children before the containing model copies any buffers.

    A supplied converted layer must be complete, including format metadata,
    even under strict=False. Entirely omitted layers remain compatible with
    partial loads of unrelated model components. Visit shared-module aliases:
    PyTorch loads every alias, including the last one, from the checkpoint.
    This is a stateless hook so deepcopy/pickle cannot retain another model.
    """

    def visit(child, path, ancestors):
        if id(child) in ancestors:
            return
        if isinstance(child, ApproximateLinear):
            child._validate_state_dict(state_dict, path)
            return
        ancestors = ancestors | {id(child)}
        for name, descendant in child._modules.items():
            if descendant is not None:
                visit(descendant, path + name + ".", ancestors)

    visit(module, prefix, frozenset())


def _components(tensor: torch.Tensor, precision: str) -> list[torch.Tensor]:
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    count = {"bf16_3prod": 2, "bf16_split2": 2, "bf16_split3": 3}.get(precision, 1)
    residual = tensor
    components = []
    for index in range(count):
        component = residual.to(dtype)
        components.append(component)
        if index + 1 < count:
            residual = residual - component.float()
    return components


def _reconstructed_weight(weight: torch.Tensor, precision: str) -> torch.Tensor:
    components = _components(weight, precision)
    reconstructed = components[-1].float()
    for component in reversed(components[:-1]):
        reconstructed = reconstructed + component.float()
    return reconstructed


def _mm_fp32_output(
    left: torch.Tensor, right: torch.Tensor, emulation: bool
) -> torch.Tensor:
    if left.device.type == "cpu":
        if not emulation:
            raise RuntimeError(
                "Reduced GEMM on CPU requires low_precision_emulation=True; "
                "this computes rounded operands in FP32 without a speed claim."
            )
        result = torch.mm(left.float(), right.float())
    elif left.device.type in {"xpu", "cuda"}:
        if left.device.type == "cuda":
            dtype_name = "fp16" if left.dtype == torch.float16 else "bf16"
            flag_name = f"allow_{dtype_name}_reduced_precision_reduction"
            flag = getattr(torch.backends.cuda.matmul, flag_name, None)
            enabled = any(flag) if isinstance(flag, tuple) else flag
            if enabled is not False:
                raise RuntimeError(
                    "Reduced GEMM requires FP32 partial reductions: set "
                    f"torch.backends.cuda.matmul.{flag_name}=False before execution. "
                    "ApproximateLinear does not mutate process precision settings."
                )
            if left.dtype == torch.float16 and getattr(
                torch.backends.cuda.matmul, "allow_fp16_accumulation", False
            ):
                raise RuntimeError(
                    "Reduced GEMM requires FP32 accumulation: set "
                    "torch.backends.cuda.matmul.allow_fp16_accumulation=False "
                    "before execution."
                )
        # This overload has no native autograd derivative in supported PyTorch
        # versions. _ReducedGEMM supplies the input derivative explicitly.
        result = torch.mm(left, right, out_dtype=torch.float32)
    else:
        raise RuntimeError("Reduced GEMM requires XPU, CUDA, or explicit CPU emulation")
    if result.dtype != torch.float32:
        raise RuntimeError("Reduced GEMM backend did not honor FP32 output dtype")
    return result


class _ReducedGEMM(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(x, weight, precision, emulation):
        xs = _components(x, precision)
        ws = _components(weight, precision)
        for component in (*xs, *ws):
            _require_finite(component, "reduced-precision operand (cast overflow)")
        # Add small corrections first. Only bf16_3prod omits the low-low
        # product. Its FP32 straight-through VJP/JVP uses both weight parts,
        # just like bf16_split2, since the high input multiplies both.
        if precision == "bf16_3prod":
            pairs = [(0, 1), (1, 0), (0, 0)]
        else:
            pairs = sorted(
                ((i, j) for i in range(len(xs)) for j in range(len(ws))),
                key=lambda pair: sum(pair),
                reverse=True,
            )
        result = None
        for i, j in pairs:
            term = _mm_fp32_output(xs[i], ws[j].T, emulation)
            if result is None:
                result = term
            else:
                # Custom-autograd forward does not record this accumulation.
                # The first GEMM owns the buffer; preserve summation order while
                # avoiding a full output allocation for each additional term.
                result.add_(term)
        return result

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, weight, precision, _ = inputs
        ctx.precision = precision
        ctx.output_shape = (x.shape[0], weight.shape[0])
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(weight)
        ctx.save_for_forward(weight)

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None, None, None
        (weight,) = ctx.saved_tensors
        # No downcast of grad_output. The weights are frozen, so this expression
        # preserves higher coordinate derivatives through grad_output. No item()
        # checks here: Hessian code vmaps this backward over cotangents.
        with torch.autocast(device_type=grad_output.device.type, enabled=False):
            effective_weight = _reconstructed_weight(weight, ctx.precision)
            return grad_output @ effective_weight, None, None, None

    @staticmethod
    def jvp(ctx, x_tangent, weight_tangent, precision_tangent, emulation_tangent):
        (weight,) = ctx.saved_tensors
        if weight_tangent is not None:
            raise RuntimeError("ApproximateLinear supports frozen weights only")
        if x_tangent is None:
            return weight.new_zeros(ctx.output_shape)
        with torch.autocast(device_type=x_tangent.device.type, enabled=False):
            return x_tangent @ _reconstructed_weight(weight, ctx.precision).T


def _unpack_weight(packed, scale, rows, columns, bits):
    if scale.dtype != torch.float32:
        raise TypeError("ApproximateLinear quantization scales must remain FP32")
    if packed.dtype != (torch.uint8 if bits == 4 else torch.int8):
        raise TypeError("ApproximateLinear packed weight has the wrong integer dtype")
    if bits == 4:
        packed = packed.to(torch.int16)
        nibbles = torch.stack((packed & 15, packed >> 4), dim=1).flatten()
        signed = torch.where(nibbles >= 8, nibbles - 16, nibbles)
        quantized = signed[: rows * columns].reshape(rows, columns)
    else:
        quantized = packed
    return quantized.float() * scale[:, None]


class _PackedGEMM(torch.autograd.Function):
    """
    Retain packed tensors, not an expanded FP32 weight, for force backward.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(x, packed, scale, rows, columns, bits, precision, emulation):
        weight = _unpack_weight(packed, scale, rows, columns, bits)
        _require_finite(weight, "dequantized weight")
        return (
            F.linear(x, weight)
            if precision == "fp32"
            else _ReducedGEMM.forward(x, weight, precision, emulation)
        )

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, packed, scale, rows, columns, bits, precision, _ = inputs
        ctx.weight_spec = (rows, columns, bits)
        ctx.precision = precision
        ctx.output_shape = (x.shape[0], rows)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(packed, scale)
        ctx.save_for_forward(packed, scale)

    @staticmethod
    def _weight(ctx):
        packed, scale = ctx.saved_tensors
        weight = _unpack_weight(packed, scale, *ctx.weight_spec)
        if ctx.precision != "fp32":
            weight = _reconstructed_weight(weight, ctx.precision)
        return weight

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return (None,) * 8
        with torch.autocast(device_type=grad_output.device.type, enabled=False):
            gradient = grad_output @ _PackedGEMM._weight(ctx)
        return gradient, None, None, None, None, None, None, None

    @staticmethod
    def jvp(ctx, x_tangent, *other_tangents):
        if any(tangent is not None for tangent in other_tangents):
            raise RuntimeError("ApproximateLinear supports frozen weights only")
        weight = _PackedGEMM._weight(ctx)
        if x_tangent is None:
            return weight.new_zeros(ctx.output_shape)
        with torch.autocast(device_type=x_tangent.device.type, enabled=False):
            return x_tangent @ weight.T


class _StoredWeight(nn.Module):
    """
    FP32 or symmetric per-row integer weight storage, with no FP32 shadow.
    """

    def __init__(self, weight: torch.Tensor, bits: int | None) -> None:
        super().__init__()
        self.rows, self.columns = weight.shape
        self.bits = bits
        if bits is None:
            self.register_buffer("values", weight.detach().clone())
            self.register_buffer("packed", None)
            self.register_buffer("scale", None)
        else:
            qmax = (1 << (bits - 1)) - 1
            maximum = weight.abs().amax(dim=1)
            scale = torch.where(
                maximum == 0,
                torch.ones_like(maximum),
                (maximum / qmax).clamp_min(torch.finfo(torch.float32).tiny),
            )
            quantized = (weight / scale[:, None]).round().clamp(-qmax, qmax)
            quantized = quantized.to(torch.int8)
            if bits == 4:
                nibbles = quantized.flatten().to(torch.int16) & 15
                if nibbles.numel() % 2:
                    nibbles = F.pad(nibbles, (0, 1))
                packed = (nibbles[0::2] | (nibbles[1::2] << 4)).to(torch.uint8)
            else:
                packed = quantized
            self.register_buffer("values", None)
            self.register_buffer("packed", packed)
            self.register_buffer("scale", scale)

    def dense(self) -> torch.Tensor:
        if self.bits is None:
            return self.values
        return _unpack_weight(
            self.packed, self.scale, self.rows, self.columns, self.bits
        )

    def get_extra_state(self):
        return {
            "version": 1,
            "rows": self.rows,
            "columns": self.columns,
            "bits": self.bits,
        }

    def set_extra_state(self, state):
        _validate_state_metadata(
            {"_extra_state": state}, "_extra_state", self.get_extra_state()
        )

    def _validate_state_dict(self, state_dict, prefix):
        _validate_state_keys(state_dict, prefix, self._state_keys())
        _validate_state_metadata(
            state_dict, prefix + "_extra_state", self.get_extra_state()
        )
        if self.bits is None:
            _validate_state_tensor(
                state_dict,
                prefix + "values",
                (self.rows, self.columns),
                torch.float32,
            )
        else:
            _validate_state_tensor(
                state_dict,
                prefix + "packed",
                ((self.rows * self.columns + 1) // 2,)
                if self.bits == 4
                else (self.rows, self.columns),
                torch.uint8 if self.bits == 4 else torch.int8,
            )
            _validate_state_tensor(
                state_dict,
                prefix + "scale",
                (self.rows,),
                torch.float32,
                positive=True,
            )

    def _state_keys(self):
        return {"_extra_state"} | (
            {"values"} if self.bits is None else {"packed", "scale"}
        )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if any(key.startswith(prefix) for key in state_dict):
            self._validate_state_dict(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def storage_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.buffers())


class ApproximateLinear(nn.Module):
    """
    Frozen learned linear, with optional factorization and packed weights.

    Create through :func:`apply_linear_approximations`. Changing its dtype away
    from FP32 is unsupported and fails at execution. Moving device is supported;
    integer buffers retain their packed integer dtype under ``Module.to``.
    Backward vmap and directional JVP are supported. Forward vmap/jacfwd and
    compilation are unsupported because finite checks use host decisions.
    Checkpoint loads require complete converted-layer state and matching format
    metadata, including with strict=False; unrelated partial loads may omit the
    whole layer. Invalid converted state is checked before copying its buffers.
    """

    def __init__(
        self,
        source: nn.Linear,
        *,
        gemm_precision: str,
        weight_bits: int | None,
        low_rank: int | None,
        low_precision_emulation: bool,
        packed_tile_rows: int | None = None,
        low_rank_solver: str = "exact",
    ) -> None:
        super().__init__()
        self.in_features = source.in_features
        self.out_features = source.out_features
        self.gemm_precision = gemm_precision
        self.low_precision_emulation = low_precision_emulation
        self.packed_tile_rows = packed_tile_rows
        self.low_rank = low_rank
        self.retained_singular_energy = None
        weight = source.weight.detach()
        if low_rank is None:
            factors = [weight]
        else:
            # Offline preparation only. FP64 SVD is on CPU even for GPU callers.
            matrix = weight.to(device="cpu", dtype=torch.float64)
            if low_rank_solver == "randomized":
                # A private generator makes preparation reproducible without
                # changing the user's RNG state on any device.
                width = min(low_rank + 8, *matrix.shape)
                omega = torch.randn(
                    matrix.shape[1],
                    width,
                    generator=torch.Generator(device="cpu").manual_seed(0),
                    dtype=matrix.dtype,
                    device="cpu",
                )
                basis = torch.linalg.qr(matrix @ omega, mode="reduced").Q
                for _ in range(2):
                    dual = torch.linalg.qr(matrix.T @ basis, mode="reduced").Q
                    basis = torch.linalg.qr(matrix @ dual, mode="reduced").Q
                u_small, s, vh = torch.linalg.svd(basis.T @ matrix, full_matrices=False)
                u = basis @ u_small
                total = torch.linalg.vector_norm(matrix).square()
                del basis, dual, omega, u_small
            else:
                u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
                total = s.square().sum()
            del matrix
            self.retained_singular_energy = (
                float(s[:low_rank].square().sum() / total) if total > 0 else 1.0
            )
            factors = [
                vh[:low_rank].to(device=weight.device, dtype=torch.float32),
                (u[:, :low_rank] * s[:low_rank]).to(
                    device=weight.device, dtype=torch.float32
                ),
            ]
            del u, s, vh
        self.factors = nn.ModuleList(
            [_StoredWeight(factor, weight_bits) for factor in factors]
        )
        for factor in factors:
            _require_finite(factor, "prepared weight factor")
        self.register_buffer(
            "bias", None if source.bias is None else source.bias.detach().clone()
        )
        self.eval()

    def materialized_weight(self) -> torch.Tensor:
        """
        Return an FP32 diagnostic copy/view of the represented full weight.
        """
        if len(self.factors) == 1:
            return self.factors[0].dense()
        right = self.factors[0].dense()
        with torch.autocast(device_type=right.device.type, enabled=False):
            return self.factors[1].dense() @ right

    def get_extra_state(self):
        return {
            "version": 1,
            "in_features": self.in_features,
            "out_features": self.out_features,
            "gemm_precision": self.gemm_precision,
            "low_precision_emulation": self.low_precision_emulation,
            "low_rank": self.low_rank,
        }

    def set_extra_state(self, state):
        _validate_state_metadata(
            {"_extra_state": state}, "_extra_state", self.get_extra_state()
        )

    def _validate_state_dict(self, state_dict, prefix):
        if not any(key.startswith(prefix) for key in state_dict):
            return
        expected = {"_extra_state"}
        if self.bias is not None:
            expected.add("bias")
        for index, factor in enumerate(self.factors):
            expected.update(f"factors.{index}.{key}" for key in factor._state_keys())
        _validate_state_keys(state_dict, prefix, expected)
        _validate_state_metadata(
            state_dict, prefix + "_extra_state", self.get_extra_state()
        )
        if self.bias is not None:
            _validate_state_tensor(
                state_dict, prefix + "bias", (self.out_features,), torch.float32
            )
        for index, factor in enumerate(self.factors):
            factor._validate_state_dict(state_dict, f"{prefix}factors.{index}.")

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        self._validate_state_dict(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        checks = []
        token = _FORWARD_CHECKS.set(checks)
        try:
            with torch.autocast(device_type=x.device.type, enabled=False):
                output = self._forward_fp32(x)
            flags = torch.stack([flag for _, flag in checks])
            if not bool(flags.all()):
                name = next(
                    name for (name, _), ok in zip(checks, flags.tolist()) if not ok
                )
                raise FloatingPointError(f"ApproximateLinear: non-finite {name}")
            return output
        finally:
            _FORWARD_CHECKS.reset(token)

    def _forward_fp32(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            raise RuntimeError("ApproximateLinear is inference-only; call eval()")
        if x.dtype != torch.float32:
            raise TypeError("ApproximateLinear requires FP32 inputs")
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError(
                "ApproximateLinear input has an incompatible last dimension"
            )
        _require_finite(x, "input")
        leading = x.shape[:-1]
        value = x.reshape(-1, self.in_features)
        for factor in self.factors:
            if factor.bits is not None:
                if factor.packed.device != x.device or factor.scale.device != x.device:
                    raise ValueError(
                        "ApproximateLinear input and weights must share a device"
                    )
                tile_rows = getattr(self, "packed_tile_rows", None) or factor.rows
                # Avoid splitting a byte between INT4 tiles with odd row widths.
                if factor.bits == 4 and factor.columns % 2 and tile_rows % 2:
                    tile_rows += 1
                outputs = []
                for start in range(0, factor.rows, tile_rows):
                    end = min(start + tile_rows, factor.rows)
                    packed = (
                        factor.packed[
                            start * factor.columns // 2 : (end * factor.columns + 1)
                            // 2
                        ]
                        if factor.bits == 4
                        else factor.packed[start:end]
                    )
                    outputs.append(
                        _PackedGEMM.apply(
                            value,
                            packed,
                            factor.scale[start:end],
                            end - start,
                            factor.columns,
                            factor.bits,
                            self.gemm_precision,
                            self.low_precision_emulation,
                        )
                    )
                value = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)
                _require_finite(value, "GEMM output")
                continue
            weight = factor.dense()
            if weight.dtype != torch.float32:
                raise TypeError("ApproximateLinear weight storage must remain FP32")
            if weight.device != x.device:
                raise ValueError(
                    "ApproximateLinear input and weights must share a device"
                )
            _require_finite(weight, "weight")
            value = (
                F.linear(value, weight)
                if self.gemm_precision == "fp32"
                else _ReducedGEMM.apply(
                    value, weight, self.gemm_precision, self.low_precision_emulation
                )
            )
            _require_finite(value, "GEMM output")
        if self.bias is not None:
            if self.bias.dtype != torch.float32:
                raise TypeError("ApproximateLinear bias storage must remain FP32")
            _require_finite(self.bias, "bias")
            value = value + self.bias
            _require_finite(value, "output")
        return value.reshape(*leading, self.out_features)


@torch.inference_mode(False)
def apply_linear_approximations(
    model: nn.Module,
    *,
    gemm_precision: str = "fp32",
    weight_bits: int | None = None,
    low_rank_fraction: float | None = None,
    low_precision_emulation: bool = False,
    exclude_patterns: tuple[str, ...] = (),
    quantize_only_if_smaller: bool = False,
    packed_tile_rows: int | None = None,
    low_rank_solver: str = "exact",
) -> dict:
    """
    Replace ordinary frozen FP32 ``nn.Linear`` children; return a manifest.

    Apply after composition-specific MoLE merging and parameter freezing, before
    compilation/device migration. The caller must select a general backend: no
    functional, fused, SO3/einsum, or custom Linear-subclass calls are rewritten.
    Reapplying to an already transformed model raises rather than silently mixing
    policies. Exclusions use case-sensitive shell patterns on qualified names.
    Low-rank plus integer quantization is deliberately unsupported initially.
    Prepared buffers retain normal tensor semantics even when this helper is
    called inside inference_mode, so later coordinate derivatives remain valid.
    """
    if not isinstance(gemm_precision, str) or gemm_precision not in GEMM_PRECISIONS:
        raise ValueError(f"Unsupported gemm_precision: {gemm_precision!r}")
    if weight_bits is not None and (
        isinstance(weight_bits, bool)
        or not isinstance(weight_bits, int)
        or weight_bits not in (4, 8)
    ):
        raise ValueError("weight_bits must be None, 4, or 8")
    if low_rank_solver not in ("exact", "randomized") or (
        low_rank_solver != "exact" and low_rank_fraction is None
    ):
        raise ValueError(
            "low_rank_solver must be exact, or randomized with low_rank_fraction"
        )
    if not isinstance(quantize_only_if_smaller, bool):
        raise ValueError("quantize_only_if_smaller must be a boolean")
    if packed_tile_rows is not None and (
        type(packed_tile_rows) is not int or packed_tile_rows <= 0
    ):
        raise ValueError("packed_tile_rows must be a positive integer")
    if (
        quantize_only_if_smaller or packed_tile_rows is not None
    ) and weight_bits is None:
        raise ValueError("A packed weight option requires weight_bits")
    if low_rank_fraction is not None and (
        isinstance(low_rank_fraction, bool)
        or not isinstance(low_rank_fraction, Real)
        or not math.isfinite(low_rank_fraction)
        or not 0 < low_rank_fraction <= 1
    ):
        raise ValueError("low_rank_fraction must be finite and in (0, 1]")
    if weight_bits is not None and low_rank_fraction is not None:
        raise ValueError("Combining low-rank and integer quantization is unsupported")
    if not isinstance(low_precision_emulation, bool):
        raise ValueError("low_precision_emulation must be a boolean")
    if isinstance(exclude_patterns, (str, bytes)) or not isinstance(
        exclude_patterns, (tuple, list)
    ):
        raise ValueError("exclude_patterns must be a sequence of nonempty strings")
    if any(not isinstance(p, str) or not p for p in exclude_patterns):
        raise ValueError("exclude_patterns must be a sequence of nonempty strings")
    active = (
        gemm_precision != "fp32"
        or weight_bits is not None
        or low_rank_fraction is not None
    )
    manifest = {
        "active": active,
        "effective": False,
        "gemm_precision": gemm_precision,
        "weight_bits": weight_bits,
        "quantize_only_if_smaller": quantize_only_if_smaller,
        "packed_tile_rows": packed_tile_rows,
        "low_rank_solver": low_rank_solver,
        "low_rank_fraction": (
            None if low_rank_fraction is None else float(low_rank_fraction)
        ),
        "low_precision_emulation": low_precision_emulation,
        "exclude_patterns": list(exclude_patterns),
        "coverage": "ordinary nn.Linear children only; no functional, fused or SO3 contractions",
        "backward_precision": "fp32",
        "converted": [],
        "skipped": [],
        "original_weight_bytes": 0,
        "stored_weight_bytes": 0,
        "storage_accounting": (
            "Per unique Linear module; excludes bias/workspaces and does not deduplicate "
            "tied parameter storage across distinct Linear modules."
        ),
        "warnings": [],
    }
    if not active:
        return manifest
    if isinstance(model, (nn.Linear, ApproximateLinear)):
        raise ValueError("Pass a parent module containing Linear children")
    if any(isinstance(module, ApproximateLinear) for module in model.modules()):
        raise ValueError("Linear approximations were already applied; reload the model")

    # Collect aliases too, preserving shared-module identity and honoring an
    # exclusion on any alias. Stage all replacements before mutating the model.
    groups: dict[int, list] = {}

    def collect(parent, prefix, ancestors=frozenset()):
        if id(parent) in ancestors:
            return
        ancestors = ancestors | {id(parent)}
        for name, child in parent._modules.items():
            if child is None:
                continue
            path = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                groups.setdefault(id(child), []).append((parent, name, path, child))
            else:
                collect(child, path, ancestors)

    collect(model, "")
    replacements = []
    for aliases in groups.values():
        source = aliases[0][3]
        paths = [alias[2] for alias in aliases]
        reason = None
        rank = None
        if type(source) is not nn.Linear:
            reason = "custom Linear subclass is outside coverage"
        elif "forward" in source.__dict__ or source._compiled_call_impl is not None:
            reason = "custom forward requires the original Linear implementation"
        elif (
            source._forward_hooks
            or source._forward_pre_hooks
            or source._backward_hooks
            or source._backward_pre_hooks
            or source._state_dict_hooks
            or source._state_dict_pre_hooks
            or source._load_state_dict_pre_hooks
            or source._load_state_dict_post_hooks
        ):
            reason = "module hooks require the original Linear implementation"
        elif any(
            fnmatch.fnmatchcase(path, pattern)
            for path in paths
            for pattern in exclude_patterns
        ):
            reason = "excluded (including shared aliases)"
        elif not source.in_features or not source.out_features:
            reason = "empty weight"
        elif low_rank_fraction is not None:
            rank = math.ceil(
                low_rank_fraction * min(source.in_features, source.out_features)
            )
            if (
                rank * (source.in_features + source.out_features)
                >= source.weight.numel()
            ):
                rank = None
                if gemm_precision == "fp32":
                    reason = "requested rank does not reduce weight or GEMM size"
        effective_bits = weight_bits
        if quantize_only_if_smaller and reason is None:
            elements = source.weight.numel()
            stored = (elements * weight_bits + 7) // 8 + source.out_features * 4
            if stored >= elements * source.weight.element_size():
                effective_bits = None
                if gemm_precision == "fp32":
                    reason = "packed weights and scales do not reduce storage"
        if reason is not None:
            manifest["skipped"].append({"names": paths, "reason": reason})
            continue
        for name, tensor in source.named_parameters():
            if tensor.requires_grad:
                raise ValueError(
                    f"{paths[0]}.{name} must be frozen before approximation"
                )
            if tensor.dtype != torch.float32:
                raise ValueError(f"{paths[0]}.{name} must use FP32")
            _require_finite(tensor, f"{paths[0]}.{name}")
        replacement = ApproximateLinear(
            source,
            gemm_precision=gemm_precision,
            weight_bits=effective_bits,
            packed_tile_rows=packed_tile_rows,
            low_rank_solver=low_rank_solver,
            low_rank=rank,
            low_precision_emulation=low_precision_emulation,
        )
        replacements.append((aliases, replacement))
        original_bytes = source.weight.numel() * source.weight.element_size()
        stored_bytes = sum(factor.storage_bytes() for factor in replacement.factors)
        manifest["original_weight_bytes"] += original_bytes
        manifest["stored_weight_bytes"] += stored_bytes
        manifest["converted"].append(
            {
                "names": paths,
                "shape": [source.out_features, source.in_features],
                "rank": rank,
                "weight_bits": effective_bits,
                "retained_singular_energy": replacement.retained_singular_energy,
                "relative_frobenius_residual": (
                    None
                    if rank is None
                    else math.sqrt(max(0.0, 1.0 - replacement.retained_singular_energy))
                ),
                "original_weight_bytes": original_bytes,
                "stored_weight_bytes": stored_bytes,
            }
        )
    for aliases, replacement in replacements:
        for parent, name, _, _ in aliases:
            parent._modules[name] = replacement
    if replacements:
        model.register_load_state_dict_pre_hook(_preflight_approximate_state)
    manifest["effective"] = bool(replacements)
    manifest["warnings"] = [
        "Experimental approximation; application energy/force/stress/curvature validation is required.",
        "Forward finite checks synchronize accelerators; speedup is not guaranteed.",
    ]
    if gemm_precision != "fp32":
        manifest["warnings"].append(
            "Reduced activation casts use surrogate coordinate derivatives; backward GEMMs stay FP32."
        )
        if low_precision_emulation:
            manifest["warnings"].append(
                "CPU uses rounded-input FP32 emulation, not native reduced-precision acceleration."
            )
    if low_rank_fraction is not None:
        manifest["warnings"].append(
            "SVD truncation is not a retrained compressed checkpoint."
        )
    if not replacements:
        manifest["warnings"].append(
            "No eligible Linear was transformed; the requested approximation has no effect."
        )
    return manifest
