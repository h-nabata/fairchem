"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from functools import cache
from threading import Lock

import torch

from fairchem.core.models.uma.nn.quintic_radial import _polynomial
from fairchem.core.models.uma.nn.xpu_radial_kernels import _fast_math_enabled

# Autograd may submit the XPU VJP from an engine worker thread.
_active_counts = {}
_counts_lock = Lock()


@contextmanager
def count_quintic_kernel_launches():
    """Count successfully submitted, nonempty native kernels in this process while active."""
    counts = {"forward": 0, "vjp": 0}
    with _counts_lock:
        _active_counts[id(counts)] = counts
    try:
        yield counts
    finally:
        with _counts_lock:
            del _active_counts[id(counts)]


tl = None  # Import the optional Intel Triton compiler only on an XPU call.


def _quintic_kernel(
    DISTANCE,
    PAIR,
    COEFF,
    COTANGENT,
    OUTPUT,
    EDGES,
    PAIRS: tl.constexpr,
    INTERVALS: tl.constexpr,
    WIDTH: tl.constexpr,
    INV_STEP: tl.constexpr,
    DIST_STRIDE: tl.constexpr,
    PAIR_STRIDE: tl.constexpr,
    GRAD_ROW_STRIDE: tl.constexpr,
    GRAD_COL_STRIDE: tl.constexpr,
    VJP: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # Use 64-bit offsets for the coefficient table and strided tensor views.
    row = tl.program_id(0).to(tl.int64) * BLOCK_E + tl.arange(0, BLOCK_E)
    radius = tl.load(DISTANCE + row * DIST_STRIDE, row < EDGES, other=0)
    pair = tl.load(PAIR + row * PAIR_STRIDE, row < EDGES, other=0)
    valid_pair = (pair >= 0) & (pair < PAIRS)
    safe_pair = tl.minimum(tl.maximum(pair, 0), PAIRS - 1)
    scaled = radius * INV_STEP
    safe_scaled = tl.where(scaled == scaled, scaled, 0)
    interval = tl.minimum(tl.maximum(safe_scaled, 0), INTERVALS - 1).to(tl.int64)
    t = (scaled - interval.to(radius.dtype))[:, None]
    base = ((safe_pair * INTERVALS + interval) * (6 * WIDTH))[:, None]
    lanes = tl.arange(0, BLOCK_H)
    total = tl.full((BLOCK_E,), 0, COEFF.dtype.element_ty)
    # Forward tiles are independent. The VJP owns the whole row so it can
    # contract all channel tiles into one scalar without an intermediate or atomics.
    for tile in range(tl.cdiv(WIDTH, BLOCK_H) if VJP else 1):
        col = (tl.program_id(1) + tile).to(tl.int64) * BLOCK_H + lanes
        valid = (row[:, None] < EDGES) & (col[None, :] < WIDTH)
        offsets = base + col[None, :]
        value = tl.load(COEFF + offsets + 5 * WIDTH, valid, other=0)
        if VJP:
            value = 5 * value
        for k in tl.static_range(4 if VJP else 5):
            degree = 4 - k
            coeff = tl.load(COEFF + offsets + degree * WIDTH, valid, other=0)
            if VJP:
                coeff = degree * coeff
            value = value * t + coeff
        if VJP:
            grad_offsets = (
                row[:, None] * GRAD_ROW_STRIDE + col[None, :] * GRAD_COL_STRIDE
            )
            grad = tl.load(COTANGENT + grad_offsets, valid, other=0)
            total += tl.sum(grad * (value * INV_STEP), axis=1)
        else:
            tl.store(
                OUTPUT + row[:, None] * WIDTH + col[None, :],
                tl.where(valid_pair[:, None], value, float("nan")),
                valid,
            )
    if VJP:
        tl.store(OUTPUT + row, tl.where(valid_pair, total, float("nan")), row < EDGES)


@cache
def _load_kernel():
    global tl  # noqa: PLW0603
    try:
        import triton
        import triton.language as triton_language
        import triton.language.extra.intel.libdevice
    except ImportError as error:
        raise RuntimeError("Fused quintic lookup requires Intel Triton") from error
    tl = triton_language
    return triton, triton.jit(_quintic_kernel, do_not_specialize=["EDGES"])


def _launch_quintic(distance, pair_index, coefficients, inv_step, grad_output=None):
    triton, kernel = _load_kernel()
    edges = distance.numel()
    pairs, intervals, _, width = coefficients.shape
    backward = grad_output is not None
    if backward:
        grad_output = grad_output.resolve_neg()
    output = distance.new_empty((edges,) if backward else (edges, width))
    if edges:
        block_e = 4
        block_h = min(128, triton.next_power_of_2(width))
        grid = (
            triton.cdiv(edges, block_e),
            1 if backward else triton.cdiv(width, block_h),
        )
        # Intel Triton selects its stream from the current device.
        with torch.xpu.device(distance.device):
            kernel[grid](
                distance,
                pair_index,
                coefficients,
                distance if grad_output is None else grad_output,
                output,
                edges,
                pairs,
                intervals,
                width,
                inv_step,
                distance.stride(0),
                pair_index.stride(0),
                *(grad_output.stride() if backward else (0, 0)),
                VJP=backward,
                BLOCK_E=block_e,
                BLOCK_H=block_h,
                enable_fp_fusion=False,
            )
        if _active_counts and distance.device.type == "xpu":
            with _counts_lock:
                for counts in _active_counts.values():
                    counts["vjp" if backward else "forward"] += 1
    return output


def _differentiable_slope(distance, pair_index, coefficients, inv_step):
    """Reuse the reference polynomial with the original, differentiable distance."""
    pair = pair_index.clamp(0, coefficients.shape[0] - 1)
    slope = _polynomial(distance, pair, coefficients, inv_step, derivative=True)
    return torch.where((pair == pair_index).unsqueeze(-1), slope, float("nan"))


class _XpuQuintic(torch.autograd.Function):
    @staticmethod
    def forward(distance, pair_index, coefficients, inv_step):
        return _launch_quintic(distance, pair_index, coefficients, inv_step)

    @staticmethod
    def setup_context(ctx, inputs, output):
        distance, pair_index, coefficients, ctx.inv_step = inputs
        ctx.save_for_backward(distance, pair_index, coefficients)
        ctx.save_for_forward(distance, pair_index, coefficients)

    @staticmethod
    def backward(ctx, grad_output):
        # Batched VJPs have a hidden batch dimension and cannot supply a raw
        # tensor pointer to Triton. ATen handles both forms used by PyTorch.
        if (
            torch.is_grad_enabled()
            or torch._C._are_functorch_transforms_active()
            or torch._C._functorch.is_legacy_batchedtensor(grad_output)
        ):
            slope = _differentiable_slope(*ctx.saved_tensors, ctx.inv_step)
            grad_distance = (grad_output * slope).sum(dim=-1)
        else:
            grad_distance = _launch_quintic(
                *ctx.saved_tensors, ctx.inv_step, grad_output
            )
        return grad_distance, None, None, None

    @staticmethod
    def jvp(ctx, tangent, _pair, _coefficients, _step):
        return (
            _differentiable_slope(*ctx.saved_tensors, ctx.inv_step) * tangent[:, None]
        )


def xpu_quintic_lookup(distance, pair_index, coefficients, inv_step):
    """Evaluate a frozen uniform table [pair, interval, degree, channel] on XPU.

    The caller supplies one directed pair ID and an in-domain radius per edge.
    A regular force calculation runs both Horner evaluation and the contracted
    adjoint in Triton. Higher-order derivatives use a differentiable ATen adjoint.
    """
    if distance.device.type != "xpu":
        raise RuntimeError("Fused quintic lookup requires an Intel XPU")
    if (
        distance.ndim != 1
        or distance.layout != torch.strided
        or distance.is_neg()
        or distance.dtype not in (torch.float32, torch.float64)
        or pair_index.shape != distance.shape
        or pair_index.dtype != torch.long
        or pair_index.device != distance.device
        or pair_index.layout != torch.strided
        or pair_index.is_neg()
        or coefficients.ndim != 4
        or coefficients.shape[2] != 6
        or min(coefficients.shape) == 0
        or coefficients.device != distance.device
        or coefficients.dtype != distance.dtype
        or not coefficients.is_contiguous()
        or coefficients.is_neg()
        or coefficients.requires_grad
        or not isinstance(inv_step, (int, float))
        or not math.isfinite(inv_step)
        or inv_step <= 0
    ):
        raise ValueError(
            "Invalid fused quintic inputs, table layout, or inverse grid spacing"
        )
    triton, kernel = _load_kernel()
    if not isinstance(kernel, triton.runtime.jit.JITFunction):
        raise RuntimeError(
            "Fused quintic lookup requires native JIT, disable TRITON_INTERPRET"
        )
    if _fast_math_enabled(triton):
        raise RuntimeError(
            "Fused quintic lookup requires Intel Triton fast math disabled"
        )
    return _XpuQuintic.apply(distance, pair_index, coefficients, float(inv_step))
