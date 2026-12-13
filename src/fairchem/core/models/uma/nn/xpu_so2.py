"""FP32 Xe kernels for the frozen, nonzero-order UMA-S SO(2) linear maps.

Weights remain in checkpoint order [A; B]. Each program reuses the two
weight tiles for both real and imaginary output tiles. The input-adjoint
loads the same storage with transposed strides and conjugates the sign.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .xe_kernels import record_xe_call
from .xpu_wigner_kernels import _require_strict_math


@triton.jit(do_not_specialize=["edges"], do_not_specialize_on_alignment=["edges"])
def _xe_so2_mm(
    X,
    WEIGHT,
    Y,
    edges,
    row_stride,
    K: tl.constexpr,
    N: tl.constexpr,
    ADJOINT: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # K and N are half the input and output widths of *this* operation.
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    if WIDE:
        rows = rows.to(tl.int64)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, BLOCK_K)
    real = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    imag = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for tile in range(K // BLOCK_K):
        k = tile * BLOCK_K + inner
        xp = X + rows[:, None] * row_stride + k[None, :]
        xr = tl.load(xp, rows[:, None] < edges, 0)
        xi = tl.load(xp + K, rows[:, None] < edges, 0)
        if ADJOINT:
            wp = WEIGHT + k[:, None] * N + cols[None, :]
        else:
            wp = WEIGHT + k[:, None] + cols[None, :] * K
        a = tl.load(wp)
        b = tl.load(wp + K * N)
        real = tl.dot(xr, a, real, input_precision="ieee")
        imag = tl.dot(xi, a, imag, input_precision="ieee")
        # Apply the negative sign to the accumulator, keeping both input
        # tiles reusable in their native Xe dot layout.
        if ADJOINT:
            real = tl.dot(xi, b, real, input_precision="ieee")
            imag = -tl.dot(xr, b, -imag, input_precision="ieee")
        else:
            real = -tl.dot(xi, b, -real, input_precision="ieee")
            imag = tl.dot(xr, b, imag, input_precision="ieee")
    output = Y + rows[:, None] * (2 * N) + cols[None, :]
    tl.store(output, real, rows[:, None] < edges)
    tl.store(output + N, imag, rows[:, None] < edges)


def _apply(x, weight, *, adjoint):
    _require_strict_math()
    if (
        x.ndim != 2
        or weight.ndim != 2
        or weight.requires_grad
        or x.dtype != torch.float32
        or weight.dtype != torch.float32
        or weight.device != x.device
        or x.layout != torch.strided
        or weight.layout != torch.strided
    ):
        raise ValueError("expected FP32 matrices and frozen weights on one device")
    rows, cols = weight.shape
    k, n = (rows // 2, cols) if adjoint else (cols, rows // 2)
    if (
        not k
        or not n
        or rows % 64
        or cols % 32
        or x.shape[1] != 2 * k
        or weight.numel() >= 2**31
    ):
        raise ValueError("invalid packed SO(2) dimensions")
    edges = x.shape[0]
    output = x.new_empty((edges, 2 * n))
    if not edges:
        return output
    x = x.resolve_neg()
    if x.stride(1) != 1:
        x = x.contiguous()
    weight = weight.resolve_neg().contiguous()
    wide = edges * max(x.stride(0), 2 * k, 2 * n) >= 2**31
    # At K=512, N=256 the B70 offline compiler spills for 32x32x16.
    # Both directions fit without spills at the shorter reduction tile.
    bm, bn, bk = 32, 32, 8
    grid = (triton.cdiv(edges, bm), n // bn)
    with torch.xpu.device(x.device):
        _xe_so2_mm[grid](
            x,
            weight,
            output,
            edges,
            x.stride(0),
            k,
            n,
            adjoint,
            wide,
            bm,
            bn,
            bk,
            num_warps=4,
            num_stages=1,
            grf_mode="256",
            enable_fp_fusion=False,
        )
    record_xe_call("so2_dx" if adjoint else "so2")
    return output


@torch.library.custom_op(
    "fairchem_xpu::so2_packed_mm", mutates_args=(), device_types="xpu"
)
def packed_mm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Apply [A, -B; B, A] using a frozen [A; B] weight matrix."""
    return _apply(x, weight, adjoint=False)


@packed_mm.register_fake
def _fake_mm(x, weight):
    return x.new_empty((x.shape[0], weight.shape[0]))


@torch.library.custom_op(
    "fairchem_xpu::so2_packed_dx", mutates_args=(), device_types="xpu"
)
def _packed_dx(grad: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return _apply(grad, weight, adjoint=True)


@_packed_dx.register_fake
def _fake_dx(grad, weight):
    return grad.new_empty((grad.shape[0], 2 * weight.shape[1]))


def _setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[1])


def _backward(ctx, grad):
    (weight,) = ctx.saved_tensors
    if torch.is_grad_enabled():
        # Leave higher-order derivatives and batched VJPs to PyTorch.
        a, b = weight.chunk(2, dim=0)
        block = torch.cat((torch.cat((a, -b), 1), torch.cat((b, a), 1)))
        return grad @ block, None
    return _packed_dx(grad, weight), None


packed_mm.register_autograd(_backward, setup_context=_setup)
