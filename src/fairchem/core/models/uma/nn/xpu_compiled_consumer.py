"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

L=2 edge scatter and its first derivative for compiled FP32 XPU inference.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .portable_wigner import _check_kernel_indices, consumer_adjoint
from .xpu_wigner_kernels import _require_strict_math


@triton.jit
def _packed(coefficient):
    # L-major coefficient -> packed M-major slab and its row.
    slab = tl.where(
        (coefficient == 0) | (coefficient == 2) | (coefficient == 6),
        0,
        tl.where((coefficient == 4) | (coefficient == 8), 2, 1),
    )
    row = tl.where(
        coefficient == 2,
        1,
        tl.where(
            coefficient == 6,
            2,
            tl.where(
                coefficient == 1,
                2,
                tl.where(
                    coefficient == 5,
                    3,
                    tl.where((coefficient == 7) | (coefficient == 4), 1, 0),
                ),
            ),
        ),
    )
    return slab, row


@triton.jit
def _edge_slabs(
    G0,
    G1,
    G2,
    W,
    INDEX,
    NODE,
    D0,
    D1,
    D2,
    DW,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    edge = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    atom = tl.load(INDEX + edge).to(tl.int64)
    first = tl.where(row == 0, 0, tl.where(row < 4, 1, 4))
    width = tl.where(row == 0, 1, tl.where(row < 4, 3, 5))
    base = tl.where(row == 0, 0, tl.where(row < 4, 1, 10))
    block = W + edge * 35 + base
    output = tl.full((BLOCK,), 0, tl.float32)
    if BACKWARD:
        incoming = tl.load(NODE + (atom * 9 + row) * C + lane, lane < C, 0)
    for j in tl.static_range(5):
        valid = ((lane < C) & (width > j)).to(tl.int1)
        slab, idx = _packed(first + j)
        source = tl.where(
            slab == 0,
            G0 + edge * (3 * C),
            tl.where(slab == 1, G1 + edge * (4 * C), G2 + edge * (2 * C)),
        )
        feature = tl.load(source + idx * C + lane, valid, 0)
        wij = (row - first) * width + j
        if BACKWARD:
            tl.store(
                DW + edge * 35 + base + wij, tl.sum(incoming * feature, 0), width > j
            )
            weight = tl.load(block + j * width + row - first, width > j, 0)
            value = tl.load(NODE + (atom * 9 + first + j) * C + lane, valid, 0)
        else:
            weight = tl.load(block + wij, width > j, 0)
            value = feature
        output += weight * value
    if BACKWARD:
        slab, idx = _packed(row)
        out = tl.where(
            slab == 0,
            D0 + edge * (3 * C),
            tl.where(slab == 1, D1 + edge * (4 * C), D2 + edge * (2 * C)),
        )
        tl.store(out + idx * C + lane, output, lane < C)
    else:
        tl.atomic_add(
            NODE + (atom * 9 + row) * C + lane, output, lane < C, sem="relaxed"
        )


def _validate(g0, g1, g2, w, target, nodes, channels):
    edges = target.numel()
    if not (0 < channels <= 256 and nodes >= 0) or target.ndim != 1:
        raise ValueError("invalid node, edge or channel dimensions")
    if target.dtype not in (torch.int32, torch.int64) or target.device != g0.device:
        raise ValueError("indices must be integers on the feature device")
    if (
        w.shape != (edges, 35)
        or any(
            a.shape != (edges, n * channels) for a, n in zip((g0, g1, g2), (3, 4, 2))
        )
        or any(
            a.device != g0.device or a.dtype != torch.float32 for a in (g0, g1, g2, w)
        )
    ):
        raise ValueError("invalid l=2 Wigner or packed M-major features")
    _check_kernel_indices(target, nodes)


@torch.library.custom_op(
    "fairchem_xpu::wigner_scatter", mutates_args=(), device_types="xpu"
)
def scatter(
    g0: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    w: torch.Tensor,
    target: torch.Tensor,
    nodes: int,
    channels: int,
) -> torch.Tensor:
    _require_strict_math()
    _validate(g0, g1, g2, w, target, nodes, channels)
    edges = target.numel()
    result = g0.new_zeros((nodes, 9, channels))
    if edges:
        values = [a.resolve_neg().contiguous() for a in (g0, g1, g2, w, target)]
        with torch.xpu.device(g0.device):
            _edge_slabs[(edges, 9)](
                *values,
                result,
                g0,
                g1,
                g2,
                w,
                channels,
                triton.next_power_of_2(channels),
                False,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return result


@scatter.register_fake
def _fake_scatter(g0, g1, g2, w, target, nodes, channels):
    return g0.new_empty((nodes, 9, channels))


@torch.library.custom_op(
    "fairchem_xpu::wigner_scatter_adjoint", mutates_args=(), device_types="xpu"
)
def _adjoint(
    grad: torch.Tensor,
    g0: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    w: torch.Tensor,
    target: torch.Tensor,
    channels: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _require_strict_math()
    if (
        grad.ndim != 3
        or grad.shape[1:] != (9, channels)
        or grad.device != g0.device
        or grad.dtype != g0.dtype
    ):
        raise ValueError("invalid node gradient")
    _validate(g0, g1, g2, w, target, grad.shape[0], channels)
    outputs = tuple(
        torch.empty_like(a, memory_format=torch.contiguous_format)
        for a in (g0, g1, g2, w)
    )
    if target.numel():
        values = [a.resolve_neg().contiguous() for a in (g0, g1, g2, w, target, grad)]
        with torch.xpu.device(grad.device):
            _edge_slabs[(target.numel(), 9)](
                *values,
                *outputs,
                channels,
                triton.next_power_of_2(channels),
                True,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return outputs


@_adjoint.register_fake
def _fake_adjoint(grad, g0, g1, g2, w, target, channels):
    return tuple(
        torch.empty_like(a, memory_format=torch.contiguous_format)
        for a in (g0, g1, g2, w)
    )


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:5])
    ctx.channels = inputs[6]


def _backward(ctx, grad):
    g0, g1, g2, w, target = ctx.saved_tensors
    op = consumer_adjoint if torch.is_grad_enabled() else _adjoint
    return (*op(grad, g0, g1, g2, w, target, ctx.channels), None, None, None)


scatter.register_autograd(_backward, setup_context=_setup)
