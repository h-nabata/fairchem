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

from .portable_wigner import consumer_adjoint
from .wigner_topology import kernel_indices
from .xe_kernels import record_xe_call, use_xe_wigner
from .xpu_wigner_kernels import _require_strict_math


def _fma_options(mode: str):
    """Specialize each launch without changing the process-wide fast math knob."""
    if mode not in ("off", "on", "explicit"):
        raise ValueError("FAIRCHEM_XPU_WIGNER_FMA must be off, on or explicit")
    # For explicit FMA contract only the expressions marked with tl.fma.
    return {"enable_fp_fusion": mode == "on", "EXPLICIT_FMA": mode == "explicit"}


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
def _slab_row(g0, g1, g2, edge, coefficient, channels: tl.constexpr):
    slab, row = _packed(coefficient)
    return tl.where(
        slab == 0,
        g0 + (edge * 3 + row) * channels,
        tl.where(
            slab == 1,
            g1 + (edge * 4 + row) * channels,
            g2 + (edge * 2 + row) * channels,
        ),
    )


@triton.jit
def _row_block(row):
    first = tl.where(row == 0, 0, tl.where(row < 4, 1, 4))
    width = tl.where(row == 0, 1, tl.where(row < 4, 3, 5))
    base = tl.where(row == 0, 0, tl.where(row < 4, 1, 10))
    return first, width, base


@triton.jit
def _edge_slabs(
    G0,
    G1,
    G2,
    W,
    INDEX,
    NODE,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    EXPLICIT_FMA: tl.constexpr,
):
    edge = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    atom = tl.load(INDEX + edge).to(tl.int64)
    first, width, base = _row_block(row)
    block = W + edge * 35 + base
    output = tl.full((BLOCK,), 0, tl.float32)
    for j in tl.static_range(5):
        source = _slab_row(G0, G1, G2, edge, first + j, C)
        # Normalize mixed scalar and vector masks to boolean lanes also in the Triton interpreter.
        feature = tl.load(source + lane, ((lane < C) & (width > j)) != 0, 0)
        weight = tl.load(block + (row - first) * width + j, width > j, 0)
        if EXPLICIT_FMA:
            output = tl.fma(weight, feature, output)
        else:
            output += weight * feature
    tl.atomic_add(NODE + (atom * 9 + row) * C + lane, output, lane < C, sem="relaxed")


@triton.jit(do_not_specialize=["edges"], do_not_specialize_on_alignment=["edges"])
def _edge_slabs_adjoint(
    G0,
    G1,
    G2,
    W,
    INDEX,
    GRAD,
    D0,
    D1,
    D2,
    DW,
    edges,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    EDGE_TILE: tl.constexpr,
    EXPLICIT_FMA: tl.constexpr,
):
    # The adjoint writes disjoint edge gradients. Group edges within a workgroup
    # and reduce each Wigner coefficient across channels independently.
    edge = tl.program_id(0).to(tl.int64) * EDGE_TILE + tl.arange(0, EDGE_TILE)
    row = tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    live = edge < edges
    mask = live[:, None] & (lane[None, :] < C)
    atom = tl.load(INDEX + edge, live, 0).to(tl.int64)
    first, width, base = _row_block(row)
    local_row = row - first
    weight_base = edge * 35 + base
    node_base = (atom * 9 + first) * C
    incoming = tl.load(
        GRAD + (node_base + local_row * C)[:, None] + lane[None, :], mask, 0
    )
    out = tl.full((EDGE_TILE, BLOCK), 0, tl.float32)
    for j in tl.static_range(5):
        valid = (mask & (width > j)) != 0
        source = _slab_row(G0, G1, G2, edge, first + j, C)
        feature = tl.load(source[:, None] + lane[None, :], valid, 0)
        tl.store(
            DW + weight_base + local_row * width + j,
            tl.sum(incoming * feature, 1),
            (live & (width > j)) != 0,
        )
        weight = tl.load(
            W + weight_base + j * width + local_row, (live & (width > j)) != 0, 0
        )
        value = tl.load(GRAD + (node_base + j * C)[:, None] + lane[None, :], valid, 0)
        if EXPLICIT_FMA:
            out = tl.fma(weight[:, None], value, out)
        else:
            out += weight[:, None] * value
    dest = _slab_row(D0, D1, D2, edge, row, C)
    tl.store(dest[:, None] + lane[None, :], out, mask)


@triton.jit
def _xe_adjoint_block(
    G0,
    G1,
    G2,
    W,
    GRAD,
    D0,
    D1,
    D2,
    DW,
    edge,
    atom,
    START: tl.constexpr,
    WIDTH: tl.constexpr,
    OFFSET: tl.constexpr,
):
    lane = tl.arange(0, 128)
    node = GRAD + (atom * 9 + START) * 128 + lane
    # Retain just WIDTH rows (at most five) of the node gradient. Streaming
    # one packed column at a time reuses it for every row of dW = dY X^T
    # while accumulating dX = W^T dY in the original FP32 row order.
    gradient = ()
    for row in tl.static_range(WIDTH):
        gradient += (tl.load(node + row * 128),)
    for col in tl.static_range(WIDTH):
        source = _slab_row(G0, G1, G2, edge, START + col, 128)
        feature = tl.load(source + lane)
        out = tl.full((128,), 0, tl.float32)
        for row in tl.static_range(WIDTH):
            at = edge * 35 + OFFSET + row * WIDTH + col
            tl.store(DW + at, tl.sum(gradient[row] * feature, 0))
            out += gradient[row] * tl.load(W + at)
        dest = _slab_row(D0, D1, D2, edge, START + col, 128)
        tl.store(dest + lane, out)


@triton.jit
def _xe_scatter_adjoint(G0, G1, G2, W, INDEX, GRAD, D0, D1, D2, DW):
    # One Xe subgroup covers 128 channels, one edge and all three degrees.
    # Static block sizes let the compiler resolve every M-major slab pointer
    # without padded rows or a cross-subgroup reduction.
    edge = tl.program_id(0).to(tl.int64)
    atom = tl.load(INDEX + edge).to(tl.int64)
    _xe_adjoint_block(G0, G1, G2, W, GRAD, D0, D1, D2, DW, edge, atom, 0, 1, 0)
    _xe_adjoint_block(G0, G1, G2, W, GRAD, D0, D1, D2, DW, edge, atom, 1, 3, 1)
    _xe_adjoint_block(G0, G1, G2, W, GRAD, D0, D1, D2, DW, edge, atom, 4, 5, 10)


def _validate(g0, g1, g2, w, target, nodes, channels):
    if not (
        0 < channels <= 256
        and nodes >= 0
        and (target.ndim == 1 or (target.ndim == 2 and target.shape[0] == 2))
    ):
        raise ValueError("invalid node, edge or channel dimensions")
    edges = target.shape[-1]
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
    index = kernel_indices(target, nodes)
    return index[1] if index.ndim == 2 else index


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
    fma: str = "off",
) -> torch.Tensor:
    _require_strict_math()
    options = _fma_options(fma)
    target = _validate(g0, g1, g2, w, target, nodes, channels)
    edges = target.numel()
    result = g0.new_zeros((nodes, 9, channels))
    if edges:
        values = [a.resolve_neg().contiguous() for a in (g0, g1, g2, w, target)]
        with torch.xpu.device(g0.device):
            _edge_slabs[(edges, 9)](
                *values,
                result,
                channels,
                triton.next_power_of_2(channels),
                num_warps=4,
                **options,
            )
    return result


@scatter.register_fake
def _fake_scatter(g0, g1, g2, w, target, nodes, channels, fma="off"):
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
    fma: str = "off",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _require_strict_math()
    options = _fma_options(fma)
    if (
        grad.ndim != 3
        or grad.shape[1:] != (9, channels)
        or grad.device != g0.device
        or grad.dtype != g0.dtype
    ):
        raise ValueError("invalid node gradient")
    target = _validate(g0, g1, g2, w, target, grad.shape[0], channels)
    outputs = tuple(
        torch.empty_like(a, memory_format=torch.contiguous_format)
        for a in (g0, g1, g2, w)
    )
    if target.numel():
        values = [a.resolve_neg().contiguous() for a in (g0, g1, g2, w, target, grad)]
        with torch.xpu.device(grad.device):
            if channels == 128 and fma == "off" and use_xe_wigner():
                _xe_scatter_adjoint[(target.numel(),)](
                    *values, *outputs, num_warps=1, enable_fp_fusion=False
                )
                record_xe_call("consumer")
                return outputs
            edge_tile = 8 if channels == 128 else 1
            _edge_slabs_adjoint[(triton.cdiv(target.numel(), edge_tile), 9)](
                *values,
                *outputs,
                target.numel(),
                channels,
                triton.next_power_of_2(channels),
                edge_tile,
                num_warps=4,
                **options,
            )
    return outputs


@_adjoint.register_fake
def _fake_adjoint(grad, g0, g1, g2, w, target, channels, fma="off"):
    return tuple(
        torch.empty_like(a, memory_format=torch.contiguous_format)
        for a in (g0, g1, g2, w)
    )


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:5])
    ctx.channels = inputs[6]
    ctx.fma = inputs[7]


def _backward(ctx, grad):
    g0, g1, g2, w, target = ctx.saved_tensors
    if torch.is_grad_enabled():
        if target.ndim == 2:
            target = kernel_indices(target, grad.shape[0])[1]
        grads = consumer_adjoint(grad, g0, g1, g2, w, target, ctx.channels)
    else:
        grads = _adjoint(grad, g0, g1, g2, w, target, ctx.channels, ctx.fma)
    return (*grads, None, None, None, None)


scatter.register_autograd(_backward, setup_context=_setup)
