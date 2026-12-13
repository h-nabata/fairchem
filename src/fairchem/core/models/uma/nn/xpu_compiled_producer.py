"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

Compact l=2 XPU gather, Wigner rotation, radial scaling and packed SO2 inputs.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from .portable_wigner import producer_adjoint
from .wigner_topology import kernel_indices
from .xe_kernels import record_xe_call, use_xe_wigner
from .xpu_compiled_consumer import _fma_options, _packed
from .xpu_wigner_kernels import _require_strict_math


@triton.jit
def _slab(G0, G1, G2, edge, coeff, STRIDE: tl.constexpr):
    slab, row = _packed(coeff)
    block = tl.where(
        slab == 0,
        G0 + edge * (3 * STRIDE),
        tl.where(slab == 1, G1 + edge * (4 * STRIDE), G2 + edge * (2 * STRIDE)),
    )
    return block + row * STRIDE


@triton.jit
def _radial_slot(local_row, DEGREE: tl.constexpr):
    order = tl.abs(local_row - DEGREE)
    return tl.where(order == 0, DEGREE, tl.where(order == 1, DEGREE + 2, 5))


@triton.jit
def _rotate_row(features, W, row, rows, WIDTH: tl.constexpr):
    weights = tl.load(W + row * WIDTH + rows, rows < WIDTH, 0)
    return tl.sum(features * weights[:, None], 0)


# Edge tiles retain the row pitch of the original [2, E] list. Keep the
# pitch dynamic as neighbors cross the cutoff during a trajectory.
@triton.jit(
    do_not_specialize=["INDEX_STRIDE"], do_not_specialize_on_alignment=["INDEX_STRIDE"]
)
def _producer_block(
    X,
    INDEX,
    W,
    RADIAL,
    G0,
    G1,
    G2,
    DX,
    DW,
    DR,
    INDEX_STRIDE,
    DEGREE: tl.constexpr,
    START: tl.constexpr,
    WIDTH: tl.constexpr,
    OFFSET: tl.constexpr,
    ROWS: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    BACKWARD: tl.constexpr,
    EXPLICIT_FMA: tl.constexpr,
):
    edge = tl.program_id(0).to(tl.int64)
    rows = tl.arange(0, ROWS)
    lane = tl.arange(0, BLOCK)
    valid = lane < 2 * C
    valid_rows = (rows[:, None] < WIDTH) & valid[None, :]
    atom = tl.load(INDEX + (lane // C).to(tl.int64) * INDEX_STRIDE + edge, valid, 0).to(
        tl.int64
    )
    node_indices = atom * (9 * C) + START * C + lane % C
    xs = tl.load(X + rows[:, None] * C + node_indices[None, :], valid_rows, 0)
    w_block = W + edge * 35 + OFFSET
    radial = RADIAL + edge * (12 * C)
    if BACKWARD:
        incoming_rows = _slab(G0, G1, G2, edge, rows + START, 2 * C)
        incoming = tl.load(incoming_rows[:, None] + lane[None, :], valid_rows, 0)
        radial_pos = _radial_slot(rows, DEGREE) * (2 * C)
        scales = tl.load(radial + radial_pos[:, None] + lane[None, :], valid_rows, 0)
        weighted = incoming * scales
    for o in tl.static_range(WIDTH):
        slot = _radial_slot(o, DEGREE) * (2 * C)
        scale = tl.load(radial + slot + lane, valid, 0)
        packed = _slab(G0, G1, G2, edge, o + START, 2 * C) + lane
        if BACKWARD:
            incoming_o = tl.load(packed, valid, 0)
            d_w = tl.sum(xs * (incoming_o * scale)[None, :], 1)
            tl.store(DW + edge * 35 + OFFSET + o * WIDTH + rows, d_w, rows < WIDTH)
            col = tl.load(w_block + rows * WIDTH + o, rows < WIDTH, 0)
            d_x = tl.sum(weighted * col[:, None], 0)
            tl.atomic_add(DX + node_indices + o * C, d_x, valid, sem="relaxed")
            # Opposite orders share their radial feature in each l block.
            # The first member writes the complete derivative for the pair.
            if o <= DEGREE:
                rotated = _rotate_row(xs, w_block, o, rows, WIDTH)
                d_r = incoming_o * rotated
                if o < DEGREE:
                    other = WIDTH - 1 - o
                    partner = _slab(G0, G1, G2, edge, other + START, 2 * C)
                    grad_other = tl.load(partner + lane, valid, 0)
                    # Keep the reduction tree for rotations in every mode.
                    paired = _rotate_row(xs, w_block, other, rows, WIDTH)
                    if EXPLICIT_FMA:
                        d_r = tl.fma(grad_other, paired, d_r)
                    else:
                        d_r += grad_other * paired
                tl.store(DR + edge * (12 * C) + slot + lane, d_r, valid)
        else:
            rotated = _rotate_row(xs, w_block, o, rows, WIDTH)
            tl.store(packed, rotated * scale, valid)


@triton.jit
def _add3(a, b, c, d, e, f):
    return a + d, b + e, c + f


@triton.jit
def _add5(a, b, c, d, e, f, g, h, i, j):
    return a + f, b + g, c + h, d + i, e + j


@triton.jit
def _xe_rotated(v, w, WIDTH: tl.constexpr, STRIDE: tl.constexpr):
    # Use the pairwise sums of the padded degree reduction, without computing
    # the three zero columns in degree 2. STRIDE selects W or W transpose.
    terms = ()
    for k in tl.static_range(WIDTH):
        terms += (v[k] * tl.load(w + k * STRIDE),)
    if WIDTH == 1:
        return terms[0]
    elif WIDTH == 3:
        return (terms[0] + terms[1]) + terms[2]
    else:
        return ((terms[0] + terms[1]) + (terms[2] + terms[3])) + terms[4]


@triton.jit(
    do_not_specialize=["INDEX_STRIDE"], do_not_specialize_on_alignment=["INDEX_STRIDE"]
)
def _xe_producer_adjoint(
    X,
    INDEX,
    W,
    RADIAL,
    G0,
    G1,
    G2,
    DX,
    DW,
    DR,
    INDEX_STRIDE,
    DEGREE: tl.constexpr,
    START: tl.constexpr,
    WIDTH: tl.constexpr,
    OFFSET: tl.constexpr,
):
    # UMA-S: one endpoint pair fills exactly 256 channels. Keeping rows in
    # static tuples avoids the padded [8, 256] tensors of the generic adjoint.
    edge = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, 256)
    src = tl.load(INDEX + edge).to(tl.int64)
    dst = tl.load(INDEX + edge + INDEX_STRIDE).to(tl.int64)
    node = (tl.where(lane < 128, src, dst) * 9 + START) * 128 + lane % 128
    w = W + edge * 35 + OFFSET
    features = ()
    incoming = ()
    weighted = ()
    for k in tl.static_range(WIDTH):
        features += (tl.load(X + node + k * 128),)
        row = _slab(G0, G1, G2, edge, k + START, 256)
        value = tl.load(row + lane)
        incoming += (value,)
        slot = _radial_slot(k, DEGREE)
        scale = tl.load(RADIAL + edge * 1536 + slot * 256 + lane)
        weighted += (value * scale,)

    # Reduce a whole dW row in one operation. The components remain
    # independent but the subgroups exchange all of them at one barrier set.
    for i in tl.static_range(WIDTH):
        contributions = ()
        for j in tl.static_range(WIDTH):
            contributions += (features[j] * weighted[i],)
        if WIDTH == 5:
            dw = tl.reduce(contributions, 0, _add5)
        elif WIDTH == 3:
            dw = tl.reduce(contributions, 0, _add3)
        else:
            dw = (tl.sum(contributions[0], 0),)
        for j in tl.static_range(WIDTH):
            tl.store(DW + edge * 35 + OFFSET + i * WIDTH + j, dw[j])
        dx = _xe_rotated(weighted, w + i, WIDTH, WIDTH)
        tl.atomic_add(DX + node + i * 128, dx, sem="relaxed")
        if i <= DEGREE:
            dr = incoming[i] * _xe_rotated(features, w + i * WIDTH, WIDTH, 1)
            if i < DEGREE:
                dr += incoming[WIDTH - 1 - i] * _xe_rotated(
                    features, w + (WIDTH - 1 - i) * WIDTH, WIDTH, 1
                )
            slot = _radial_slot(i, DEGREE)
            tl.store(DR + edge * 1536 + slot * 256 + lane, dr)


def _validate(x, index, w, radial):
    if x.ndim != 3 or x.shape[1] != 9 or not 0 < x.shape[2] <= 256:
        raise ValueError(
            "l=2 features require [nodes, 9, channels] with 1 to 256 channels"
        )
    if (
        index.ndim != 2
        or index.shape[0] != 2
        or index.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("edge indices must be integers with shape [2, edges]")
    if any(t.device != x.device for t in (index, w, radial)) or any(
        t.dtype != torch.float32 for t in (x, w, radial)
    ):
        raise ValueError("Wigner and radial features must use FP32 on the node device")
    if w.shape != (index.shape[1], 35) or radial.shape != (
        index.shape[1],
        12 * x.shape[2],
    ):
        raise ValueError(
            "Wigner and radial sizes must match the edge count and channels"
        )
    return kernel_indices(index, x.shape[0])


def _large_grf_adjoint():
    mode = os.environ.get("FAIRCHEM_XPU_WIGNER_GRFS", "auto")
    if mode == "auto":
        return False
    if mode != "256":
        raise ValueError("FAIRCHEM_XPU_WIGNER_GRFS must be auto or 256")
    try:
        from triton.backends.intel.compiler import XPUOptions
    except ImportError:
        XPUOptions = None
    if not hasattr(XPUOptions, "grf_mode"):
        raise RuntimeError("256 GRFs require Intel Triton with grf_mode support")
    return True


def _launch(x, index, w, radial, g0, g1, g2, dx, dw, dr, backward, fma="off"):
    options = _fma_options(fma)
    edges, channels = w.shape[0], x.shape[2]
    if not edges:
        return
    index = index.resolve_neg()
    if index.stride(1) != 1:
        index = index.contiguous()
    index_stride = index.stride(0)
    block = triton.next_power_of_2(2 * channels)
    # B70 high-precision UMA-S uses 128 sphere channels. Fewer subgroups
    # per edge improve occupancy for its 256-lane endpoint pair.
    warps = 4
    if channels == 128:
        warps = 1 if backward else 2
    large_grf = channels == 128 and backward and _large_grf_adjoint()
    block_shapes = ((0, 0, 1, 0), (1, 1, 3, 1), (2, 4, 5, 10))
    with torch.xpu.device(x.device):
        if (
            channels == 128
            and backward
            and not large_grf
            and fma == "off"
            and use_xe_wigner()
        ):
            # B70, SIMD32: 1/2/4 subgroups keep all three degree blocks
            # spill-free in the strict FP32 offline compilation.
            for degree, start, width, offset in block_shapes:
                _xe_producer_adjoint[(edges,)](
                    x,
                    index,
                    w,
                    radial,
                    g0,
                    g1,
                    g2,
                    dx,
                    dw,
                    dr,
                    index_stride,
                    degree,
                    start,
                    width,
                    offset,
                    num_warps=(1, 2, 4)[degree],
                    enable_fp_fusion=False,
                )
            record_xe_call("producer")
            return
        for degree, start, width, offset in block_shapes:
            # Offline B70 disassembly shows fewer spills in this specialization.
            # Keep the measured launch settings unless explicitly requested.
            use_large = degree == 2 and large_grf
            _producer_block[(edges,)](
                x,
                index,
                w,
                radial,
                g0,
                g1,
                g2,
                dx,
                dw,
                dr,
                index_stride,
                degree,
                start,
                width,
                offset,
                triton.next_power_of_2(width),
                channels,
                block,
                backward,
                num_warps=2 if use_large else warps,
                **({"grf_mode": "256", **options} if use_large else options),
            )


@torch.library.custom_op(
    "fairchem_xpu::wigner_gather", mutates_args=(), device_types="xpu"
)
def gather(
    x: torch.Tensor,
    index: torch.Tensor,
    w: torch.Tensor,
    radial: torch.Tensor,
    fma: str = "off",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _require_strict_math()
    index = _validate(x, index, w, radial)
    x, w, radial = (a.resolve_neg().contiguous() for a in (x, w, radial))
    out = tuple(x.new_empty((w.shape[0], width * x.shape[2])) for width in (6, 8, 4))
    _launch(x, index, w, radial, *out, x, w, radial, False, fma)
    return out


@gather.register_fake
def _fake_gather(x, index, w, radial, fma="off"):
    return tuple(x.new_empty((w.shape[0], width * x.shape[2])) for width in (6, 8, 4))


@torch.library.custom_op(
    "fairchem_xpu::wigner_gather_adjoint", mutates_args=(), device_types="xpu"
)
def _adjoint(
    g0: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    x: torch.Tensor,
    index: torch.Tensor,
    w: torch.Tensor,
    radial: torch.Tensor,
    fma: str = "off",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _require_strict_math()
    index = _validate(x, index, w, radial)
    if any(
        g.shape != (w.shape[0], width * x.shape[2])
        or g.dtype != x.dtype
        or g.device != x.device
        for g, width in zip((g0, g1, g2), (6, 8, 4))
    ):
        raise ValueError("invalid packed M-major gradients")
    x, w, radial, g0, g1, g2 = (
        a.resolve_neg().contiguous() for a in (x, w, radial, g0, g1, g2)
    )
    dx, dw, dr = torch.zeros_like(x), torch.empty_like(w), torch.empty_like(radial)
    _launch(x, index, w, radial, g0, g1, g2, dx, dw, dr, True, fma)
    return dx, dw, dr


@_adjoint.register_fake
def _fake_adjoint(g0, g1, g2, x, index, w, radial, fma="off"):
    return tuple(
        torch.empty_like(a, memory_format=torch.contiguous_format)
        for a in (x, w, radial)
    )


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:4])
    ctx.fma = inputs[4]


def _backward(ctx, g0, g1, g2):
    x, index, w, radial = ctx.saved_tensors
    if torch.is_grad_enabled():
        dx, dw, dr = producer_adjoint(g0, g1, g2, x, index, w, radial, x.shape[2])
    else:
        dx, dw, dr = _adjoint(g0, g1, g2, x, index, w, radial, ctx.fma)
    return dx, None, dw, dr, None


gather.register_autograd(_backward, setup_context=_setup)
