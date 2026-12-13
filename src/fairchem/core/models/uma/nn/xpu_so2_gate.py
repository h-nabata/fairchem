"""FP32 Xe gate between the two SO(2) projections of UMA-S.

One lane handles a channel of one edge. The same two gates apply to both
signs of each nonzero order. Recomputing them in backward removes the need
for a separate saved gate tensor or any scatter/reduction across lanes.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.intel import libdevice

from .activation import GateActivation, _packed_gate_differentiable_backward
from .so2_layers import SO2_Conv1_WithRadialBlock
from .xe_kernels import record_xe_call
from .xpu_wigner_kernels import _require_strict_math


@triton.jit
def _load_x0(X0, BIAS, x, c, valid, slot: tl.constexpr):
    value = tl.load(X0 + x + slot * 128, valid, 0.0)
    if BIAS is not None:
        value += tl.load(BIAS + c + slot * 128)
    return value


@triton.jit(do_not_specialize=["edges"], do_not_specialize_on_alignment=["edges"])
def _gate_forward(X0, X1, X2, Y0, Y1, Y2, edges, BLOCK: tl.constexpr, BIAS=None):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    e = i // 128
    c = i % 128
    valid = e < edges
    x = e * 640 + c
    y = e * 384 + c
    m1 = e * 512 + c
    m2 = e * 256 + c

    a = _load_x0(X0, BIAS, x, c, valid, 0)
    b = _load_x0(X0, BIAS, x, c, valid, 1)
    scalar = _load_x0(X0, BIAS, x, c, valid, 2)
    g1 = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-a))
    g2 = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-b))
    silu = tl.math.div_rn(scalar, 1.0 + libdevice.exp(-scalar))

    tl.store(Y0 + y, silu, valid)
    tl.store(Y0 + y + 128, _load_x0(X0, BIAS, x, c, valid, 3) * g1, valid)
    tl.store(Y0 + y + 256, _load_x0(X0, BIAS, x, c, valid, 4) * g2, valid)
    gates = (g1, g2, g1, g2)
    for j in tl.static_range(4):
        pos = m1 + j * 128
        tl.store(Y1 + pos, tl.load(X1 + pos, valid, 0.0) * gates[j], valid)
    for j in tl.static_range(2):
        pos = m2 + j * 128
        tl.store(Y2 + pos, tl.load(X2 + pos, valid, 0.0) * g2, valid)


@triton.jit(do_not_specialize=["edges"], do_not_specialize_on_alignment=["edges"])
def _gate_backward(
    X0, X1, X2, DY0, DY1, DY2, DX0, DX1, DX2, edges, BLOCK: tl.constexpr, BIAS=None
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    e = i // 128
    c = i % 128
    valid = e < edges
    x = e * 640 + c
    y = e * 384 + c
    m1 = e * 512 + c
    m2 = e * 256 + c

    a = _load_x0(X0, BIAS, x, c, valid, 0)
    b = _load_x0(X0, BIAS, x, c, valid, 1)
    scalar = _load_x0(X0, BIAS, x, c, valid, 2)
    g1 = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-a))
    g2 = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-b))
    s = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-scalar))
    ds = tl.load(DY0 + y, valid, 0.0) * s * (1.0 + scalar * (1.0 - s))
    tl.store(DX0 + x + 256, ds, valid)

    # Keep each sign pair together, as in the broadcast adjoint of
    # forward_m_blocks. Degree 2 also receives the m=2 contributions.
    dg2 = ()
    for j in tl.static_range(2):
        pos = m2 + j * 128
        dy = tl.load(DY2 + pos, valid, 0.0)
        tl.store(DX2 + pos, dy * g2, valid)
        dg2 += (dy * tl.load(X2 + pos, valid, 0.0),)

    gates = (g1, g2)
    for j in tl.static_range(2):
        pos = m1 + j * 128
        gate = gates[j]
        real = tl.load(DY1 + pos, valid, 0.0)
        imag = tl.load(DY1 + pos + 256, valid, 0.0)
        tl.store(DX1 + pos, real * gate, valid)
        tl.store(DX1 + pos + 256, imag * gate, valid)
        dg = real * tl.load(X1 + pos, valid, 0.0)
        dg += imag * tl.load(X1 + pos + 256, valid, 0.0)
        if j == 1:
            dg += dg2[0] + dg2[1]
        zero = tl.load(DY0 + y + (j + 1) * 128, valid, 0.0)
        tl.store(DX0 + x + (j + 3) * 128, zero * gate, valid)
        dg += zero * _load_x0(X0, BIAS, x, c, valid, j + 3)
        tl.store(DX0 + x + j * 128, dg * (1.0 - gate) * gate, valid)


def _inputs(x0, x1, x2, bias, grads=()):
    _require_strict_math()
    if bias is not None and (bias.shape != (640,) or bias.requires_grad):
        raise ValueError("expected a frozen SO(2) bias of width 640")
    args = (x0, x1, x2, *grads)
    widths = (640, 512, 256) + ((384, 512, 256) if grads else ())
    if x0.ndim != 2 or any(
        x.shape != (x0.shape[0], width) for x, width in zip(args, widths, strict=True)
    ):
        raise ValueError("invalid packed SO(2) gate dimensions")
    if bias is not None:
        args += (bias,)
    if any(
        t.dtype != torch.float32 or t.layout != torch.strided or t.device != x0.device
        for t in args
    ):
        raise ValueError("expected FP32 SO(2) tensors on one device")
    return tuple(t.resolve_neg().contiguous() for t in args)


def _outputs(x0, widths):
    return tuple(x0.new_empty((x0.shape[0], w)) for w in widths)


@torch.library.custom_op("fairchem_xpu::so2_gate", mutates_args=(), device_types="xpu")
def packed_gate(
    x0: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map conv1 GEMM outputs directly into the three conv2 input layouts."""
    args = _inputs(x0, x1, x2, bias)
    out = _outputs(x0, (384, 512, 256))
    edges = x0.shape[0]
    if edges:
        with torch.xpu.device(x0.device):
            _gate_forward[(edges,)](
                *args[:3],
                *out,
                edges,
                128,
                *args[3:],
                num_warps=4,
                enable_fp_fusion=False,
            )
        record_xe_call("gate")
    return out


@packed_gate.register_fake
def _fake_gate(x0, x1, x2, bias=None):
    return _outputs(x0, (384, 512, 256))


@torch.library.custom_op(
    "fairchem_xpu::so2_gate_dx", mutates_args=(), device_types="xpu"
)
def _gate_dx(
    x0: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    dy0: torch.Tensor,
    dy1: torch.Tensor,
    dy2: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    args = _inputs(x0, x1, x2, bias, (dy0, dy1, dy2))
    out = _outputs(x0, (640, 512, 256))
    edges = x0.shape[0]
    if edges:
        with torch.xpu.device(x0.device):
            _gate_backward[(edges,)](
                *args[:6],
                *out,
                edges,
                128,
                *args[6:],
                num_warps=4,
                enable_fp_fusion=False,
            )
        record_xe_call("gate_dx")
    return out


@_gate_dx.register_fake
def _fake_dx(x0, x1, x2, dy0, dy1, dy2, bias=None):
    return _outputs(x0, (640, 512, 256))


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _backward(ctx, dy0, dy1, dy2):
    x0, x1, x2, bias = ctx.saved_tensors
    if torch.is_grad_enabled():
        # The differentiable reference uses only ordinary PyTorch operations.
        grads = _packed_gate_differentiable_backward(
            dy0, dy1, dy2, x0 if bias is None else x0 + bias, x1, x2, 128
        )
    else:
        grads = _gate_dx(x0, x1, x2, dy0, dy1, dy2, bias)
    return (*grads, None)


packed_gate.register_autograd(_backward, setup_context=_setup)


def _hooked(layer):
    return (
        layer._forward_hooks
        or layer._forward_pre_hooks
        or layer._backward_hooks
        or layer._backward_pre_hooks
    )


def project_and_gate(conv, activation, m0, m1, m2):
    """Use vendor GEMMs, moving the scalar projection bias into the fused gate.

    The gate consumes both signs of every order at once. Keeping the M-major
    slabs separate also gives the three input adjoints their final layouts.
    Return None before doing any work if a layer needs its usual module calls.
    """
    if (
        type(conv) is not SO2_Conv1_WithRadialBlock
        or conv.training
        or conv.lmax != 2
        or conv.mmax != 2
        or conv.m_output_channels != 128
        or conv.extra_m0_output_channels != 256
        or type(activation) is not GateActivation
        or activation.training
        or not activation.m_prime
        or activation.lmax != 2
        or activation.mmax != 2
        or activation.num_channels != 128
        or type(activation.scalar_act) is not torch.nn.SiLU
        or activation.scalar_act.inplace
        or type(activation.gate_act) is not torch.nn.Sigmoid
        or torch.is_autocast_enabled("xpu")
        or torch.are_deterministic_algorithms_enabled()
        or torch._C._are_functorch_transforms_active()
        or torch.autograd.forward_ad._current_level >= 0
    ):
        return None
    fc = conv.fc_m0
    if (
        type(fc) is not torch.nn.Linear
        or fc.bias is None
        or fc.out_features != 640
        or fc.bias.requires_grad
        or fc.weight.requires_grad
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
        or torch.nn.modules.module._global_backward_hooks
        or torch.nn.modules.module._global_backward_pre_hooks
        or _hooked(fc)
        or _hooked(activation.gate_act)
        or _hooked(activation.scalar_act)
        or any(x.dtype != torch.float32 for x in (m0, m1, m2, fc.weight, fc.bias))
    ):
        return None
    order1, order2 = conv.so2_m_conv
    return packed_gate(
        m0 @ fc.weight.T,
        order1.packed_linear(m1),
        order2.packed_linear(m2),
        fc.bias,
    )
