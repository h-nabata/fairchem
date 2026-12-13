"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import copy
import math
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch.nn import Linear

from .matmul import linear_with_folded_batch
from .radial import RadialMLP
from .unified_radial import (
    RadialProjection,
    _record_cache_event,
    _tensor_cache_key,
    _wait_cache_event,
)
from .xe_kernels import use_so2_prepack, use_xe_so2

if TYPE_CHECKING:
    from fairchem.core.models.uma.common.so3 import CoefficientMapping


_PACK_DEPTH = ContextVar("uma_so2_prepack_depth", default=0)


def _has_forward_hooks(model):
    # A hook anywhere in the tree can change or replace a parameter between
    # preparation and a projection. Keep the original live-weight graph then.
    if (
        nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_forward_hooks
    ):
        return True
    return any(m._forward_pre_hooks or m._forward_hooks for m in model.modules())


def _eligible_so2_orders(backbone, model):
    if (
        torch._C._are_functorch_transforms_active()
        or torch.autograd.forward_ad._current_level >= 0
        or _has_forward_hooks(model)
    ):
        return
    for block in getattr(backbone, "blocks", ()):
        layer = getattr(block, "edge_wise", None)
        for name in ("so2_conv_1", "so2_conv_2"):
            conv = getattr(layer, name, None)
            for order in getattr(conv, "so2_m_conv", ()):
                if (
                    type(order) is SO2_m_Conv_Block
                    and type(order.fc) is Linear
                    and not order.training
                    and not getattr(order, "compact_weights", False)
                    and not getattr(order, "three_m", False)
                    and not order.fc.weight.requires_grad
                    and not order.fc.weight.is_inference()
                    and order.fc.weight.dtype == torch.float32
                ):
                    yield order


@contextmanager
def prepared_so2_weights(backbone, *, model=None):
    """Validate the frozen GEMM operands outside the compiled graph.

    Keep the selection local to the current prediction, including nested
    calls. Dynamo can reuse a graph across models of the same structure
    because neither a Python object ID nor a weight version enters it.
    """
    depth = _PACK_DEPTH.get() + 1
    token = _PACK_DEPTH.set(depth)
    scopes = []
    try:
        for order in _eligible_so2_orders(
            backbone, backbone if model is None else model
        ):
            order.block_weight()
            # The predictor serializes its own model. Restore each marker
            # even when a nested model or the compiled graph raises.
            scopes.append((order, order._pack_depth))
            order._pack_depth = depth
        yield
    finally:
        for order, previous in reversed(scopes):
            order._pack_depth = previous
        _PACK_DEPTH.reset(token)


class _FrozenSO2Linear(torch.autograd.Function):
    """Use a contiguous right operand for both GEMMs without a runtime copy."""

    @staticmethod
    def forward(ctx, x, forward_weight, adjoint_weight):
        ctx.save_for_backward(adjoint_weight)
        return x @ forward_weight

    @staticmethod
    def backward(ctx, grad):
        (adjoint_weight,) = ctx.saved_tensors
        return grad @ adjoint_weight, None, None


class SO2_m_Conv(torch.nn.Module):
    """
    SO(2) Conv: Perform an SO(2) convolution on features corresponding to +- m

    Args:
        m (int):                    Order of the spherical harmonic coefficients
        sphere_channels (int):      Number of spherical channels
        m_output_channels (int):    Number of output channels used during the SO(2) conv
        lmax (int):                 degrees (l)
        mmax (int):                 orders (m)
    """

    def __init__(
        self,
        m: int,
        sphere_channels: int,
        m_output_channels: int,
        lmax: int,
        mmax: int,
    ) -> None:
        super().__init__()

        self.m = m
        self.sphere_channels = sphere_channels
        self.m_output_channels = m_output_channels
        self.lmax = lmax
        self.mmax = mmax

        assert self.mmax >= m
        num_coefficents = self.lmax - m + 1
        num_channels = num_coefficents * self.sphere_channels

        self.out_channels_half = self.m_output_channels * (
            num_channels // self.sphere_channels
        )
        self.fc = Linear(
            num_channels,
            2 * self.out_channels_half,
            bias=False,
        )
        self.fc.weight.data.mul_(1 / math.sqrt(2))

    def forward(self, x_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if type(self.fc) is Linear:
            x_m = linear_with_folded_batch(x_m, self.fc.weight, self.fc.bias)
        else:
            x_m = self.fc(x_m)
        x_r_0, x_i_0, x_r_1, x_i_1 = x_m.reshape(
            x_m.shape[0], -1, self.out_channels_half
        ).split(1, dim=1)
        x_m_r = x_r_0 - x_i_1  # x_r[:, 0] - x_i[:, 1]
        x_m_i = x_r_1 + x_i_0  # x_r[:, 1] + x_i[:, 0]
        return (
            x_m_r.view(x_m.shape[0], -1, self.m_output_channels),
            x_m_i.view(x_m.shape[0], -1, self.m_output_channels),
        )


class SO2_m_Conv_Block(torch.nn.Module):
    """
    SO(2) Conv with block-diagonal matrix formulation for m > 0.

    Uses a single larger GEMM instead of the standard approach:
        [x_real, x_imag] @ [[W1, -W2], [W2, W1]]^T

    Preserves the mathematical operation while changing accumulation order.
    Throughput depends on the device and matrix dimensions.

    Args:
        m (int):                    Order of the spherical harmonic coefficients
        sphere_channels (int):      Number of spherical channels
        m_output_channels (int):    Number of output channels
        lmax (int):                 degrees (l)
        mmax (int):                 orders (m)
    """

    def __init__(
        self,
        m: int,
        sphere_channels: int,
        m_output_channels: int,
        lmax: int,
        mmax: int,
    ) -> None:
        super().__init__()

        self.m = m
        self.sphere_channels = sphere_channels
        self.m_output_channels = m_output_channels
        self.lmax = lmax
        self.mmax = mmax

        assert self.mmax >= m
        num_coefficents = self.lmax - m + 1
        num_channels = num_coefficents * self.sphere_channels

        self.out_channels_half = self.m_output_channels * (
            num_channels // self.sphere_channels
        )
        self.in_size = num_channels
        self.num_l = self.out_channels_half // self.m_output_channels

        self.fc = Linear(
            num_channels,
            2 * self.out_channels_half,
            bias=False,
        )
        self.fc.weight.data.mul_(1 / math.sqrt(2))

        self._pack_depth = 0
        self.compact_weights = False
        self.register_buffer("_w_block", None, persistent=False)
        self.register_buffer("_w_forward", None, persistent=False)
        self._w_block_key = None
        self._w_block_owner = ()
        self._w_block_stream = None
        self._w_block_event = None
        self.register_buffer("_w_sum", None, persistent=False)
        self._w_sum_meta = None

    def _apply(self, fn, recurse=True):
        self._w_block = None
        self._w_forward = None
        self._w_block_key = None
        self._w_block_owner = ()
        self._w_block_stream = None
        self._w_block_event = None
        self._w_sum = None
        self._w_sum_meta = None
        return super()._apply(fn, recurse=recurse)

    def __getstate__(self):
        state = super().__getstate__()
        state["_buffers"] = dict(state["_buffers"])
        state["_buffers"]["_w_block"] = None
        state["_buffers"]["_w_forward"] = None
        state["_w_block_key"] = None
        state["_w_block_owner"] = ()
        state["_pack_depth"] = 0
        state["_w_block_stream"] = None
        state["_w_block_event"] = None
        state["_buffers"]["_w_sum"] = None
        state["_w_sum_meta"] = None
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self._pack_depth = 0
        # Whole-module checkpoints can predate this derived buffer.
        if "_w_forward" not in self._buffers:
            self.register_buffer("_w_forward", None, persistent=False)
        if "_w_sum" not in self._buffers:
            self.register_buffer("_w_sum", None, persistent=False)
        self._w_sum_meta = None

    def _make_w_block(self) -> torch.Tensor:
        W1, W2 = self.fc.weight.split(self.out_channels_half, dim=0)
        return torch.cat(
            (torch.cat((W1, -W2), dim=1), torch.cat((W2, W1), dim=1)), dim=0
        ).contiguous()

    _derived_inference_buffers = frozenset({"_w_block", "_w_forward", "_w_sum"})

    @torch.inference_mode(False)
    @torch.no_grad()
    def _build_w_block(self, *, dual=False) -> None:
        """
        Cache a block matrix for frozen inference, tracking weight mutations.
        """
        self._w_block = self._make_w_block()
        self._w_forward = self._w_block.T.contiguous() if dual else None
        self._w_block_key = _tensor_cache_key(self.fc.weight)
        self._w_block_owner = (self.fc.weight,)
        self._w_block_event = _record_cache_event(self._w_block)
        self._w_block_stream = (
            torch.xpu.current_stream(self._w_block.device)
            if self._w_block.device.type == "xpu"
            else None
        )

    def _prepared_for_call(self):
        depth = _PACK_DEPTH.get()
        return depth != 0 and self._pack_depth == depth

    def block_weight(self) -> torch.Tensor:
        """
        Keep parameter gradients and never reuse stale inference weights.
        """
        # Compilers can fold this pure expression; avoid tracing Python cache
        # mutations or reading version counters inside the captured region.
        if torch.compiler.is_compiling():
            if self._prepared_for_call():
                return self._w_block
            return self._make_w_block()
        if use_so2_prepack() and (
            torch._C._are_functorch_transforms_active()
            or torch.autograd.forward_ad._current_level >= 0
        ):
            return self._make_w_block()
        if torch.is_grad_enabled() and self.fc.weight.requires_grad:
            block = self._make_w_block()
            # Keep only a detached snapshot for a later inference call. A
            # differentiable caller always builds its own fresh graph.
            self._w_block = block.detach()
            self._w_forward = None
            self._w_block_key = _tensor_cache_key(self.fc.weight)
            self._w_block_owner = (self.fc.weight,)
            self._w_block_event = _record_cache_event(self._w_block)
            self._w_block_stream = None
            return block
        key = _tensor_cache_key(self.fc.weight)
        # For B70 UMA-S m=1 keep a row-major RHS for each direction.
        # The two layouts are created under one version key and one event.
        dual = (
            use_so2_prepack()
            and self.m == 1
            and self.out_channels_half == 256
            and self.in_size in (256, 512)
            and key is not None
            and not self.training
            and not self.fc.weight.requires_grad
            and self.fc.weight.dtype == torch.float32
        )
        # Upstream whole-module checkpoints can contain an unversioned block.
        if (
            self._w_block is None
            or key is None
            or key != getattr(self, "_w_block_key", None)
            or (dual and self._w_forward is None)
        ):
            self._build_w_block(dual=dual)
        # The allocation stream already orders writes and controls lifetime.
        # Other streams still wait for the build and record allocator use.
        if (
            self._w_block.device.type == "xpu"
            and use_so2_prepack()
            and getattr(self, "_w_block_stream", None)
            == torch.xpu.current_stream(self._w_block.device)
        ):
            return self._w_block
        if self._w_forward is None:
            _wait_cache_event(self._w_block_event, self._w_block)
        else:
            _wait_cache_event(self._w_block_event, self._w_block, self._w_forward)
        return self._w_block

    def _weight_sum(self, a, b):
        # Let the compiler fold the sum. Reading a version counter or
        # changing Python cache state inside a captured graph is unsafe.
        if torch.compiler.is_compiling():
            return a + b
        if (
            torch._C._are_functorch_transforms_active()
            or torch.autograd.forward_ad._current_level >= 0
        ):
            # A transform-local tensor cannot be reused after its scope.
            return a + b
        key = _tensor_cache_key(self.fc.weight)
        if key is None:
            # Inference tensors cannot be saved as operands for force VJPs.
            return None
        meta = self._w_sum_meta
        if self._w_sum is None or meta is None or meta[0] != key:
            # Energy-only inference can warm this cache before a force/HVP
            # call. Its tensors must be usable by autograd on that call.
            with torch.inference_mode(False):
                self._w_sum = a + b
            # Retain the source parameter so a recycled id cannot match.
            self._w_sum_meta = (key, self.fc.weight, _record_cache_event(self._w_sum))
        else:
            _wait_cache_event(meta[2], self._w_sum)
        return self._w_sum

    def packed_linear(self, x):
        if not getattr(self, "compact_weights", False):
            if (
                x.device.type == "xpu"
                and use_xe_so2()
                and not self.training
                and not getattr(self, "three_m", False)
                and type(self.fc) is Linear
                and self.fc.bias is None
                and not self.fc.weight.requires_grad
                and x.dtype == self.fc.weight.dtype == torch.float32
                and x.device == self.fc.weight.device
                and x.ndim == 2
                and self.fc.weight.is_contiguous()
                and self.in_size % 32 == self.out_channels_half % 32 == 0
                and not torch.is_autocast_enabled("xpu")
                and not torch.are_deterministic_algorithms_enabled()
                and not torch._C._are_functorch_transforms_active()
                and torch.autograd.forward_ad._current_level < 0
            ):
                from .xpu_so2 import packed_mm

                return packed_mm(x, self.fc.weight)
            if (
                getattr(self, "three_m", False)
                and not self.training
                and type(self.fc) is Linear
                and self.fc.bias is None
                and not self.fc.weight.requires_grad
                and x.dtype == self.fc.weight.dtype == torch.float32
                and x.device.type in {"cpu", "xpu"}
                and not torch.is_autocast_enabled(x.device.type)
            ):
                a, b = self.fc.weight.chunk(2, dim=0)
                ab = self._weight_sum(a, b)
                if ab is None:
                    return x @ self.block_weight().T
                real, imag = x.chunk(2, dim=-1)
                p = real @ a.T
                q = imag @ b.T
                r = (real + imag) @ ab.T
                # Only the fresh GEMM result is overwritten. The three
                # products remain ordinary differentiable torch operations.
                return torch.cat((p - q, r.sub_(p).sub_(q)), dim=-1)
            block = self.block_weight()
            if (
                use_so2_prepack()
                and (not torch.compiler.is_compiling() or self._prepared_for_call())
                and self._w_forward is not None
                and not torch.are_deterministic_algorithms_enabled()
                and not self.training
                and not self.fc.weight.requires_grad
                and x.ndim == 2
                and x.dtype == torch.float32
                and not torch.is_autocast_enabled(x.device.type)
                and not torch._C._are_functorch_transforms_active()
                and torch.autograd.forward_ad._current_level < 0
            ):
                return _FrozenSO2Linear.apply(x, self._w_forward, block)
            return x @ block.T
        # Apply the original real and imaginary weights to both halves,
        # without expanding [W1, -W2; W2, W1] in device memory.
        real, imag = self.fc(x.reshape(x.shape[0], 2, self.in_size)).unbind(1)
        rr, ri = real.chunk(2, dim=-1)
        ir, ii = imag.chunk(2, dim=-1)
        return torch.cat((rr - ii, ri + ir), dim=-1)

    def forward(self, x_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass using block matrix GEMM.

        Args:
            x_m: [E, 2, in_size] where dim 1 is [real, imag]

        Returns:
            (out_real, out_imag): each [E, num_l, m_output_channels]
        """
        x_cat = x_m.flatten(1)
        out_cat = self.packed_linear(x_cat)

        return out_cat.view(-1, 2, self.num_l, self.m_output_channels).unbind(1)


def set_so2_three_m(model: nn.Module, *, enabled: bool = True) -> int:
    """Opt into experimental three-product FP32 GEMMs on packed UMA orders.

    Call on the predictor model before the first prediction. The flag survives
    MoLE merging and conversion to the fast PyTorch and portable backends.
    The unconverted and compact paths keep their original arithmetic. Returns
    the number of orders marked, including those awaiting conversion.

    The imaginary part can lose precision by cancellation. Validate forces for
    the intended structure and device before choosing this over block GEMM.
    """
    if not isinstance(enabled, bool):
        raise TypeError("enabled must be a boolean")
    count = 0
    for order in model.modules():
        if isinstance(order, (SO2_m_Conv, SO2_m_Conv_Block)):
            order.three_m = enabled
            if isinstance(order, SO2_m_Conv_Block):
                order._w_sum = None
                order._w_sum_meta = None
            count += 1
    return count


class SO2_Conv1_WithRadialBlock(torch.nn.Module):
    """
    First SO2 convolution using block-diagonal GEMM for m > 0.

    Replaces SO2_Convolution for conv1 (external radial weights,
    extra m0 gating channels). Always returns (output, gating).

    Args:
        sphere_channels (int):      Number of spherical channels
        m_output_channels (int):    Number of output channels
        lmax (int):                 degrees (l)
        mmax (int):                 orders (m)
        mappingReduced (CoefficientMapping): Coefficient mapping
        extra_m0_output_channels (int): Extra channels for gating
        edge_channels_list (list[int]): Edge embedding channels
    """

    def __init__(
        self,
        sphere_channels: int,
        m_output_channels: int,
        lmax: int,
        mmax: int,
        mappingReduced: CoefficientMapping,
        extra_m0_output_channels: int,
        edge_channels_list: list[int],
    ) -> None:
        super().__init__()
        self.sphere_channels = sphere_channels
        self.m_output_channels = m_output_channels
        self.lmax = lmax
        self.mmax = mmax
        self.mappingReduced = mappingReduced
        self.extra_m0_output_channels = extra_m0_output_channels

        num_channels_m0 = (lmax + 1) * sphere_channels

        m0_output_channels = (
            m_output_channels * (num_channels_m0 // sphere_channels)
            + extra_m0_output_channels
        )
        self.fc_m0 = Linear(num_channels_m0, m0_output_channels)
        num_channels_rad = self.fc_m0.in_features

        self.so2_m_conv = nn.ModuleList()
        for m in range(1, mmax + 1):
            self.so2_m_conv.append(
                SO2_m_Conv_Block(
                    m,
                    sphere_channels,
                    m_output_channels,
                    lmax,
                    mmax,
                )
            )
            num_channels_rad += self.so2_m_conv[-1].fc.in_features

        edge_channels_list = copy.deepcopy(edge_channels_list)
        edge_channels_list.append(int(num_channels_rad))
        self.rad_func = RadialMLP(edge_channels_list)

        self.m_split_sizes = [mappingReduced.m_size[0]] + [
            2 * size for size in mappingReduced.m_size[1:]
        ]
        self.edge_split_sizes = [self.fc_m0.in_features] + [
            mod.fc.in_features for mod in self.so2_m_conv
        ]

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if self.rad_func is None:
            # Older prepared state_dicts included the unused per-block radial
            # copy in addition to the packed buffers used by forward.
            source_prefix = prefix + "rad_func."
            for name in tuple(state_dict):
                if name.startswith(source_prefix):
                    del state_dict[name]
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(
        self,
        x: torch.Tensor,
        x_edge: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input features [E, coeffs, channels]
            x_edge: Precomputed radial embeddings [E, radial_features]

        Returns:
            (output, gating): output [E, coeffs, m_output_channels],
                gating [E, extra_m0_output_channels]
        """
        x_by_m = x.split(self.m_split_sizes, dim=1)
        num_edges = x.shape[0]
        if isinstance(x_edge, RadialProjection):
            radial_block = x_edge.block
        else:

            def radial_block(start, width):
                return x_edge.narrow(1, start, width)

        # Project only the order being consumed; no full radial output is
        # retained for the deferred path.
        offset = 0
        x_0 = x_by_m[0].flatten(1) * radial_block(offset, self.edge_split_sizes[0])
        offset += self.edge_split_sizes[0]
        x_0 = self.fc_m0(x_0)
        x_0_extra, x_0 = x_0.split(
            (
                self.extra_m0_output_channels,
                self.fc_m0.out_features - self.extra_m0_output_channels,
            ),
            -1,
        )
        out = [x_0.reshape(num_edges, self.lmax + 1, self.m_output_channels)]

        # m>0: apply radial, block GEMM
        for m in range(1, self.mmax + 1):
            width = self.edge_split_sizes[m]
            x_m = x_by_m[m].reshape(num_edges, 2, width)
            x_m = x_m * radial_block(offset, width).unsqueeze(1)
            offset += width
            x_m = self.so2_m_conv[m - 1](x_m)
            out.extend(x_m)

        return torch.cat(out, dim=1), x_0_extra

    def gemm_outputs_from_packed(
        self,
        m0_buf: torch.Tensor,
        m1_buf: torch.Tensor,
        m2_buf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Run conv1's cuBLAS GEMMs on pre-packed buffers.

        Consumes the three scaled + GEMM-packed buffers emitted by the fused
        producer op (wigner_conv1_fused_op), skipping the radial-scale/pack step
        that forward() does. Mirrors forward() from the fc_m0 GEMM onward.

        Args:
            m0_buf: Packed m=0 buffer [E, 3*2C].
            m1_buf: Packed m=1 buffer [E, 4*2C].
            m2_buf: Packed m=2 buffer [E, 2*2C].
        Returns:
            M-major GEMM outputs kept in packed blocks. The first output
            contains both the gate scalars and m=0 values.
        """
        if self.mmax != 2:
            raise ValueError("packed conv1 GEMMs require mmax=2")
        conv_m1, conv_m2 = self.so2_m_conv
        return (
            self.fc_m0(m0_buf),
            conv_m1.packed_linear(m1_buf),
            conv_m2.packed_linear(m2_buf),
        )

    def gemm_blocks_from_packed(
        self,
        m0_buf: torch.Tensor,
        m1_buf: torch.Tensor,
        m2_buf: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        x0_full, x1, x2 = self.gemm_outputs_from_packed(m0_buf, m1_buf, m2_buf)
        gating, x0 = x0_full.split(
            (
                self.extra_m0_output_channels,
                self.fc_m0.out_features - self.extra_m0_output_channels,
            ),
            -1,
        )
        return (x0, x1, x2), gating

    def gemms_from_packed(
        self,
        m0_buf: torch.Tensor,
        m1_buf: torch.Tensor,
        m2_buf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output_blocks, gating = self.gemm_blocks_from_packed(m0_buf, m1_buf, m2_buf)
        output = [output_blocks[0].view(m0_buf.shape[0], -1, self.m_output_channels)]
        for m, block in enumerate(output_blocks[1:], start=1):
            conv = self.so2_m_conv[m - 1]
            real, imag = block.view(
                m0_buf.shape[0], 2, conv.num_l, conv.m_output_channels
            ).unbind(1)
            output.extend((real, imag))
        return torch.cat(output, dim=1), gating


class SO2_Conv2_InternalBlock(torch.nn.Module):
    """
    Second SO2 convolution using block-diagonal GEMM for m > 0.

    Replaces SO2_Convolution for conv2 (internal weights, no radial,
    no extra m0 channels). Always returns a single tensor.

    Args:
        sphere_channels (int):      Number of spherical channels
        m_output_channels (int):    Number of output channels
        lmax (int):                 degrees (l)
        mmax (int):                 orders (m)
        mappingReduced (CoefficientMapping): Coefficient mapping
    """

    def __init__(
        self,
        sphere_channels: int,
        m_output_channels: int,
        lmax: int,
        mmax: int,
        mappingReduced: CoefficientMapping,
    ) -> None:
        super().__init__()
        self.sphere_channels = sphere_channels
        self.m_output_channels = m_output_channels
        self.lmax = lmax
        self.mmax = mmax
        self.mappingReduced = mappingReduced

        num_channels_m0 = (lmax + 1) * sphere_channels

        self.fc_m0 = Linear(num_channels_m0, m_output_channels * (lmax + 1))

        self.so2_m_conv = nn.ModuleList()
        for m in range(1, mmax + 1):
            self.so2_m_conv.append(
                SO2_m_Conv_Block(
                    m,
                    sphere_channels,
                    m_output_channels,
                    lmax,
                    mmax,
                )
            )

        self.m_split_sizes = [mappingReduced.m_size[0]] + [
            2 * size for size in mappingReduced.m_size[1:]
        ]

    def forward(
        self,
        x: torch.Tensor,
        x_edge: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass -- internal weights only, no radial.

        Args:
            x: [E, coeffs, channels]
            x_edge: Unused. Accepted for call-site compatibility
                with Edgewise.

        Returns:
            Output features [E, coeffs, m_output_channels]
        """
        x_by_m = x.split(self.m_split_sizes, dim=1)
        num_edges = x.shape[0]

        # m=0: just linear
        x_0 = x_by_m[0].view(num_edges, -1)
        x_0 = self.fc_m0(x_0)
        out = [x_0.view(num_edges, -1, self.m_output_channels)]

        # m>0: block GEMM
        for m in range(1, self.mmax + 1):
            x_m = x_by_m[m].view(num_edges, 2, -1)
            x_m = self.so2_m_conv[m - 1](x_m)
            out.extend(x_m)

        return torch.cat(out, dim=1)

    def gemms_from_blocks(
        self,
        input_blocks: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Run conv2's block-diagonal GEMMs, returning the three raw buffers.

        Returns (g0 [E,3C], g1 [E,4C], g2 [E,2C]) WITHOUT the view/unbind/cat
        repack that forward() does. These feed the fused inv op
        (wigner_inv_conv2_fused_op) directly. Mirrors forward() up to (but not
        including) the torch.cat that materializes the M-major x_message.

        Args:
            input_blocks: Activated M-major features, flattened by order.

        Returns:
            (g0, g1, g2) raw conv2 GEMM outputs.
        """
        # m=0: linear
        g0 = self.fc_m0(input_blocks[0])  # [E, 3C]

        # m=1: block GEMM
        conv_m1 = self.so2_m_conv[0]
        g1 = conv_m1.packed_linear(input_blocks[1])  # [E, 4C]

        # m=2: block GEMM
        conv_m2 = self.so2_m_conv[1]
        g2 = conv_m2.packed_linear(input_blocks[2])  # [E, 2C]

        return g0, g1, g2

    def gemms_to_buffers(
        self,
        x_message: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        input_blocks = tuple(
            block.flatten(1) for block in x_message.split(self.m_split_sizes, dim=1)
        )
        return self.gemms_from_blocks(input_blocks)


def convert_so2_conv1(
    old: SO2_Convolution,
    *,
    for_inference: bool = False,
) -> SO2_Conv1_WithRadialBlock:
    """
    Convert an SO2_Convolution (conv1) to SO2_Conv1_WithRadialBlock.

    Replaces SO2_m_Conv with SO2_m_Conv_Block for block-diagonal
    GEMM. Weights transfer via load_state_dict (identical keys).
    Block matrices are eagerly built.

    Args:
        old: Initialized SO2_Convolution with internal_weights=False
            and extra_m0_output_channels set.

    Returns:
        SO2_Conv1_WithRadialBlock with identical weights.
    """
    assert old.rad_func is not None, (
        "convert_so2_conv1 requires an SO2_Convolution with a RadialMLP "
        "(internal_weights=False). Got an SO2_Convolution without rad_func, "
        "which means it was created with internal_weights=True."
    )
    # The constructor only describes the target shapes. All live tensors
    # come from the initialized source, preserving RNG and mixed precision.
    with torch.device("meta"):
        new = SO2_Conv1_WithRadialBlock(
            sphere_channels=old.sphere_channels,
            m_output_channels=old.m_output_channels,
            lmax=old.lmax,
            mmax=old.mmax,
            mappingReduced=old.mappingReduced
            if for_inference
            else copy.deepcopy(old.mappingReduced),
            extra_m0_output_channels=old.extra_m0_output_channels,
            edge_channels_list=old.edge_channels_list,
        )
    new.fc_m0 = old.fc_m0 if for_inference else copy.deepcopy(old.fc_m0)
    for target, source in zip(new.so2_m_conv, old.so2_m_conv, strict=True):
        target.fc = source.fc if for_inference else copy.deepcopy(source.fc)
        target.three_m = getattr(source, "three_m", False)
        if not for_inference:
            target._build_w_block()
    new.rad_func = old.rad_func if for_inference else copy.deepcopy(old.rad_func)
    new.train(old.training)
    return new


def convert_so2_conv2(
    old: SO2_Convolution,
    *,
    for_inference: bool = False,
) -> SO2_Conv2_InternalBlock:
    """
    Convert an SO2_Convolution (conv2) to SO2_Conv2_InternalBlock.

    Replaces SO2_m_Conv with SO2_m_Conv_Block for block-diagonal
    GEMM. Weights transfer via load_state_dict (identical keys).
    Block matrices are eagerly built.

    Args:
        old: Initialized SO2_Convolution with internal_weights=True
            and no extra_m0_output_channels.

    Returns:
        SO2_Conv2_InternalBlock with identical weights.
    """
    # The constructor only describes the target shapes. All live tensors
    # come from the initialized source, preserving RNG and mixed precision.
    with torch.device("meta"):
        new = SO2_Conv2_InternalBlock(
            sphere_channels=old.sphere_channels,
            m_output_channels=old.m_output_channels,
            lmax=old.lmax,
            mmax=old.mmax,
            mappingReduced=old.mappingReduced
            if for_inference
            else copy.deepcopy(old.mappingReduced),
        )
    new.fc_m0 = old.fc_m0 if for_inference else copy.deepcopy(old.fc_m0)
    for target, source in zip(new.so2_m_conv, old.so2_m_conv, strict=True):
        target.fc = source.fc if for_inference else copy.deepcopy(source.fc)
        target.three_m = getattr(source, "three_m", False)
        if not for_inference:
            target._build_w_block()
    new.train(old.training)
    return new


class SO2_Convolution(torch.nn.Module):
    """
    SO(2) Block: Perform SO(2) convolutions for all m (orders)

    Args:
        sphere_channels (int):      Number of spherical channels
        m_output_channels (int):    Number of output channels used during the SO(2) conv
        lmax (int):                 degrees (l)
        mmax (int):                 orders (m)
        mappingReduced (CoefficientMapping): Used to extract a subset of m components
        internal_weights (bool):    If True, not using radial function to multiply inputs features
        edge_channels_list (list:int):  List of sizes of invariant edge embedding. For example, [input_channels, hidden_channels, hidden_channels].
        extra_m0_output_channels (int): If not None, return `out_embedding` and `extra_m0_features` (Tensor).
    """

    def __init__(
        self,
        sphere_channels: int,
        m_output_channels: int,
        lmax: int,
        mmax: int,
        mappingReduced: CoefficientMapping,
        internal_weights: bool = True,
        edge_channels_list: list[int] | None = None,
        extra_m0_output_channels: int | None = None,
    ) -> None:
        super().__init__()
        self.sphere_channels = sphere_channels
        self.m_output_channels = m_output_channels
        self.lmax = lmax
        self.mmax = mmax
        self.mappingReduced = mappingReduced
        self.internal_weights = internal_weights
        self.extra_m0_output_channels = extra_m0_output_channels
        self.edge_channels_list = (
            copy.deepcopy(edge_channels_list)
            if edge_channels_list is not None
            else None
        )

        num_channels_m0 = (self.lmax + 1) * self.sphere_channels

        # SO(2) convolution for m = 0
        m0_output_channels = self.m_output_channels * (
            num_channels_m0 // self.sphere_channels
        )
        if self.extra_m0_output_channels is not None:
            m0_output_channels = m0_output_channels + self.extra_m0_output_channels
        self.fc_m0 = Linear(num_channels_m0, m0_output_channels)
        num_channels_rad = self.fc_m0.in_features

        # SO(2) convolution for non-zero m
        self.so2_m_conv = nn.ModuleList()
        for m in range(1, self.mmax + 1):
            self.so2_m_conv.append(
                SO2_m_Conv(
                    m,
                    self.sphere_channels,
                    self.m_output_channels,
                    self.lmax,
                    self.mmax,
                )
            )
            num_channels_rad = num_channels_rad + self.so2_m_conv[-1].fc.in_features

        # Embedding function of distance
        self.rad_func = None
        if not self.internal_weights:
            assert edge_channels_list is not None
            edge_channels_list = copy.deepcopy(edge_channels_list)
            edge_channels_list.append(int(num_channels_rad))
            # This can moved outside of SO2 conv and into Edgewise
            self.rad_func = RadialMLP(edge_channels_list)

        self.m_split_sizes = [self.mappingReduced.m_size[0]] + (
            torch.tensor(self.mappingReduced.m_size[1:]) * 2
        ).tolist()
        self.edge_split_sizes = [self.fc_m0.in_features] + [
            mod.fc.in_features for mod in self.so2_m_conv
        ]

    def forward(
        self,
        x: torch.Tensor,
        x_edge: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # Compute radial embedding from raw x_edge if we have external weights
        if self.rad_func is not None:
            x_edge = self.rad_func(x_edge)

        x_by_m = x.split(self.m_split_sizes, dim=1)

        # Split radial embeddings if provided (external weights mode)
        if x_edge is not None:
            x_edge_by_m = x_edge.split(self.edge_split_sizes, dim=1)

        num_edges = x.shape[0]
        # Compute m=0 coefficients separately since they only have real values (no imaginary)
        x_0 = x_by_m[0].view(num_edges, -1)
        if x_edge is not None:
            x_0 = x_0 * x_edge_by_m[0]
        x_0 = self.fc_m0(x_0)

        # extract extra m0 features
        if self.extra_m0_output_channels is not None:
            x_0_extra, x_0 = x_0.split(
                (
                    self.extra_m0_output_channels,
                    self.fc_m0.out_features - self.extra_m0_output_channels,
                ),
                -1,
            )

        out = [x_0.view(num_edges, -1, self.m_output_channels)]  # m0

        # Compute the values for the m > 0 coefficients
        for m in range(1, self.mmax + 1):
            x_m = x_by_m[m].view(num_edges, 2, -1)
            if x_edge is not None:
                x_m = x_m * x_edge_by_m[m].unsqueeze(1)
            x_m = self.so2_m_conv[m - 1](x_m)
            out.extend(x_m)

        out = torch.cat(out, dim=1)

        if self.extra_m0_output_channels is not None:
            return out, x_0_extra
        else:
            return out


class SO2_Linear(torch.nn.Module):
    """
    SO(2) Linear: Perform SO(2) linear for all m (orders).

    Args:
        sphere_channels (int):      Number of spherical channels
        m_output_channels (int):    Number of output channels used during the SO(2) conv
        lmax (int):                 degrees (l)
        mmax (int):                 orders (m)
        mappingReduced (CoefficientMapping): Used to extract a subset of m components
        internal_weights (bool):    If True, not using radial function to multiply inputs features
        edge_channels_list (list:int):  List of sizes of invariant edge embedding. For example, [input_channels, hidden_channels, hidden_channels].
    """

    def __init__(
        self,
        sphere_channels: int,
        m_output_channels: int,
        lmax: int,
        mmax: int,
        mappingReduced: CoefficientMapping,
        internal_weights: bool = False,
        edge_channels_list: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.sphere_channels = sphere_channels
        self.m_output_channels = m_output_channels
        self.lmax = lmax
        self.mmax = mmax
        self.mappingReduced = mappingReduced
        self.internal_weights = internal_weights
        self.edge_channels_list = copy.deepcopy(edge_channels_list)

        num_channels_m0 = (self.lmax + 1) * self.sphere_channels

        # SO(2) linear for m = 0
        self.fc_m0 = Linear(
            num_channels_m0,
            self.m_output_channels * (num_channels_m0 // self.sphere_channels),
        )
        num_channels_rad = self.fc_m0.in_features

        # SO(2) linear for non-zero m
        self.so2_m_fc = nn.ModuleList()
        for m in range(1, self.mmax + 1):
            num_coefficents = self.lmax - m + 1
            num_in_channels = num_coefficents * self.sphere_channels
            fc = Linear(
                num_in_channels,
                self.m_output_channels * (num_in_channels // self.sphere_channels),
                bias=False,
            )
            num_channels_rad = num_channels_rad + fc.in_features
            self.so2_m_fc.append(fc)

        # Embedding function of distance
        self.rad_func = None
        if not self.internal_weights:
            assert self.edge_channels_list is not None
            self.edge_channels_list.append(int(num_channels_rad))
            self.rad_func = RadialMLP(self.edge_channels_list)

    def forward(self, x: torch.Tensor, x_edge: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        out = []

        # Reshape the spherical harmonics based on m (order)
        x = torch.einsum("nac,ba->nbc", x, self.mappingReduced.to_m)

        # radial function
        if self.rad_func is not None:
            x_edge = self.rad_func(x_edge)
        offset_rad = 0

        # Compute m=0 coefficients separately since they only have real values (no imaginary)
        x_0 = x.narrow(1, 0, self.mappingReduced.m_size[0])
        x_0 = x_0.reshape(batch_size, -1)
        if self.rad_func is not None:
            x_edge_0 = x_edge.narrow(1, 0, self.fc_m0.in_features)
            x_0 = x_0 * x_edge_0
        x_0 = self.fc_m0(x_0)
        x_0 = x_0.view(batch_size, -1, self.m_output_channels)
        out.append(x_0)
        offset_rad = offset_rad + self.fc_m0.in_features

        # Compute the values for the m > 0 coefficients
        offset = self.mappingReduced.m_size[0]
        for m in range(1, self.mmax + 1):
            # Get the m order coefficients
            x_m = x.narrow(1, offset, 2 * self.mappingReduced.m_size[m])
            x_m = x_m.reshape(batch_size, 2, -1)
            if self.rad_func is not None:
                x_edge_m = x_edge.narrow(
                    1, offset_rad, self.so2_m_fc[m - 1].in_features
                )
                x_edge_m = x_edge_m.reshape(
                    batch_size, 1, self.so2_m_fc[m - 1].in_features
                )
                x_m = x_m * x_edge_m

            # Perform SO(2) linear
            x_m = self.so2_m_fc[m - 1](x_m)
            x_m = x_m.view(batch_size, -1, self.m_output_channels)
            out.append(x_m)

            offset = offset + 2 * self.mappingReduced.m_size[m]
            offset_rad = offset_rad + self.so2_m_fc[m - 1].in_features

        out = torch.cat(out, dim=1)

        # Reshape the spherical harmonics based on l (degree)
        out = torch.einsum("nac,ab->nbc", out, self.mappingReduced.to_m)
        return out
