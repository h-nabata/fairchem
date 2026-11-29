"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

Inference-only quintic Hermite interpolation of the frozen radial hidden state.
"""

from __future__ import annotations

import math
from threading import RLock

import torch
from torch.nn import functional as F

from .approximate_ops import _validate_radial_replacement
from .radial import GaussianSmearing
from .unified_radial import (
    RadialProjection,
    _record_cache_event,
    _tensor_cache_key,
    _wait_cache_event,
)

# A lookup tile never needs an [edges, 6, channels] coefficient gather. Bound
# each live edge-feature temporary separately; the final hidden output is [E,H].
_TILE_BYTES = 1 << 20
_LAYER_BUFFERS = (
    "W1_cat",
    "b1_cat",
    "ln1_weight",
    "ln1_bias",
    "fc2_weight",
    "fc2_bias",
    "ln2_weight",
    "ln2_bias",
)


def _polynomial(distance, pairs, coefficients, inv_step, derivative):
    intervals, _, width = coefficients.shape[1:]
    grid = distance * inv_step
    column = grid.floor().long().clamp(0, intervals - 1)
    t = (grid - column).unsqueeze(1)
    index = pairs * intervals + column
    flat = coefficients.reshape(-1, 6, width)
    value = flat[:, 5].index_select(0, index)
    if derivative:
        value = 5 * value
    for degree in range(4, int(derivative) - 1, -1):
        term = flat[:, degree].index_select(0, index)
        value = value * t + (degree * term if derivative else term)
    return value * inv_step if derivative else value


class _Lookup(torch.autograd.Function):
    """Recompute the polynomial slope for forces without saving edge features."""

    generate_vmap_rule = True

    @staticmethod
    def forward(distance, pair_index, coefficients, inv_step):
        return _polynomial(distance, pair_index, coefficients, inv_step, False)

    @staticmethod
    def setup_context(ctx, inputs, output):
        distance, pair_index, coefficients, ctx.inv_step = inputs
        ctx.save_for_backward(distance, pair_index, coefficients)
        ctx.save_for_forward(distance, pair_index, coefficients)

    @staticmethod
    def backward(ctx, grad):
        slope = _polynomial(*ctx.saved_tensors, ctx.inv_step, True)
        return (grad * slope).sum(-1), None, None, None

    @staticmethod
    def jvp(ctx, tangent, _pair, _coefficients, _step):
        slope = _polynomial(*ctx.saved_tensors, ctx.inv_step, True)
        return slope * tangent[:, None]


def quintic_lookup_reference(distance, pair_index, coefficients, inv_step):
    """Evaluate frozen [pair, interval, degree, channel] coefficients on valid edges."""
    if (
        coefficients.requires_grad
        or torch.autograd.forward_ad.unpack_dual(coefficients).tangent is not None
    ):
        raise ValueError("Quintic coefficients must be frozen")
    tile = max(1, _TILE_BYTES // (coefficients.element_size() * coefficients.shape[-1]))
    if len(distance) <= tile:
        return _Lookup.apply(distance, pair_index, coefficients, inv_step)
    return torch.cat(
        [
            _Lookup.apply(d, p, coefficients, inv_step)
            for d, p in zip(distance.split(tile), pair_index.split(tile), strict=True)
        ]
    )


def _norm_silu_jet(x, dx, ddx, weight, bias, eps):
    """LayerNorm and SiLU value, first and second distance derivatives in FP64."""
    centered = x - x.mean(-1, keepdim=True)
    first = dx - dx.mean(-1, keepdim=True)
    second = ddx - ddx.mean(-1, keepdim=True)
    inv = (centered.square().mean(-1, keepdim=True) + eps).rsqrt()
    cov = (centered * first).mean(-1, keepdim=True)
    dinv = -inv.pow(3) * cov
    ddinv = 3 * inv.pow(5) * cov.square() - inv.pow(3) * (
        first.square() + centered * second
    ).mean(-1, keepdim=True)
    value = centered * inv * weight + bias
    dvalue = (first * inv + centered * dinv) * weight
    ddvalue = (second * inv + 2 * first * dinv + centered * ddinv) * weight
    sig = value.sigmoid()
    dsig = sig * (1 - sig)
    slope = sig + value * dsig
    curvature = dsig * (2 + value * (1 - 2 * sig))
    return value * sig, slope * dvalue, slope * ddvalue + curvature * dvalue.square()


def _quintic_coefficients(y, dy, ddy, step):
    a0 = y[:-1]
    a1 = dy[:-1] * step
    a2 = ddy[:-1] * (0.5 * step**2)
    v = y[1:] - a0 - a1 - a2
    d = dy[1:] * step - a1 - 2 * a2
    dd = ddy[1:] * step**2 - 2 * a2
    return torch.stack(
        (
            a0,
            a1,
            a2,
            10 * v - 4 * d + 0.5 * dd,
            -15 * v + 7 * d - dd,
            6 * v - 3 * d + 0.5 * dd,
        ),
        dim=1,
    )


@torch.inference_mode(False)
@torch.no_grad()
def _build_table(model, source, target, gaussian, cutoff, codes, intervals):
    """Build one layer/pair/tile at a time, independently of the accelerator's FP64."""
    device = model.W1_cat.device
    step = cutoff / intervals
    max_width = max(
        gaussian.offset.numel(), model.hidden_features, model.hidden2_features
    )
    tile = max(1, min(intervals, _TILE_BYTES // (8 * 6 * max_width)))
    table = torch.empty(
        (model.num_layers, len(codes), intervals, 6, model.hidden2_features),
        device=device,
        dtype=torch.float32,
    )
    params = [getattr(model, name).to("cpu", torch.float64) for name in _LAYER_BUFFERS]
    w1, b1, n1w, n1b, w2, b2, n2w, n2b = params
    source = source.to("cpu", torch.float64)
    target = target.to("cpu", torch.float64)
    offsets = gaussian.offset.to("cpu", torch.float64)
    pairs = [divmod(code, len(target)) for code in codes.tolist()]
    for layer in range(model.num_layers):
        span = slice(layer * model.hidden_features, (layer + 1) * model.hidden_features)
        wd, ws, wt = w1[span].split(
            (len(offsets), source.shape[1], target.shape[1]), dim=1
        )
        for pair, (src, dst) in enumerate(pairs):
            element = b1[span] + F.linear(source[src], ws) + F.linear(target[dst], wt)
            for start in range(0, intervals, tile):
                end = min(start + tile, intervals)
                delta = (
                    torch.arange(start, end + 1, device="cpu", dtype=torch.float64)[
                        :, None
                    ]
                    * step
                    - offsets
                )
                g = (gaussian.coeff * delta.square()).exp()
                exponent_slope = 2 * gaussian.coeff * delta
                x = F.linear(g, wd, element)
                dx = F.linear(g * exponent_slope, wd)
                ddx = F.linear(g * (exponent_slope.square() + 2 * gaussian.coeff), wd)
                y, dy, ddy = _norm_silu_jet(
                    x, dx, ddx, n1w[layer], n1b[layer], model.ln1_eps[layer]
                )
                jet = _norm_silu_jet(
                    F.linear(y, w2[layer], b2[layer]),
                    F.linear(dy, w2[layer]),
                    F.linear(ddy, w2[layer]),
                    n2w[layer],
                    n2b[layer],
                    model.ln2_eps[layer],
                )
                coeff = _quintic_coefficients(*jet, step).float()
                if not bool(torch.isfinite(coeff).all()):
                    raise ValueError("Non-finite quintic radial coefficients")
                table[layer, pair, start:end].copy_(coeff)
    return table


class QuinticRadialCache:
    """Single bounded set of directed pairs, shared by the layer groups of a model."""

    def __init__(self):
        self.lock = RLock()
        self.signature = None
        self.owners = ()
        self.ready = None
        self.counts = dict(
            builds=0, hits=0, table_lookups=0, fused_lookups=0, exact_edges=0
        )

    def clear(self, model):
        with self.lock:
            self.signature = None
            self.owners = ()
            self.ready = None
            model._quintic_pairs = model._quintic_coefficients = None

    def stats(self, model):
        with self.lock:
            buffers = (model._quintic_pairs, model._quintic_coefficients)
            return dict(
                self.counts,
                pairs=len(buffers[0]) if buffers[0] is not None else 0,
                table_bytes=sum(
                    t.numel() * t.element_size() for t in buffers if t is not None
                ),
            )

    def _get_table(
        self, model, source, target, gaussian, cutoff, codes, intervals, max_bytes
    ):
        owners = (
            source,
            target,
            gaussian.offset,
            *(getattr(model, n) for n in _LAYER_BUFFERS),
        )
        keys = tuple(_tensor_cache_key(t) for t in owners)
        if None in keys:
            raise ValueError(
                "Quintic radial tables require versioned weights; prepare the model outside inference_mode()"
            )
        signature = (
            keys,
            gaussian.coeff,
            cutoff,
            tuple(model.ln1_eps),
            tuple(model.ln2_eps),
            intervals,
            max_bytes,
        )
        if signature == self.signature:
            pairs = model._quintic_pairs
            _wait_cache_event(self.ready, pairs, model._quintic_coefficients)
            pair_index = torch.searchsorted(pairs, codes).clamp_max(len(pairs) - 1)
            if torch.equal(pairs.index_select(0, pair_index), codes):
                self.counts["hits"] += 1
                return model._quintic_coefficients, pair_index
        with torch.inference_mode(False), torch.no_grad():
            pairs, pair_index = torch.unique(codes, sorted=True, return_inverse=True)
            required = len(pairs) * (
                8 + model.num_layers * intervals * 6 * model.hidden2_features * 4
            )
            if required > max_bytes:
                raise ValueError(
                    f"Quintic radial table needs {required} bytes, exceeding max_bytes={max_bytes}"
                )
            # Keep a useful entry after budget rejection. Release it before
            # allocating the replacement; live derivative graphs own their
            # previous table until backward completes.
            self.clear(model)
            table = _build_table(
                model, source, target, gaussian, cutoff, pairs, intervals
            )
        model._quintic_pairs, model._quintic_coefficients = pairs, table
        self.ready = _record_cache_event(table)
        self.signature, self.owners = signature, owners
        self.counts["builds"] += 1
        return table, pair_index

    def forward(
        self,
        model,
        distance,
        src,
        dst,
        source,
        target,
        gaussian,
        cutoff,
        *,
        intervals,
        max_bytes,
        mode,
        first_layer,
        end_layer,
    ):
        if (
            mode not in {"table", "fused"}
            or mode == "fused"
            and distance.device.type != "xpu"
        ):
            raise ValueError("Quintic radial mode must be table or native fused on XPU")
        if (
            type(intervals) is not int
            or intervals < 1
            or type(max_bytes) is not int
            or max_bytes <= 0
            or not math.isfinite(cutoff)
            or cutoff <= 0
        ):
            raise ValueError("Invalid quintic radial intervals, cache budget or cutoff")
        end_layer = model.num_layers if end_layer is None else end_layer
        if not 0 <= first_layer < end_layer <= model.num_layers:
            raise ValueError("Invalid quintic radial layer group")
        _validate_radial_replacement(gaussian, GaussianSmearing)
        if not isinstance(gaussian.coeff, (float, int)) or not math.isfinite(
            gaussian.coeff
        ):
            raise ValueError(
                "Quintic radial requires a finite scalar Gaussian coefficient"
            )
        weights = (
            gaussian.offset,
            source,
            target,
            model.fc3_weight,
            model.fc3_bias,
            *(getattr(model, n) for n in _LAYER_BUFFERS),
        )
        if (
            model.training
            or distance.dtype != torch.float32
            or torch.is_autocast_enabled(distance.device.type)
            or any(
                t.requires_grad
                or torch.autograd.forward_ad.unpack_dual(t).tangent is not None
                or t.dtype != torch.float32
                or t.device != distance.device
                for t in weights
            )
        ):
            raise ValueError(
                "Quintic radial requires frozen FP32 weights, eval mode and matching input devices"
            )
        if distance.ndim != 1 or any(
            i.shape != distance.shape
            or i.device != distance.device
            or i.dtype not in (torch.int64, torch.int32)
            for i in (src, dst)
        ):
            raise ValueError(
                "Quintic radial distances and element indices must be matching vectors"
            )
        valid = (distance >= 0) & (distance <= cutoff)
        all_valid = True
        if len(distance):
            legal = (
                (src >= 0)
                & (src < len(source))
                & (dst >= 0)
                & (dst < len(target))
                & torch.isfinite(distance)
            )
            # Transfer both decisions in one synchronization per layer group.
            status = torch.where(legal.all(), valid.all().to(torch.int8), -1).item()
            all_valid = status == 1
            if status < 0:
                raise ValueError(
                    "Non-finite quintic radial distance or invalid element index"
                )
        valid_distance, si, ti = (
            (distance, src, dst)
            if all_valid
            else (distance[valid], src[valid], dst[valid])
        )
        with self.lock:
            table = pair_index = None
            if len(valid_distance):
                table, pair_index = self._get_table(
                    model,
                    source,
                    target,
                    gaussian,
                    cutoff,
                    si.long() * len(target) + ti,
                    intervals,
                    max_bytes,
                )
            exact = None
            if not all_valid:
                exact = model.forward_decomposed(
                    gaussian(distance[~valid]),
                    src[~valid],
                    dst[~valid],
                    source,
                    target,
                    lazy=True,
                    first_layer=first_layer,
                    end_layer=end_layer,
                )
            results = []
            for i in range(first_layer, end_layer):
                if table is None:
                    # Preserve a differentiable, empty coordinate path even when
                    # the graph contains no real edges.
                    hidden = valid_distance[:, None].expand(-1, model.hidden2_features)
                elif mode == "fused":
                    from .xpu_quintic_radial import xpu_quintic_lookup

                    hidden = xpu_quintic_lookup(
                        valid_distance, pair_index, table[i], intervals / cutoff
                    )
                    self.counts["fused_lookups"] += 1
                else:
                    hidden = quintic_lookup_reference(
                        valid_distance, pair_index, table[i], intervals / cutoff
                    )
                    self.counts["table_lookups"] += 1
                if exact is not None:
                    merged = hidden.new_empty((len(distance), model.hidden2_features))
                    merged[valid] = hidden
                    merged[~valid] = exact[i - first_layer].hidden
                    hidden = merged
                    self.counts["exact_edges"] += len(distance) - len(valid_distance)
                results.append(
                    RadialProjection(hidden, model.fc3_weight[i], model.fc3_bias[i])
                )
            return results
