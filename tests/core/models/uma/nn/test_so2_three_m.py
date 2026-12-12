"""Regression tests for experimental frozen FP32 SO(2) three-product GEMMs."""

from __future__ import annotations

import copy

import pytest
import torch

from fairchem.core.models.uma.common.so3 import CoefficientMapping
from fairchem.core.models.uma.nn.so2_layers import (
    SO2_Convolution,
    SO2_m_Conv_Block,
    convert_so2_conv1,
    convert_so2_conv2,
    set_so2_three_m,
)


def _order(m=1, inputs=5, outputs=3):
    order = SO2_m_Conv_Block(m, inputs, outputs, 2, 2).eval().requires_grad_(False)
    assert set_so2_three_m(order) == 1
    return order


@pytest.mark.parametrize("m", [1, 2])
@pytest.mark.parametrize("inputs", [128, 256])
def test_uma_s_orders_against_fp64_including_hvp(m, inputs):
    torch.manual_seed(712)
    order = _order(m, inputs, 128)
    # Non-contiguous, like the m > 0 slice of an activated message.
    x = torch.randn(13, 2 * order.in_size + 7)[:, 7:].requires_grad_()
    direction = torch.randn_like(x)
    with torch.inference_mode():
        order.packed_linear(x)
    cached = order._w_sum
    assert cached is not None
    assert not cached.is_inference()
    assert order._w_block is None

    def derivatives(y):
        (g,) = torch.autograd.grad(y.sin().sum(), x, create_graph=True)
        (hvp,) = torch.autograd.grad(g, x, direction)
        return y, g, hvp

    actual = derivatives(order.packed_linear(x))
    assert order._w_sum is cached
    expected = derivatives(x.double() @ order._make_w_block().double().T)
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference.float(), atol=5e-6, rtol=5e-6)


def test_invalidate_derived_sum_and_restore_block_mode():
    order = _order()
    x = torch.randn(4, 2 * order.in_size)
    order.packed_linear(x)
    previous = order._w_sum
    assert copy.deepcopy(order)._w_sum is None
    assert set(order.state_dict()) == {"fc.weight"}
    order.fc.weight.add_(0.1)
    for replace in (False, True):
        if replace:
            order.fc.weight = torch.nn.Parameter(
                torch.randn_like(order.fc.weight), requires_grad=False
            )
        expected = x @ order._make_w_block().T
        torch.testing.assert_close(order.packed_linear(x), expected)
        assert order._w_sum is not previous
        previous = order._w_sum
    order.double()
    assert order._w_sum is None
    order.packed_linear(x.double())
    assert order._w_sum is None
    order.float()
    set_so2_three_m(order, enabled=False)
    assert torch.equal(order.packed_linear(x), x @ order._make_w_block().T)
    assert order._w_block is not None


def test_keep_parameter_gradients_and_fallback_paths():
    order = _order()
    x = torch.randn(3, 2 * order.in_size)
    order.requires_grad_(True)
    y = order.packed_linear(x)
    (grad,) = torch.autograd.grad(y.sum(), order.fc.weight)
    ref = x @ order._make_w_block().T
    (expected,) = torch.autograd.grad(ref.sum(), order.fc.weight)
    torch.testing.assert_close(grad, expected)
    order.requires_grad_(False).train()
    order.packed_linear(x)
    order.eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        order.packed_linear(x)
    order.compact_weights = True
    order.packed_linear(x)
    assert order._w_sum is None


@pytest.mark.parametrize("internal", [True, False])
def test_flag_survives_conversion_and_handles_empty_edges(internal):
    base = SO2_Convolution(
        8,
        4,
        2,
        2,
        mappingReduced=CoefficientMapping(2, 2),
        internal_weights=internal,
        edge_channels_list=None if internal else [8, 4],
        extra_m0_output_channels=None if internal else 8,
    ).eval()
    assert set_so2_three_m(base) == 2
    convert = convert_so2_conv2 if internal else convert_so2_conv1
    prepared = convert(base, for_inference=True).requires_grad_(False)
    for order in prepared.so2_m_conv:
        y = order.packed_linear(torch.empty(0, 2 * order.in_size))
        assert y.shape == (0, 2 * order.out_channels_half)
        assert order._w_sum is not None
        assert order._w_block is None


def test_unversioned_weights_keep_differentiable_input_path():
    with torch.inference_mode():
        order = _order()
    x = torch.randn(3, 2 * order.in_size, requires_grad=True)
    torch.autograd.grad(order.packed_linear(x).sum(), x)
    assert order._w_sum is None


def test_jvp_does_not_cache_transform_local_sum():
    order = _order()
    x = torch.randn(3, 2 * order.in_size)
    tangent = torch.randn_like(x)
    _, jvp = torch.func.jvp(order.packed_linear, (x,), (tangent,))
    assert order._w_sum is None
    torch.testing.assert_close(jvp, tangent @ order._make_w_block().T)


def test_fullgraph_reads_live_weights_without_cache_mutation():
    order = _order()
    run = torch.compile(order.packed_linear, fullgraph=True, backend="eager")
    x = torch.randn(3, 2 * order.in_size, requires_grad=True)
    for _ in range(2):
        y = run(x)
        torch.testing.assert_close(y, x @ order._make_w_block().T)
        assert order._w_sum is None
        assert order._w_block is None
        torch.autograd.grad(y.sum(), x)
        order.fc.weight.add_(0.1)
