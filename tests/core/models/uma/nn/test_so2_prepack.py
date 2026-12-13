"""Prediction-scoped weight preparation for compiled SO(2) projections."""

from __future__ import annotations

import copy
from unittest.mock import patch

import pytest
import torch
from torch import nn

from fairchem.core.models.uma.nn import so2_layers
from fairchem.core.models.uma.nn.so2_layers import (
    SO2_m_Conv_Block,
    prepared_so2_weights,
)
from fairchem.core.models.uma.nn.xe_kernels import xe_prediction


@pytest.fixture(autouse=True)
def _isolate_projection_backends():
    # Each probe supplies a distinct compiler backend for the same method.
    # Keep its guard cache local to the test without changing Dynamo limits.
    code = SO2_m_Conv_Block.packed_linear.__code__
    torch._dynamo.reset_code(code)
    yield
    torch._dynamo.reset_code(code)


def _backbone():
    model = nn.Module()
    model.blocks = nn.ModuleList([nn.Module()])
    edge = nn.Module()
    model.blocks[0].edge_wise = edge
    for number, inputs in enumerate((256, 128), start=1):
        conv = nn.Module()
        conv.so2_m_conv = nn.ModuleList(
            SO2_m_Conv_Block(m, inputs, 128, 2, 2) for m in (1, 2)
        )
        setattr(edge, f"so2_conv_{number}", conv)
    return model.eval().requires_grad_(False)


def _compile(project):
    # Count packing operations in the graph actually executed on each call,
    # including replays that never re-enter the backend.
    packed = []

    def backend(gm, example_inputs):
        uses_cat = any(node.target is torch.cat for node in gm.graph.nodes)

        def run(*args):
            packed.append(uses_cat)
            return gm(*args)

        return run

    return torch.compile(project, backend=backend, fullgraph=True), packed


def test_prepack_reuses_frozen_weights_and_refreshes_between_predictions():
    model = _backbone()
    edge = model.blocks[0].edge_wise
    first = edge.so2_conv_1.so2_m_conv[0]
    second = edge.so2_conv_2.so2_m_conv[0]
    x = torch.randn(577, 2 * first.in_size, requires_grad=True)

    def project(x):
        return second.packed_linear(first.packed_linear(x))

    run, packed = _compile(project)
    with torch.inference_mode(), prepared_so2_weights(model):
        run(x)
    cached = first._w_block
    assert cached is not None
    assert not cached.is_inference()
    assert set(first.state_dict()) == {"fc.weight"}
    assert copy.deepcopy(first)._w_block is None

    for change in ("reuse", "update", "replace"):
        if change == "update":
            first.fc.weight.add_(0.01)
        elif change == "replace":
            first.fc.weight = nn.Parameter(
                torch.randn_like(first.fc.weight), requires_grad=False
            )
        with prepared_so2_weights(model):
            actual = run(x)
        assert (first._w_block is cached) == (change == "reuse")
        cached = first._w_block
        expected = x @ first._make_w_block().T @ second._make_w_block().T
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, x, grad),
            torch.autograd.grad(expected, x, grad),
        )
    assert packed == [False] * 4


def test_prepack_restores_compiled_policy_after_nested_exception():
    model = _backbone()
    other = _backbone()
    order = model.blocks[0].edge_wise.so2_conv_2.so2_m_conv[1]
    run, packed = _compile(order.packed_linear)
    x = torch.randn(2442, 2 * order.in_size)
    with prepared_so2_weights(model):
        run(x)
        with (
            pytest.raises(RuntimeError, match="interrupted"),
            prepared_so2_weights(other),
        ):
            run(x)
            raise RuntimeError("interrupted")
        run(x)
    order.fc.weight.neg_()
    torch.testing.assert_close(run(x), x @ order._make_w_block().T)
    assert packed == [False, True, False, True]


@pytest.mark.parametrize("unversioned", [False, True])
def test_prepack_falls_back_for_training_or_unversioned_weights(unversioned):
    with torch.inference_mode(unversioned):
        model = _backbone()
    order = model.blocks[0].edge_wise.so2_conv_1.so2_m_conv[1]
    if not unversioned:
        with prepared_so2_weights(model):
            order.block_weight()
        model.train().requires_grad_(True)
    x = torch.randn(577, 2 * order.in_size, requires_grad=True)
    run, packed = _compile(order.packed_linear)
    with prepared_so2_weights(model):
        actual = run(x)
    expected = x @ order._make_w_block().T
    torch.testing.assert_close(actual, expected)
    inputs = (x,) if unversioned else (x, order.fc.weight)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), inputs),
        torch.autograd.grad(expected.sum(), inputs),
    )
    assert packed == [True]


@pytest.mark.skipif(not torch.xpu.is_available(), reason="Requires Intel XPU")
def test_prepack_reuses_weights_across_xpu_streams():
    model = _backbone()
    order = model.blocks[0].edge_wise.so2_conv_1.so2_m_conv[0]
    expected = order._make_w_block()
    producer, consumer = torch.xpu.Stream(), torch.xpu.Stream()
    with (
        xe_prediction("wigner", prepack=True),
        patch.object(
            so2_layers, "_wait_cache_event", wraps=so2_layers._wait_cache_event
        ) as wait,
    ):
        with torch.xpu.stream(producer):
            model.to("xpu")
            cached = order.block_weight()
            assert order.block_weight() is cached
            wait.assert_not_called()
        with torch.xpu.stream(consumer):
            assert order.block_weight() is cached
            wait.assert_called_once_with(order._w_block_event, cached, order._w_forward)
            torch.testing.assert_close(cached.cpu(), expected)


@pytest.mark.parametrize("backend", [None, "aot_eager"])
def test_contiguous_operands_refresh_and_differentiate(backend):
    model = _backbone()
    order = model.blocks[0].edge_wise.so2_conv_1.so2_m_conv[0]
    run = order.packed_linear
    if backend:
        run = torch.compile(run, backend=backend, dynamic=True, fullgraph=True)
    with xe_prediction("wigner", prepack=True):
        for rows in (577, 613):
            x = torch.randn(rows, 1024, requires_grad=True)
            order.fc.weight.mul_(0.75)
            with prepared_so2_weights(model):
                y = run(x)
            assert order._w_forward.is_contiguous()
            assert order._w_block.is_contiguous()
            ref = order._make_w_block()
            torch.testing.assert_close(order._w_forward, ref.T, atol=0, rtol=0)
            torch.testing.assert_close(y, x @ ref.T)
            dy = torch.randn_like(y, requires_grad=True)
            dx = torch.autograd.grad(y, x, dy, create_graph=not backend)[0]
            torch.testing.assert_close(dx, dy @ ref)
            if not backend:
                d = torch.randn_like(dx)
                torch.testing.assert_close(torch.autograd.grad(dx, dy, d)[0], d @ ref.T)
        assert set(order.state_dict()) == {"fc.weight"}
        assert copy.deepcopy(order)._w_forward is None
        order.double()
        assert order._w_forward is None
        assert order._w_block is None


def test_prepacked_graph_reusable_across_same_shape_models():
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm)
        return gm.forward

    @torch.compile(backend=backend, dynamic=True, fullgraph=True)
    def run(layer, x):
        return layer.packed_linear(x)

    with xe_prediction("wigner", prepack=True):
        x = torch.randn(577, 1024)
        for _ in range(3):
            model = _backbone()
            order = model.blocks[0].edge_wise.so2_conv_1.so2_m_conv[0]
            with prepared_so2_weights(model):
                torch.testing.assert_close(run(order, x), x @ order._make_w_block().T)
    assert len(graphs) == 1


def test_compiled_prepack_yields_to_weight_updating_hook():
    model = _backbone()
    order = model.blocks[0].edge_wise.so2_conv_1.so2_m_conv[0]
    run, packed = _compile(order.packed_linear)

    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = model

        def forward(self, x):
            return run(x)

    wrapper = Wrapper()
    x = torch.randn(577, 1024)
    with xe_prediction("wigner", prepack=True):
        with prepared_so2_weights(model, model=wrapper):
            ref = wrapper(x)

        def change_weight(module, inputs):
            order.fc.weight.neg_()

        with (
            wrapper.register_forward_pre_hook(change_weight),
            prepared_so2_weights(model, model=wrapper),
        ):
            torch.testing.assert_close(wrapper(x), -ref)
        with prepared_so2_weights(model, model=wrapper):
            torch.testing.assert_close(wrapper(x), -ref)
    assert packed == [False, True, False]
