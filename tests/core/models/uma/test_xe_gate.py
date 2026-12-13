"""Check the two Xe gate kernels against UMA's packed PyTorch activation."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from fairchem.core.models.uma.common.so3 import CoefficientMapping
from fairchem.core.models.uma.nn.activation import GateActivation
from fairchem.core.models.uma.nn.so2_layers import SO2_Conv1_WithRadialBlock
from fairchem.core.models.uma.nn.wigner_topology import wigner_prediction
from fairchem.core.models.uma.nn.xe_kernels import xe_prediction


@pytest.fixture()
def gate(monkeypatch):
    monkeypatch.setenv("TRITON_INTEL_FAST_MATH", "0")
    pytest.importorskip("triton.language.extra.intel.libdevice")
    from fairchem.core.models.uma.nn import xpu_so2_gate

    return xpu_so2_gate


def _inputs(edges, device):
    rng = torch.Generator(device=device).manual_seed(721)

    def matrix(width):
        return torch.randn(edges, width, generator=rng, device=device)

    inputs = tuple(matrix(width) for width in (640, 512, 256))
    # Saturated gates, zero and both sides of the scalar SiLU.
    inputs[0][0, :384] = torch.linspace(-24, 24, 128, device=device).repeat(3)
    inputs[0][-1, :384] = 0
    # Input gradients can arrive as views of larger GEMM outputs.
    dy = tuple(matrix(width + 3)[:, 3:] for width in (384, 512, 256))
    return tuple(t.requires_grad_() for t in inputs), dy


def _reference(x0, x1, x2, bias=None):
    if bias is not None:
        x0 = x0 + bias
    gates, m0 = x0.split((256, 384), dim=1)
    activation = GateActivation(2, 2, 128, m_prime=True)
    return activation.forward_m_blocks(gates, (m0, x1, x2))


def test_packed_gate_prelaunch_checks(gate):
    inputs, dy = _inputs(577, "cpu")
    x0, x1, x2 = inputs
    for bad in (torch.zeros(639), torch.zeros(640, requires_grad=True)):
        with pytest.raises(ValueError, match="bias"):
            gate.packed_gate._init_fn(*inputs, bad)
    with pytest.raises(ValueError, match="FP32"):
        gate.packed_gate._init_fn(x0, x1.half(), x2)
    with pytest.raises(ValueError, match="dimensions"):
        gate.packed_gate._init_fn(x0, x1[:-1], x2)
    with pytest.raises(ValueError, match="dimensions"):
        gate._gate_dx._init_fn(*inputs, dy[0][:, :-1], *dy[1:])

    with xe_prediction("wigner", fusion=True) as calls:
        outputs = gate.packed_gate._init_fn(*(v[:0] for v in inputs))
        dx = gate._gate_dx._init_fn(*(v[:0] for v in inputs + dy))
    assert [v.shape for v in outputs] == [(0, 384), (0, 512), (0, 256)]
    assert [v.shape for v in dx] == [(0, 640), (0, 512), (0, 256)]
    assert calls["gate"] == calls["gate_dx"] == 0


def test_packed_gate_differentiable_adjoint(gate):
    inputs, dy = _inputs(577, "cpu")
    direction = tuple(t.detach().cos() for t in inputs)
    bias = torch.linspace(-1, 1, 640)
    ctx = SimpleNamespace(saved_tensors=(*inputs, bias))
    *actual, dbias = gate._backward(ctx, *dy)
    assert dbias is None
    ref = torch.autograd.grad(_reference(*inputs, bias), inputs, dy, create_graph=True)
    torch.testing.assert_close(tuple(actual), ref, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, direction),
        torch.autograd.grad(ref, inputs, direction),
        atol=2e-6,
        rtol=1e-5,
    )


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason="run in a CPU process with TRITON_INTERPRET=1",
)
@pytest.mark.parametrize(("edges", "add_bias"), [(36 * 16 + 1, False), (2442, True)])
def test_interpreted_gate_tail_and_gradients(gate, monkeypatch, edges, add_bias):
    import triton.language as tl

    # The interpreter cannot call Intel's external exp function.
    monkeypatch.setattr(
        gate,
        "libdevice",
        SimpleNamespace(exp=lambda x: tl.exp(x)),
    )
    inputs, dy = _inputs(edges, "cpu")
    bias = torch.linspace(-1, 1, 640) if add_bias else None
    ref = _reference(*inputs, bias)
    dref = torch.autograd.grad(ref, inputs, dy)

    # Four edge rows per program. Extra rows detect unmasked writes when
    # only one or two edges remain in the last program.
    def padded(shape):
        return torch.full((edges + 3, shape[1]), torch.nan)

    y = tuple(padded(t.shape) for t in ref)
    dx = tuple(padded(t.shape) for t in inputs)
    grid = ((edges + 3) // 4,)
    x = tuple(t.detach() for t in inputs)
    gate._gate_forward[grid](*x, *y, edges, 512, bias)
    gate._gate_backward[grid](*x, *(t.contiguous() for t in dy), *dx, edges, 512, bias)
    for actual, expected in zip(y + dx, ref + dref, strict=True):
        assert actual[edges:].isnan().all()
        torch.testing.assert_close(actual[:edges], expected, atol=2e-6, rtol=1e-5)


@pytest.mark.skipif(not torch.xpu.is_available(), reason="Requires Intel XPU")
@pytest.mark.parametrize("compiled", [False, True])
def test_packed_gate_forward_and_vjp(gate, compiled):
    run = gate.packed_gate
    if compiled:
        run = torch.compile(run, backend="aot_eager", dynamic=True, fullgraph=True)
    # Edge counts of the 70, 168 and 216 atom benchmarks.
    for edges in (2442, 6106, 9936):
        inputs, dy = _inputs(edges, "xpu:0")
        bias = torch.linspace(-1, 1, 640, device="xpu:0") if edges != 9936 else None
        ref = _reference(*inputs, bias)
        dref = torch.autograd.grad(ref, inputs, dy)
        with wigner_prediction("shared"), xe_prediction("wigner", fusion=True) as calls:
            actual = run(*inputs, bias)
            grad = torch.autograd.grad(actual, inputs, dy)
        assert calls["gate"] == calls["gate_dx"] == 1
        torch.testing.assert_close(actual, ref, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(grad, dref, atol=2e-6, rtol=1e-5)


@pytest.mark.skipif(not torch.xpu.is_available(), reason="Requires Intel XPU")
def test_packed_gate_higher_order_uses_differentiable_backward(gate):
    inputs, dy = _inputs(2442, "xpu:0")
    bias = torch.linspace(-1, 1, 640, device="xpu:0")
    direction = tuple(t.detach().cos() for t in inputs)

    def derivatives(run):
        first = torch.autograd.grad(run(*inputs, bias), inputs, dy, create_graph=True)
        return first, torch.autograd.grad(first, inputs, direction)

    expected = derivatives(_reference)
    with wigner_prediction("shared"), xe_prediction("wigner", fusion=True) as calls:
        actual = derivatives(gate.packed_gate)
    assert calls["gate"] == 1
    assert calls["gate_dx"] == 0
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)


def _projection(device):
    conv = SO2_Conv1_WithRadialBlock(
        sphere_channels=256,
        m_output_channels=128,
        lmax=2,
        mmax=2,
        mappingReduced=CoefficientMapping(2, 2),
        extra_m0_output_channels=256,
        edge_channels_list=[128, 128],
    )
    act = GateActivation(2, 2, 128, m_prime=True)
    return conv.eval().requires_grad_(False).to(device), act.eval().to(device)


def test_project_and_gate_preserves_module_calls(gate):
    conv, act = _projection("cpu")
    slabs = tuple(torch.empty(2442, w) for w in (768, 1024, 512))
    run = gate.project_and_gate
    assert run(conv.train(), act, *slabs) is None
    assert run(conv.eval(), act.train(), *slabs) is None
    act.eval()
    assert run(conv, act, slabs[0].half(), *slabs[1:]) is None
    for param in (conv.fc_m0.bias, conv.fc_m0.weight):
        param.requires_grad_(True)
        assert run(conv, act, *slabs) is None
        param.requires_grad_(False)
    with conv.fc_m0.register_forward_hook(lambda *args: None):
        assert run(conv, act, *slabs) is None
    with act.scalar_act.register_forward_pre_hook(lambda *args: None):
        assert run(conv, act, *slabs) is None
    with act.gate_act.register_full_backward_hook(lambda *args: None):
        assert run(conv, act, *slabs) is None


@pytest.mark.skipif(not torch.xpu.is_available(), reason="Requires Intel XPU")
def test_project_and_gate_live_parameters_and_input_gradients(gate):
    conv, act = _projection("xpu:0")
    rng = torch.Generator(device="xpu:0").manual_seed(14)

    def slab(width):
        return torch.randn(2442, width, generator=rng, device="xpu:0")

    inputs = tuple(slab(w).requires_grad_() for w in (768, 1024, 512))
    dy = tuple(slab(w) for w in (384, 512, 256))
    for update in (False, True):
        if update:
            conv.fc_m0.bias.add_(0.25)
            conv.fc_m0.weight.mul_(0.75)
            conv.so2_m_conv[0].fc.weight.neg_()
        with wigner_prediction("shared"), xe_prediction("wigner", fusion=True) as calls:
            out = gate.project_and_gate(conv, act, *inputs)
            assert out is not None
            dx = torch.autograd.grad(out, inputs, dy)
        assert calls["gate"] == calls["gate_dx"] == 1
        x0, x1, x2 = conv.gemm_outputs_from_packed(*inputs)
        gates, m0 = x0.split((256, 384), dim=1)
        ref = act.forward_m_blocks(gates, (m0, x1, x2))
        dref = torch.autograd.grad(ref, inputs, dy)
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(dx, dref, atol=1e-5, rtol=1e-5)
