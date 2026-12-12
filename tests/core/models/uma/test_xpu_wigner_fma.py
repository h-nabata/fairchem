"""Test compiled Wigner specialization and differentiation independently of timing."""

from __future__ import annotations

from contextlib import nullcontext

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx


@pytest.mark.parametrize("mode", ["off", "on", "explicit"])
def test_wigner_fma_forward_and_adjoint_graphs(monkeypatch, mode):
    pytest.importorskip("triton")
    from fairchem.core.models.uma.nn import portable_wigner as portable
    from fairchem.core.models.uma.nn.wigner_topology import wigner_prediction
    from fairchem.core.models.uma.nn.xpu_compiled_consumer import _fma_options

    monkeypatch.setattr(portable, "_compiled_wigner_enabled", lambda *args: True)
    monkeypatch.setenv("FAIRCHEM_XPU_WIGNER_FMA", "invalid")

    def differentiate(x, idx, w, radial):
        with wigner_prediction("checked", fma=mode):
            packed = portable.producer(x, idx, w, radial, 64)
            out = portable.consumer(*packed, w, idx[1], 4, 128)
        # The backward must use the same specialization outside the policy scope.
        return torch.autograd.grad(out.sum(), (x, w, radial))

    graph = make_fx(differentiate, tracing_mode="fake")(
        torch.empty(4, 9, 64, requires_grad=True),
        torch.empty(2, 7, dtype=torch.int64),
        torch.empty(7, 35, requires_grad=True),
        torch.empty(7, 12 * 64, requires_grad=True),
    )
    ops = torch.ops.fairchem_xpu
    targets = {
        ops.wigner_gather.default,
        ops.wigner_scatter.default,
        ops.wigner_gather_adjoint.default,
        ops.wigner_scatter_adjoint.default,
    }
    calls = [node for node in graph.graph.nodes if node.target in targets]
    assert {node.target for node in calls} == targets
    for node in calls:
        # The dispatcher elides default arguments.
        assert (node.args[-1] if isinstance(node.args[-1], str) else "off") == mode
    assert _fma_options(mode) == {
        "enable_fp_fusion": mode == "on",
        "EXPLICIT_FMA": mode == "explicit",
    }
    with pytest.raises(ValueError, match="WIGNER_FMA"):
        _fma_options("fast")


def test_grf_launch_specialization(monkeypatch):
    compiler = pytest.importorskip("triton.backends.intel.compiler")
    from fairchem.core.models.uma.nn import xpu_compiled_producer as producer

    launches = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append((kwargs["num_warps"], kwargs.get("grf_mode")))

            return launch

    monkeypatch.setattr(producer, "_producer_block", Kernel())
    monkeypatch.setattr(torch.xpu, "device", nullcontext)

    def launch(channels, *, backward):
        launches.clear()
        x = torch.empty(4, 9, channels)
        w = torch.empty(7, 35)
        index = torch.empty(2, 7, dtype=torch.long)
        producer._launch(x, index, w, *([None] * 7), backward=backward)
        return launches

    monkeypatch.delenv("FAIRCHEM_XPU_WIGNER_GRFS", raising=False)
    assert launch(128, backward=True) == [(1, None)] * 3
    monkeypatch.setenv("FAIRCHEM_XPU_WIGNER_GRFS", "256")
    assert launch(128, backward=False) == [(2, None)] * 3
    assert launch(64, backward=True) == [(4, None)] * 3
    if hasattr(compiler.XPUOptions, "grf_mode"):
        assert launch(128, backward=True) == [(1, None), (1, None), (2, "256")]
    monkeypatch.setattr(compiler, "XPUOptions", None)
    with pytest.raises(RuntimeError, match="grf_mode"):
        launch(128, backward=True)
    monkeypatch.setenv("FAIRCHEM_XPU_WIGNER_GRFS", "512")
    with pytest.raises(ValueError, match="WIGNER_GRFS"):
        launch(128, backward=True)


@pytest.mark.skipif(not torch.xpu.is_available(), reason="Requires a real Intel XPU")
@pytest.mark.parametrize("mode", ["off", "on", "explicit"])
def test_compiled_fp32_wigner_adjoint_against_reference(monkeypatch, mode):
    from fairchem.core.models.uma.nn import portable_wigner as portable
    from fairchem.core.models.uma.nn.wigner_topology import wigner_prediction

    monkeypatch.setenv("FAIRCHEM_XPU_WIGNER_GRFS", "256")
    monkeypatch.setenv("TRITON_INTEL_FAST_MATH", "0")
    index = torch.tensor([[0, 2, 3, 0, 4], [1, 1, 2, 3, 2]], device="xpu")
    generator = torch.Generator(device="xpu").manual_seed(711)

    def sample(*shape):
        return (
            torch.randn(*shape, device="xpu", generator=generator) * 0.25
        ).requires_grad_()

    inputs = sample(5, 9, 128), sample(5, 35), sample(5, 12 * 128)

    def run(produce, consume, x, w, radial):
        a, b, c = produce(x, index, w, radial, 128)
        return consume(a[:, ::2], b[:, ::2], c[:, ::2], w, index[1], 5, 128)

    def optimized(*inputs):
        return run(portable.producer, portable.consumer, *inputs)

    reference = run(portable.producer_reference, portable.consumer_reference, *inputs)
    with wigner_prediction("checked", fma=mode):
        result = torch.compile(optimized, dynamic=True)(*inputs)
    vector = torch.randn_like(reference)
    actual = torch.autograd.grad(result, inputs, vector)
    expected = torch.autograd.grad(reference, inputs, vector)
    for value, ref in zip((result, *actual), (reference, *expected)):
        torch.testing.assert_close(value, ref, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("mode", ["off", "on", "explicit"])
@pytest.mark.parametrize("channels", [7, 128])
def test_raw_wigner_interpreter(monkeypatch, mode, channels):
    """Run the Triton kernels themselves, including pitched loads and short tiles."""
    import os

    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Start a separate process with TRITON_INTERPRET=1")
    pytest.importorskip("triton.backends.intel.compiler")
    from fairchem.core.models.uma.nn import (
        portable_wigner as reference,
    )
    from fairchem.core.models.uma.nn import (
        xpu_compiled_consumer as consumer,
    )
    from fairchem.core.models.uma.nn import (
        xpu_compiled_producer as producer,
    )

    monkeypatch.setattr(torch.xpu, "device", nullcontext)
    monkeypatch.setenv("FAIRCHEM_XPU_WIGNER_GRFS", "256")
    monkeypatch.setenv("TRITON_INTEL_FAST_MATH", "0")
    rng = torch.Generator().manual_seed(97)
    index = torch.randint(0, 5, (2, 9), generator=rng)[:, 2:-2]
    target = index[1]

    def sample(*shape):
        return torch.randn(shape, generator=rng) * 0.2

    x = sample(5, 9, channels)
    w = sample(5, 35)
    radial = sample(5, 12 * channels)
    result = producer.gather._init_fn(x, index, w, radial, mode)
    expected = reference.producer_reference(x, index, w, radial, channels)
    incoming = tuple(sample(*t.shape) for t in expected)
    dx = producer._adjoint._init_fn(*incoming, x, index, w, radial, mode)
    dx_ref = reference.producer_adjoint(*incoming, x, index, w, radial, channels)
    blocks = tuple(v[:, ::2].contiguous() for v in result)
    output = consumer.scatter._init_fn(*blocks, w, target, 5, channels, mode)
    output_ref = reference.consumer_reference(*blocks, w, target, 5, channels)
    grad = sample(*output.shape)
    dg = consumer._adjoint._init_fn(grad, *blocks, w, target, channels, mode)
    dg_ref = reference.consumer_adjoint(grad, *blocks, w, target, channels)
    torch.testing.assert_close(
        (result, dx, output, dg),
        (expected, dx_ref, output_ref, dg_ref),
        atol=2e-5,
        rtol=2e-5,
    )
