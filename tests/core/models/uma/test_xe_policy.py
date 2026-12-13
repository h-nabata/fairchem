"""Xe selection stays local to FP32 inference and leaves ASE / CPU unchanged."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from xeuma import XeUMACalculator

from fairchem.core import FAIRChemCalculator
from fairchem.core.calculate import pretrained_mlip
from fairchem.core.models.uma.nn.so2_layers import SO2_m_Conv_Block
from fairchem.core.models.uma.nn.wigner_topology import wigner_prediction
from fairchem.core.models.uma.nn.xe_kernels import (
    record_xe_call,
    use_so2_fusion,
    use_xe_so2,
    use_xe_wigner,
    xe_prediction,
)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(device="cpu", xe_kernels="wigner"),
        dict(backend="portable", xe_kernels="so2"),
        dict(backend="graph", xe_kernels="all"),
        dict(xe_kernels="unknown"),
        dict(device="cpu", so2_fusion=True),
        dict(xe_kernels="off", so2_fusion=True),
        dict(xe_kernels="all", so2_fusion=True),
        dict(precision="bf16", xe_kernels="so2"),
        dict(three_m=True, xe_kernels="so2"),
        dict(fma="on", xe_kernels="wigner"),
    ],
)
def test_incompatible_selection_before_loading(monkeypatch, kwargs):
    monkeypatch.setattr(
        pretrained_mlip,
        "get_predict_unit",
        lambda *a, **k: pytest.fail("unexpected model I/O"),
    )
    with pytest.raises(ValueError, match="Xe kernels|xe_kernels|so2_fusion"):
        XeUMACalculator(**kwargs)


def test_nested_and_concurrent_modes():
    def policy():
        return use_xe_wigner(), use_xe_so2()

    assert policy() == (False, False)
    assert not use_so2_fusion()
    with xe_prediction("wigner", fusion=True) as parent:
        assert use_so2_fusion()
        assert policy() == (True, False)
        record_xe_call("consumer")
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(policy).result() == (False, False)
            assert not pool.submit(use_so2_fusion).result()
        with (
            pytest.raises(ValueError, match="interrupted"),
            xe_prediction("so2") as child,
        ):
            assert not use_so2_fusion()
            record_xe_call("so2")
            assert policy() == (False, True)
            raise ValueError("interrupted")
        assert policy() == (True, False)
        assert use_so2_fusion()
        assert child["so2"] == 1
        assert parent["so2"] == 0
        assert parent["consumer"] == 1
        assert child["consumer"] == 0
    assert not use_so2_fusion()
    assert policy() == (False, False)


@pytest.mark.parametrize("prop", ["hessian", "hessian_vector_product", "forces"])
def test_higher_derivatives_use_reference(monkeypatch, prop):
    calc = XeUMACalculator.__new__(XeUMACalculator)
    calc.xe_kernels = "all"
    calc.so2_fusion = True
    calc.joint_forces = False
    calc._mode = "shared"
    calc.fma = "off"

    def check(*args):
        assert use_so2_fusion() == (prop == "forces")
        assert use_xe_wigner() == use_xe_so2() == (prop == "forces")

    monkeypatch.setattr(FAIRChemCalculator, "_calculate", check)
    calc._calculate(None, [prop], [])
    assert not any(calc.last_xe_calls.values())


def test_cpu_never_needs_xpu_operators():
    layer = SO2_m_Conv_Block(2, 128, 128, 2, 2).eval().requires_grad_(False)
    x = torch.randn(2442, 256, requires_grad=True)
    with xe_prediction("all") as calls:
        y = layer.packed_linear(x)
        (grad,) = torch.autograd.grad(y.square().sum(), x, create_graph=True)
        (hv,) = torch.autograd.grad(grad.sum(), x)
    assert not any(calls.values())
    block = layer.block_weight()
    torch.testing.assert_close(y, x @ block.T, atol=0, rtol=0)
    torch.testing.assert_close(hv, (2 * (torch.ones_like(x) @ block.T)) @ block)


@pytest.mark.skipif(not torch.xpu.is_available(), reason="Requires Intel XPU")
def test_packed_dispatch_and_weight_updates(monkeypatch):
    monkeypatch.setenv("TRITON_INTEL_FAST_MATH", "0")
    from fairchem.core.models.uma.nn import xpu_so2  # noqa: F401

    layer = SO2_m_Conv_Block(2, 128, 128, 2, 2).to("xpu").eval().requires_grad_(False)
    x = torch.randn(2442, 256, device="xpu", requires_grad=True)
    upstream = torch.randn_like(x)
    for i in range(2):
        if i:
            layer.fc.weight.mul_(0.5)
        with wigner_prediction("shared"), xe_prediction("all") as calls:
            out = layer.packed_linear(x)
            (dx,) = torch.autograd.grad(out, x, upstream)
        assert calls["so2"] == calls["so2_dx"] == 1
        ref = layer.packed_linear(x)
        (ref_dx,) = torch.autograd.grad(ref, x, upstream)
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(dx, ref_dx, rtol=1e-5, atol=1e-5)
    layer.train().requires_grad_(True)
    with xe_prediction("all") as calls:
        (dw,) = torch.autograd.grad(layer.packed_linear(x), layer.fc.weight, upstream)
        assert not any(calls.values())
        assert dw.isfinite().all()


@pytest.mark.skipif(not torch.xpu.is_available(), reason="Requires Intel XPU")
def test_compiled_packed_policy_switch(monkeypatch):
    monkeypatch.setenv("TRITON_INTEL_FAST_MATH", "0")
    from fairchem.core.models.uma.nn import xpu_so2  # noqa: F401

    layer = SO2_m_Conv_Block(2, 128, 128, 2, 2).to("xpu").eval().requires_grad_(False)
    apply = torch.compile(layer.packed_linear, backend="aot_eager", fullgraph=True)
    x = torch.randn(2442, 256, device="xpu", requires_grad=True)
    dy = torch.randn_like(x)
    y = layer.packed_linear(x)
    (dx,) = torch.autograd.grad(y, x, dy)
    for mode in ("off", "all", "off"):
        with wigner_prediction("shared"), xe_prediction(mode) as calls:
            out = apply(x)
            (actual,) = torch.autograd.grad(out, x, dy)
        assert calls["so2"] == calls["so2_dx"] == int(mode == "all")
        torch.testing.assert_close(out, y, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(actual, dx, atol=1e-5, rtol=1e-5)


def test_auto_selects_only_verified_device_and_mode(monkeypatch):
    from xeuma import _resolve_xe_kernels

    def select(mode="auto", backend="shared", fma="off", three_m=False):
        return _resolve_xe_kernels(mode, "xpu:1", backend, fma, three_m)

    seen = []
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.xpu, "get_device_name", lambda d: seen.append(d) or "Intel Arc Pro B70"
    )
    assert select(backend="portable") == "off"
    assert select(backend="general") == "off"
    assert select(backend="checked") == "off"
    assert select(fma="on") == "off"
    assert select(three_m=True) == "off"
    assert select("off") == "off"
    assert not seen
    assert select() == "wigner"
    assert seen == ["xpu:1"]
    monkeypatch.setattr(torch.xpu, "get_device_name", lambda d: "Intel Arc A770")
    assert select() == "off"


def test_legacy_instance_without_kernel_policy(monkeypatch):
    calc = XeUMACalculator.__new__(XeUMACalculator)
    calc.joint_forces = False
    calc._mode = "shared"
    calc.fma = "off"
    monkeypatch.setattr(FAIRChemCalculator, "_calculate", lambda *args: None)
    calc._calculate(None, ["forces"], [])
    assert not any(calc.last_xe_calls.values())
