"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from fairchem.core.models.uma.nn import xpu_quintic_radial as kernels


def _inputs(device="cpu", dtype=torch.float64, width=7):
    generator = torch.Generator().manual_seed(2654)
    table = torch.randn(3, 5, 6, width, dtype=dtype, generator=generator).to(device)
    radii = torch.empty(18, dtype=dtype, device=device)[::2]
    radii.copy_(radii.new_tensor([0, 0.16, 0.4, 0.401, 1.04, 1.2, 1.68, 1.999, 2.0]))
    pairs = torch.empty(27, dtype=torch.long, device=device)[::3]
    pairs.copy_(pairs.new_tensor([2, 0, 2, 1, 1, 2, 0, 1, 2]))
    return radii.requires_grad_(), pairs, table, 2.5


def _powers(radii, pairs, table, inv_step):
    grid = radii * inv_step
    cell = grid.floor().long().clamp(0, table.shape[1] - 1)
    t = (grid - cell).unsqueeze(-1)
    return sum(table[pairs, cell, degree] * t**degree for degree in range(6))


def _check_derivatives(lookup, inputs):
    radii, pairs, table, step = inputs
    expected = _powers(*inputs)
    actual = lookup(*inputs)
    tolerance = 3e-4 if radii.dtype == torch.float32 else 3e-11
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    # Explicitly cover zero strides (broadcast cotangent) and a transposed view.
    cotangent = (
        torch.linspace(-1, 1, actual.numel(), device=radii.device, dtype=radii.dtype)
        .reshape(actual.shape[1], actual.shape[0])
        .T
    )
    for incoming in (torch.ones_like(radii[:1]).expand_as(actual), cotangent):
        grad = torch.autograd.grad(actual, radii, incoming, retain_graph=True)[0]
        ref = torch.autograd.grad(expected, radii, incoming, retain_graph=True)[0]
        torch.testing.assert_close(grad, ref, atol=tolerance, rtol=tolerance)

    # Squaring couples the incoming cotangent to the original lookup. Correct
    # double backward requires both p'' and the derivative of this cotangent.
    def energy(value, function):
        hidden = function(value, pairs, table, step)
        return hidden.mean(dim=0).square().sum()

    vector = torch.linspace(
        0.1, 0.9, len(radii), dtype=radii.dtype, device=radii.device
    )

    def hvp(function):
        (grad,) = torch.autograd.grad(energy(radii, function), radii, create_graph=True)
        return torch.autograd.grad(grad, radii, vector)[0]

    torch.testing.assert_close(
        hvp(lookup), hvp(_powers), atol=tolerance, rtol=tolerance
    )


def test_cpu_rejects_fused_mode_without_loading_compiler(monkeypatch):
    def unexpected(*_):
        pytest.fail("CPU should not load the optional compiler")

    monkeypatch.setattr(kernels, "_load_kernel", unexpected)
    with pytest.raises(RuntimeError, match="Intel XPU"):
        kernels.xpu_quintic_lookup(*_inputs())


def test_public_guards_before_native_launch(monkeypatch):
    def unexpected(*_):
        pytest.fail("Invalid metadata must be rejected before compilation")

    monkeypatch.setattr(kernels, "_load_kernel", unexpected)
    with FakeTensorMode():
        r = torch.empty(3, device="xpu")
        p = torch.empty_like(r, dtype=torch.long)
        c = r.new_empty((2, 5, 6, 4))
        for args in (
            (r, p, c, float("nan")),
            (r, p.int(), c, 2.0),
            (r, p, r.new_empty((2, 5, 5, 4)), 2.0),
            (r, p, c.double(), 2.0),
            (r, p, r.new_empty(c.shape, requires_grad=True), 2.0),
        ):
            with pytest.raises(ValueError, match="Invalid fused quintic"):
                kernels.xpu_quintic_lookup(*args)
        compiler = SimpleNamespace(
            runtime=SimpleNamespace(jit=SimpleNamespace(JITFunction=type))
        )
        monkeypatch.setattr(kernels, "_load_kernel", lambda: (compiler, object()))
        with pytest.raises(RuntimeError, match="native JIT"):
            kernels.xpu_quintic_lookup(r, p, c, 2.0)
        monkeypatch.setattr(kernels, "_load_kernel", lambda: (compiler, type))
        monkeypatch.setattr(kernels, "_fast_math_enabled", lambda _: True)
        with pytest.raises(RuntimeError, match="fast math disabled"):
            kernels.xpu_quintic_lookup(r, p, c, 2.0)


def test_count_launches_from_autograd_worker_threads(monkeypatch):
    class Kernel:
        def __getitem__(self, _grid):
            return lambda *_args, **_kwargs: None

    compiler = SimpleNamespace(
        cdiv=lambda a, b: -(-a // b), next_power_of_2=lambda _: 4
    )
    monkeypatch.setattr(kernels, "_load_kernel", lambda: (compiler, Kernel()))
    monkeypatch.setattr(torch.xpu, "device", lambda _: nullcontext())

    def submit(edges, vjp):
        with FakeTensorMode():
            r = torch.empty(edges, device="xpu")
            p = torch.empty_like(r, dtype=torch.long)
            c = r.new_empty((2, 5, 6, 4))
            g = r.new_empty((edges, 4)) if vjp else None
            kernels._launch_quintic(r, p, c, 2.0, g)

    with kernels.count_quintic_kernel_launches() as counts, ThreadPoolExecutor(
        1
    ) as pool:
        submit(3, False)
        pool.submit(submit, 3, True).result()
        submit(0, False)
    assert counts == {"forward": 1, "vjp": 1}


def test_custom_function_higher_order_and_saved_tensors(monkeypatch):
    calls = []

    def emulate(radii, pairs, table, step, incoming=None):
        if incoming is None:
            calls.append("forward")
            return _powers(radii, pairs, table, step)
        calls.append("vjp")
        with torch.enable_grad():
            x = radii.detach().requires_grad_()
            return torch.autograd.grad(_powers(x, pairs, table, step), x, incoming)[0]

    monkeypatch.setattr(kernels, "_launch_quintic", emulate)
    inputs = _inputs()
    radii, pairs, table, step = inputs
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda x: saved.append(x) or x, lambda x: x
    ):
        kernels._XpuQuintic.apply(*inputs)
    assert [t.data_ptr() for t in saved] == [t.data_ptr() for t in inputs[:3]]
    _check_derivatives(kernels._XpuQuintic.apply, inputs)
    assert "vjp" in calls

    def energy(x):
        return kernels._XpuQuintic.apply(x, pairs, table, step).square().mean()

    def exact(x):
        return _powers(x, pairs, table, step).square().mean()

    # Both PyTorch's legacy batched VJP and its vmap-based Hessian path must
    # keep the batch dimension in ATen; a raw kernel cannot access its storage.
    expected = torch.autograd.functional.hessian(exact, radii)
    actual = torch.autograd.functional.hessian(energy, radii, vectorize=True)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.func.jacrev(torch.func.grad(energy))(radii), expected
    )
    _, hvp = torch.func.jvp(
        torch.func.grad(energy), (radii,), (torch.ones_like(radii),)
    )
    torch.testing.assert_close(hvp, expected.sum(dim=1))


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1", reason="requires Triton interpreter"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_raw_triton_interpreter(monkeypatch, dtype):
    pytest.importorskip("triton.language.extra.intel.libdevice")
    # Execute the same JIT kernel, launch grids and VJP specialization on CPU
    # without passing these tensors through the strict public XPU dispatcher.
    monkeypatch.setattr(torch.xpu, "device", lambda _: nullcontext())
    inputs = _inputs(dtype=dtype, width=131)
    with kernels.count_quintic_kernel_launches() as counts:
        _check_derivatives(kernels._XpuQuintic.apply, inputs)
    assert counts == {"forward": 0, "vjp": 0}
    # Out-of-range pair metadata may never address another table or OOB memory.
    r, p, c, step = inputs
    p[:2] = p.new_tensor([-1, len(c)])
    out = kernels._XpuQuintic.apply(r, p, c, step)
    assert out[:2].isnan().all()
    assert torch.autograd.grad(out.sum(), r)[0][:2].isnan().all()


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires an Intel XPU")
def test_native_launches_and_hvp():
    inputs = _inputs(device="xpu", dtype=torch.float32, width=131)
    with kernels.count_quintic_kernel_launches() as counts:
        _check_derivatives(kernels.xpu_quintic_lookup, inputs)
    assert counts["forward"] > 0
    assert counts["vjp"] > 0
    r, p, c, step = inputs
    with pytest.raises(ValueError, match="layout"):
        kernels.xpu_quintic_lookup(r, p, c.requires_grad_(), step)
