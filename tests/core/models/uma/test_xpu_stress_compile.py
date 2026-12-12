"""Regression tests for repeated compilation at the XPU stress head."""

from __future__ import annotations

import pytest
import torch

from fairchem.core.models.uma import outputs


def _stress_head(energy, pos, cell, batch):
    # Compile the outer caller too. A failed trace can retry at both levels.
    return outputs.compute_forces_and_stress(energy, pos, cell, batch, training=False)


def _inputs(device, step, *, singular=False):
    # 216 atoms, a non-orthogonal cell and changing coordinates and volume.
    axis = torch.arange(6, dtype=torch.float32)
    pos = torch.cartesian_prod(axis, axis, axis).add_(step * 0.03125).to(device)
    height = 0.0 if singular else 6 + step / 32
    cell = torch.tensor(
        [[[6.0, 0.5, 0.0], [0.0, 6.0, 0.25], [0.0, 0.0, height]]],
        dtype=torch.float32,
        device=device,
    )
    batch = torch.zeros(len(pos), dtype=torch.long, device=device)
    pos.requires_grad_()
    cell.requires_grad_()
    energy = pos.double().square().sum() + cell.double().square().sum()
    return energy, pos, cell, batch


@pytest.mark.parametrize(
    ("device", "backend"),
    [
        ("cpu", "eager"),
        ("cpu", "aot_eager"),
        pytest.param(
            "xpu",
            "inductor",
            marks=pytest.mark.skipif(
                not torch.xpu.is_available(), reason="Requires Intel XPU"
            ),
        ),
    ],
)
def test_stress_gradient_boundary_stops_retracing(
    device, backend, monkeypatch, compile_reset_state
):
    from torch._dynamo.utils import counters

    if device == "cpu":
        # Exercise the production boundary with host tensors. Change only
        # the device policy, retaining Dynamo's actual compilation state.
        select = outputs._use_xpu_stress_gradients
        monkeypatch.setattr(
            outputs,
            "_use_xpu_stress_gradients",
            lambda kind, training, retain: select("xpu", training, retain),
        )

    compiled = torch.compile(_stress_head, backend=backend, dynamic=True)

    def check(step):
        expected = _stress_head(*_inputs(device, step))
        force, stress = compiled(*_inputs(device, step))
        torch.testing.assert_close(
            force, expected[0], rtol=0, atol=0 if device == "cpu" else 1e-4
        )
        torch.testing.assert_close(
            stress, expected[1], rtol=0, atol=0 if device == "cpu" else 1e-5
        )
        assert stress.dtype == torch.float64

    graphs = counters["stats"]["unique_graphs"]
    for step in range(4):
        check(step)
    assert counters["stats"]["unique_graphs"] > graphs
    warmed = counters["frames"]["total"]
    for step in range(4, 34):
        check(step)
    assert counters["frames"]["total"] == warmed

    # An asynchronous device assertion could poison subsequent accelerator
    # tests. Exercise the same compiled volume check on the CPU.
    if device == "cpu":
        with pytest.raises(RuntimeError, match="nonzero cell volume"):
            compiled(*_inputs(device, 0, singular=True))


def test_stress_gradient_boundary_is_inference_only(monkeypatch):
    select = outputs._use_xpu_stress_gradients
    assert not select("xpu", False, False)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert select("xpu", False, False)
    assert not select("cpu", False, False)
    assert not select("cuda", False, False)
    assert not select("xpu", True, False)
    assert not select("xpu", False, True)
    monkeypatch.setattr(outputs.gp_utils, "initialized", lambda: True)
    assert not select("xpu", False, False)
