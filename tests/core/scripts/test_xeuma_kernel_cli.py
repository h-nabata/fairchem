"""CPU checks for Xe kernel selection and attribution in the benchmark CLI."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import xeuma

from benchmarks.xeuma import bench


@pytest.mark.parametrize(
    ("fusion", "prepack"), [(None, None), (False, True), (True, False), (True, True)]
)
@pytest.mark.parametrize("mode", [None, "off", "so2", "wigner", "all", "auto"])
def test_cli_records_resolved_policy_and_final_calls(
    mode, fusion, prepack, monkeypatch, tmp_path
):
    model = tmp_path / "model.pt"
    model.touch()
    out = tmp_path / "output"
    argv = [
        "bench",
        "--model",
        str(model),
        "--out",
        str(out),
        "--warmup",
        "1",
        "--repeats",
        "2",
    ]
    if mode is not None:
        argv.extend(["--xe-kernels", mode])
    if fusion is not None:
        argv.append("--so2-fusion" if fusion else "--no-so2-fusion")
    if prepack is not None:
        argv.append("--so2-prepack" if prepack else "--no-so2-prepack")
    monkeypatch.setattr(sys, "argv", argv)
    selected = "wigner" if mode in (None, "auto") else mode
    counts = {}
    calls = []

    def forces(atoms):
        calls.append(len(atoms))
        if selected in ("so2", "all"):
            counts["so2"] = len(calls)
        if selected in ("wigner", "all"):
            counts["producer"] = len(calls)
        return np.zeros_like(atoms.positions)

    def calculator(**kwargs):
        if prepack is None:
            assert "so2_prepack" not in kwargs
        else:
            assert kwargs["so2_prepack"] is prepack
        if fusion is None:
            assert "so2_fusion" not in kwargs
        else:
            assert kwargs["so2_fusion"] is fusion
        if mode is None:
            assert "xe_kernels" not in kwargs
        else:
            assert kwargs["xe_kernels"] == mode
        return SimpleNamespace(
            backend="checked",
            xe_kernels=selected,
            so2_fusion=bool(fusion),
            so2_prepack=bool(prepack),
            last_xe_calls=counts,
            reset=lambda: None,
            graph_counts=dict,
            get_forces=forces,
            get_potential_energy=lambda atoms: 0.0,
        )

    monkeypatch.setattr(xeuma, "XeUMACalculator", calculator)
    bench.main()
    report = json.loads((out / "bench.json").read_text())
    assert calls == [60, 60, 60]
    assert report["so2_fusion"] is bool(fusion)
    assert report["so2_prepack"] is bool(prepack)
    assert report["xe_kernels"] == selected
    assert report["last_xe_calls"] == counts


@pytest.mark.parametrize("mode", ["so2", "wigner", "all", "auto"])
def test_fork_rejects_xe_policy_before_model_io(mode):
    args = SimpleNamespace(backend="fork", xe_kernels=mode)
    with pytest.raises(ValueError, match="fork only supports --xe-kernels off"):
        bench.run(args)


def test_fork_rejects_so2_prepack_before_model_io():
    with pytest.raises(ValueError, match="fork does not support --so2-prepack"):
        bench.run(SimpleNamespace(backend="fork", so2_prepack=True))
