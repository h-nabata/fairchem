"""ASE cache, precision selection and paired benchmark contracts."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase.build import molecule
from xeuma import XeUMACalculator

from benchmarks.xeuma.bench import compare
from fairchem.core.calculate import pretrained_mlip


@pytest.fixture()
def requests(monkeypatch):
    calls = []

    def predict(batch, *, requested_properties):
        calls.append(requested_properties)
        values = {"energy": torch.tensor([2.0]), "forces": -batch.pos}
        return {k: values[k] for k in requested_properties}

    def load(model, *, device, inference_settings, workers):
        assert not inference_settings.tf32
        assert not inference_settings.nitro
        return SimpleNamespace(
            model=SimpleNamespace(
                module=SimpleNamespace(
                    backbone=SimpleNamespace(
                        blocks=[SimpleNamespace(edge_wise=SimpleNamespace())]
                    )
                )
            ),
            supports_requested_properties=True,
            dataset_to_tasks={
                "omol": [SimpleNamespace(property=k) for k in ("energy", "forces")]
            },
            inference_settings=inference_settings,
            validate_atoms_data=lambda frame, task: frame.info.update(charge=0, spin=1),
            predict=predict,
        )

    monkeypatch.setattr(pretrained_mlip, "get_predict_unit", load)
    return calls


@pytest.mark.parametrize("joint", [True, False])
def test_joint_energy_then_forces_and_invalidation(requests, joint):
    water = molecule("H2O")
    water.calc = XeUMACalculator(device="cpu", joint_forces=joint)
    assert water.calc.backend == "portable"
    block = water.calc.predictor.model.module.backbone.blocks[0]
    assert block.edge_wise.edge_tile == water.calc.edge_tile == 2048
    assert water.get_potential_energy() == 2
    water.get_forces()
    assert requests == (
        [("energy", "forces")] if joint else [("energy",), ("energy", "forces")]
    )
    water.positions[0, 0] += 0.02
    np.testing.assert_allclose(water.get_forces(), -water.positions)
    water.info["charge"] = 1
    water.get_forces()
    assert len(requests) == (3 if joint else 4)


@pytest.mark.parametrize(
    "kw",
    [
        {"precision": "fp16"},
        {"backend": "checked"},
        {"backend": "graph"},
        {"backend": "shared"},
        {"backend": "unknown"},
        {"backend": "general", "three_m": True},
        {"precision": "bf16_3prod", "backend": "portable"},
        {"precision": "bf16", "compile": True},
        {"precision": "bf16", "hessian": True},
        {"edge_tile": 0},
        {"recompute": "all"},
        {"edge_tile": 3, "recompute": "half"},
        {"fma": "on"},
    ],
)
def test_incompatible_policy_rejected_before_model_io(kw, monkeypatch):
    monkeypatch.setattr(
        pretrained_mlip,
        "get_predict_unit",
        lambda *a, **k: pytest.fail("attempted load"),
    )
    with pytest.raises(ValueError):
        XeUMACalculator(device="cpu", **kw)


def test_explicit_b_and_graph(requests):
    calc = XeUMACalculator(device="cpu", precision="bf16_3prod")
    assert calc.backend == "general"
    assert calc.predictor.inference_settings.series_b.low_precision_emulation
    graph = XeUMACalculator(device="xpu:0", backend="graph")
    assert graph.predictor.inference_settings.xpu_graph
    assert graph.predictor.inference_settings.compile_scope == "blocks"
    assert graph.graph_counts()["replay_count"] == 0


def test_errors_use_per_atom_energy_and_max_component():
    reference = {"energy": np.array([0.0]), "forces": np.zeros((1, 3, 3))}
    actual = {**reference, "energy": np.array([2.5e-5])}
    assert compare(actual, reference, 3)["within_A_limits"]
    bad = np.zeros((1, 3, 3))
    bad[0, 2, 1] = 1.2e-4
    assert not compare({**actual, "forces": bad}, reference, 3)["within_A_limits"]
    with pytest.raises(ValueError, match="incompatible"):
        compare({**actual, "forces": bad[0]}, reference, 3)


@pytest.mark.parametrize(
    "name, size, pbc",
    [
        ("water", 3, False),
        ("ammonia", 4, False),
        ("benzene", 12, False),
        ("si8", 8, True),
        ("si64", 64, True),
        ("si216", 216, True),
        ("si1000", 1000, True),
    ],
)
def test_size_sweep_geometries(name, size, pbc):
    from benchmarks.xeuma.bench import _input

    atoms = _input(name)
    assert len(atoms) == size
    assert (atoms.pbc == pbc).all()
    assert np.isfinite(atoms.positions).all()


def test_medium_sweep_default_and_legacy():
    from benchmarks.xeuma.bench import _input
    from benchmarks.xeuma.sweep import cases, parse_args

    cli = ["--model", "model.pt", "--out", "out", "--device", "xpu:0"]
    defaults = list(cases(parse_args(cli)))
    assert [name for name, _, _ in defaults] == [
        "benzene36",
        "c60",
        "si64",
        "c120",
        "si216",
        "nacl288",
    ]
    for (_, structure, periodic), n in zip(
        defaults, (36, 60, 64, 120, 216, 288), strict=True
    ):
        atoms = _input(structure)
        assert len(atoms) == n
        assert (atoms.pbc == periodic).all()
        assert periodic == (n in (64, 216, 288))
        np.testing.assert_array_equal(atoms.positions, _input(structure).positions)
    legacy = parse_args([*cli, "--cpp", "cpp.xyz"])
    assert [label for label, *_ in cases(legacy)] == [
        "water",
        "ammonia",
        "benzene",
        "si8",
        "si64",
        "si216",
        "si1000",
        "cpp",
    ]
    with pytest.raises(SystemExit):
        parse_args([*cli, "--suite", "medium", "--cpp", "cpp.xyz"])


def test_medium_sweep_checks_external_structures(tmp_path):
    from ase import Atoms

    from benchmarks.xeuma.sweep import cases

    path = tmp_path / "rubrene.extxyz"
    args = SimpleNamespace(suite="medium", rubrene=path, valinomycin=None)
    for n, periodic in ((3, False), (301, False), (70, True)):
        Atoms("C" * n, pbc=periodic, cell=[20] * 3).write(path)
        with pytest.raises(ValueError, match="nonperiodic 70-atom"):
            list(cases(args))
    Atoms("C70").write(path)
    assert ("rubrene", str(path), False) in list(cases(args))


def test_medium_metrics_count_each_system_once_and_expose_regressions():
    from benchmarks.xeuma.sweep import medium_metrics

    reports = {
        "c60": {"contract": {"natoms": 60}, "speedup": 0.5},
        "si216": {"contract": {"natoms": 216}, "speedup": 2},
    }
    result = medium_metrics(reports)
    assert result["geometric_mean_speedup"] == pytest.approx(1)
    assert result["minimum_speedup"] == 0.5
    assert result["slower_systems"] == ["c60"]
    reports["c60"]["contract"]["natoms"] = 3
    with pytest.raises(ValueError, match="Unexpected medium system"):
        medium_metrics(reports)


def test_sweep_rejects_unpaired_timing():
    from benchmarks.xeuma.sweep import summarize

    report = dict(
        contract={"seeds": [7104]},
        precision="fp32",
        within_A_limits=True,
        device="cpu",
        threads=2,
        compile=False,
        edge_chunk_size=None,
        neighbor_skin=0.0,
        median_ms=1,
        p95_ms=1,
        samples_ms=[1],
        process_peak_rss_bytes=40,
        max_abs_error={"energy": 0.0},
    )
    assert summarize(report, report)["speedup"] == 1
    for invalid in (
        {"contract": {}},
        {"threads": 4},
        {"precision": "bf16"},
        {"within_A_limits": False},
        {"compile": True},
    ):
        with pytest.raises(ValueError, match="Inconsistent"):
            summarize(report, {**report, **invalid})


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, True),
        ({"so2_fusion": False}, False),
        ({"compile": True}, False),
        ({"compile": True, "so2_fusion": True}, True),
        ({"xe_kernels": "wigner"}, False),
        ({"xe_kernels": "wigner", "so2_fusion": True}, True),
        ({"xe_kernels": "off"}, False),
        ({"device": "cpu"}, False),
    ],
)
def test_so2_fusion_is_automatic_only_for_auto_on_b70(
    requests, monkeypatch, kwargs, expected
):
    pytest.importorskip("triton.backends.intel.compiler")
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
    monkeypatch.setattr(torch.xpu, "get_device_name", lambda _: "Intel Arc Pro B70")
    calc = XeUMACalculator(**kwargs)
    assert calc.so2_fusion is expected
    assert not requests


@pytest.mark.parametrize(
    ("options", "active"),
    [
        ({}, False),
        ({"compile": True}, False),
        ({"compile": True, "so2_prepack": True}, True),
        ({"so2_prepack": True}, True),
        ({"so2_prepack": False}, False),
        ({"xe_kernels": "wigner"}, False),
        ({"xe_kernels": "wigner", "so2_prepack": True}, True),
        ({"device": "cpu"}, False),
    ],
)
def test_so2_prepack_selection(requests, monkeypatch, options, active):
    pytest.importorskip("triton.backends.intel.compiler")
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
    monkeypatch.setattr(torch.xpu, "get_device_name", lambda _: "Intel Arc Pro B70")
    calc = XeUMACalculator(**options)
    assert calc.so2_prepack is active
    assert not requests


def test_so2_prepack_rejects_incompatible_modes():
    with pytest.raises(TypeError, match="so2_prepack"):
        XeUMACalculator(device="cpu", so2_prepack="auto")
    for opts in (
        {"device": "cpu"},
        {"xe_kernels": "off"},
        {"xe_kernels": "so2"},
        {"xe_kernels": "all"},
    ):
        with pytest.raises(ValueError, match="so2_prepack"):
            XeUMACalculator(so2_prepack=True, **opts)
