from __future__ import annotations

import json

import torch

from benchmarks.xeuma.sync_audit import inventory, profile_once, summarize_trace


def test_inventory_handles_chains_comments_and_multiple_paths(tmp_path):
    source = tmp_path / "example.py"
    source.write_text(
        """# x.item()
s = "bool(x)"
bool(torch.nonzero(x))
(x.cpu()
 .numpy()
 .tolist())
x.to(device="cpu").item()
torch.xpu.synchronize()
x.to("xpu")
"""
    )
    result = inventory([tmp_path, source])
    assert result["files"] == 1
    assert result["counts"] == dict.fromkeys(
        ["bool", "item", "cpu", "nonzero", "numpy", "tolist", "synchronize", "to_cpu"],
        1,
    )
    assert [(r["kind"], r["line"]) for r in result["candidates"][2:5]] == [
        ("cpu", 4),
        ("numpy", 5),
        ("tolist", 6),
    ]


def test_only_correlated_device_copies_are_assigned_to_a_scope(tmp_path):
    def event(cat, name, start, duration, *, tid=1, **args):
        return {
            "cat": cat,
            "name": name,
            "ts": start,
            "dur": duration,
            "ph": "X",
            "args": args,
            "tid": tid,
            "pid": 1,
        }

    op = "aten::_local_scalar_dense"
    scope = "fairchem_xpu::wigner_scatter"
    events = [
        event("user_annotation", "xeuma::profile_once", 10, 60),
        event("cpu_op", scope, 12, 40),
        event("cpu_op", op, 13, 25, **{"External id": 13}),
        event("cpu_op", op, 14, 1, tid=2),
        event("xpu_driver", "zeEventHostSynchronize", 20, 2),
        event("xpu_driver", "zeDeviceSynchronize", 75, 3),
        event("kernel", "_producer_block", 11, 5, device=0),
        event(
            "gpu_memcpy",
            "Memcpy D2M",
            20,
            1,
            device=0,
            **{"bytes": 1, "External id": 13},
        ),
        event("gpu_memcpy", "Memcpy D2M", 21, 2, device=0),
    ]
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"traceEvents": events[::-1]}))
    report = summarize_trace(path)
    assert report["device_kernel_events"] == 1
    assert report["device_indices"] == [0]
    assert report["host_wait_apis"] == [
        {"name": "zeEventHostSynchronize", "scope": scope, "calls": 1, "sum_us": 2}
    ]
    assert [r["scope"] for r in report["host_candidates"]] == [scope, None]
    unknown, linked = report["device_copies"]
    assert unknown["cpu_op"] is None
    assert unknown["scope"] is None
    assert linked["cpu_op"] == op
    assert linked["scope"] == scope
    assert linked["reported_bytes"] == 1


def test_real_profiler_one_cpu_pass_no_device_inference(tmp_path):
    tensor = torch.tensor([1.0])
    path = tmp_path / "kineto.json.gz"
    calls = []

    def evaluate():
        calls.append(1)
        with torch.profiler.record_function("generate_graph"):
            return bool(tensor), tensor.item(), tensor.nonzero()

    report = profile_once(evaluate, torch.device("cpu"), trace_path=path)
    assert calls == [1]
    assert report["activities"] == ["CPU"]
    assert report["device_copies"] == []
    assert report["host_wait_apis"] == []
    assert report["device_kernel_events"] == 0
    rows = report["host_candidates"]
    assert summarize_trace(path)["host_candidates"] == rows
    counts = {r["name"]: r["calls"] for r in rows if r["scope"] == "generate_graph"}
    assert counts["aten::_local_scalar_dense"] == 2
    assert counts["aten::nonzero"] == 1
