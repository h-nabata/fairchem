"""Locate potential host reads and review a separate PyTorch Kineto trace.

Run `python -m benchmarks.xeuma.sync_audit src` from the checkout. Omit
paths to scan every Python file below the current directory. With
`--trace path.json[.gz]`, analyze an existing trace without importing PyTorch
or opening any device. Timings are diagnostic, including profiler overhead.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

_WINDOW = "xeuma::profile_once"
_OPS = {"aten::_local_scalar_dense", "aten::is_nonzero", "aten::nonzero", "aten::copy_"}
# The Python bindings do not always have a corresponding ATen event.
_PYTHON = re.compile(r"<built-in method (cpu|numpy|tolist|item) of Tensor ")
_WAITS = {
    "zeEventHostSynchronize",
    "zeCommandQueueSynchronize",
    "zeCommandListHostSynchronize",
    "zeFenceHostSynchronize",
    "zeDeviceSynchronize",
    "urEventWait",
    "urQueueFinish",
    "cudaStreamSynchronize",
    "cudaEventSynchronize",
    "cudaDeviceSynchronize",
}


def _candidate(call):
    func = call.func
    if isinstance(func, ast.Name) and func.id in {"bool", "nonzero", "synchronize"}:
        return func.id
    if isinstance(func, ast.Attribute):
        if func.attr in {"item", "cpu", "numpy", "tolist", "nonzero", "synchronize"}:
            return func.attr
        if func.attr == "to":
            devices = call.args[:1] + [
                k.value for k in call.keywords if k.arg == "device"
            ]
            if any(isinstance(d, ast.Constant) and d.value == "cpu" for d in devices):
                return "to_cpu"
    return None


def inventory(paths):
    """Return syntactic candidates. Receiver types and aliases are unresolved."""
    files = set()
    for path in map(Path, paths):
        if path.is_dir():
            files.update(path.rglob("*.py"))
        else:
            files.add(path)
    rows = []
    for file in sorted(files):
        tree = ast.parse(file.read_bytes(), filename=str(file))
        # Report the method's line even on a multiline chained call.
        rows.extend(
            {"file": str(file), "line": node.func.end_lineno, "kind": kind}
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and (kind := _candidate(node))
        )
    rows.sort(key=lambda row: (row["file"], row["line"]))
    return {
        "files": len(files),
        "counts": dict(Counter(row["kind"] for row in rows)),
        "candidates": rows,
    }


def _cpu_scopes(events):
    """Pair CPU ops with the closest enclosing UMA or user scope on that thread."""
    stacks = defaultdict(list)
    for event in sorted(events, key=lambda e: (e["ts"], -e["dur"])):
        stack = stacks[event["pid"], event["tid"]]
        end = event["ts"] + event["dur"]
        while stack and stack[-1][0] < end:
            stack.pop()
        name = event["name"]
        if (
            name.startswith("fairchem_xpu::") or event["cat"] == "user_annotation"
        ) and name != _WINDOW:
            stack.append((end, name))
        yield event, stack[-1][1] if stack else None


def _add(groups, event, **fields):
    key = tuple(fields.items())
    row = groups.setdefault(key, {**fields, "calls": 0, "sum_us": 0.0})
    row["calls"] += 1
    row["sum_us"] += event["dur"]
    if "bytes" in event.get("args", {}):
        row["reported_bytes"] = row.get("reported_bytes", 0) + event["args"]["bytes"]


def _rank(groups):
    return sorted(groups.values(), key=lambda row: -row["sum_us"])


def summarize_trace(path):
    """Aggregate raw Kineto durations and transfers linked by External id."""
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        events = [e for e in json.load(f)["traceEvents"] if e["ph"] == "X"]
    window = next((e for e in events if e.get("name") == _WINDOW), None)
    host = (
        e
        for e in events
        if e.get("cat") in {"cpu_op", "user_annotation", "python_function"}
        or e.get("name") in _WAITS
    )
    candidates, waits, transfers, kernels = {}, {}, {}, {}
    links = {}
    for event, scope in _cpu_scopes(host):
        # Exclude profiler startup and final drain. Include autograd worker threads.
        if window and not (
            window["ts"] <= event["ts"]
            and event["ts"] + event["dur"] <= window["ts"] + window["dur"]
        ):
            continue
        name = event["name"]
        args = event.get("args", {})
        if event["cat"] == "cpu_op" and (key := args.get("External id")) is not None:
            # Reused IDs in combined traces cannot reliably identify a caller.
            links[key] = (name, scope) if key not in links else (None, None)
        if name in _OPS:
            _add(candidates, event, name=name, scope=scope)
        elif name in _WAITS:
            _add(waits, event, name=name, scope=scope)
        elif match := _PYTHON.match(name):
            _add(
                candidates,
                event,
                name=f"Tensor.{match[1]}",
                scope=scope,
                caller=args.get("CallFrom"),
            )

    indices = set()
    for event in events:
        cat = event.get("cat")
        if cat not in {"gpu_memcpy", "kernel"}:
            continue
        args = event.get("args", {})
        if "device" in args:
            indices.add(args["device"])
        if cat == "gpu_memcpy":
            op, scope = links.get(args.get("External id"), (None, None))
            _add(transfers, event, name=event["name"], cpu_op=op, scope=scope)
        else:
            _add(kernels, event, name=event["name"])

    return {
        "host_candidates": _rank(candidates),
        "host_wait_apis": _rank(waits),
        "device_copies": _rank(transfers),
        "device_indices": sorted(indices),
        "device_kernel_events": sum(row["calls"] for row in kernels.values()),
        "top_device_kernels": _rank(kernels)[:20],
        "scope": (
            "Host candidates can execute entirely on CPU. Durations include "
            "dispatch and pending work. Wait API "
            "durations cover only observed calls. Nested calls and asynchronous "
            "device durations can overlap. Device rows cover the full trace. "
            "Missing events can reflect profiler support."
        ),
    }


def profile_once(callback, device, *, trace_path=None):
    """Profile one warmed evaluation, separately from all timed samples."""
    import torch

    device = torch.device(device)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type != "cpu":
        if device.type not in {"xpu", "cuda"}:
            raise ValueError(f"Unsupported profiler device: {device}")
        activity = getattr(torch.profiler.ProfilerActivity, device.type.upper(), None)
        if activity in torch.profiler.supported_activities():
            activities.append(activity)
        accelerator = getattr(torch, device.type)
        accelerator.synchronize(device)
    with torch.profiler.profile(activities=activities, with_stack=True) as profiler:
        with torch.profiler.record_function(_WINDOW):
            callback()
        if device.type != "cpu":
            accelerator.synchronize(device)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(trace_path) if trace_path else Path(tmp) / "trace.json"
        profiler.export_chrome_trace(str(path))
        report = summarize_trace(path)
    report["activities"] = [a.name for a in activities]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", nargs="*", type=Path, help="Python files or directories"
    )
    parser.add_argument(
        "--trace", type=Path, help="Read a Kineto trace instead of scanning Python"
    )
    args = parser.parse_args()
    if args.trace and args.paths:
        parser.error("--trace cannot be combined with source paths")
    if args.trace:
        result = summarize_trace(args.trace)
    else:
        result = inventory(args.paths or ["."])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
