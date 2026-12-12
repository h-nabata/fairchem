"""One owned Wigner topology per prediction, shared across layers and adjoints."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch


def _check_kernel_indices(index, num_nodes):
    if index.numel() and bool(((index < 0) | (index >= num_nodes)).any()):
        raise ValueError("edge indices are outside the node range")


class _Topology:
    # The graph can see the carrier, but only kernel implementations receive
    # the checked snapshot. Independent set_ aliases can bypass _version.
    def __init__(self, carrier: torch.Tensor, snapshot: torch.Tensor, nodes: int):
        self.carrier = carrier
        self.storage = carrier.untyped_storage()
        self.version = carrier._version
        self.snapshot = snapshot
        self.target = snapshot[1]
        self.snapshot_version = snapshot._version
        self.nodes = nodes

    def lookup(self, index, nodes):
        if (
            nodes != self.nodes
            or self.carrier._version != self.version
            or self.snapshot._version != self.snapshot_version
            or index.ndim not in (1, 2)
            or index.is_inference()
            or index._version != self.version
            or index.is_neg()
            or index.dtype != self.snapshot.dtype
            or index.device != self.snapshot.device
            or index.untyped_storage() is not self.storage
        ):
            return None
        edges = self.snapshot.shape[1]
        offset = index.storage_offset()
        length = index.shape[-1]
        if (
            index.ndim == 2
            and index.shape[0] == 2
            and index.stride() == self.snapshot.stride()
            and 0 <= offset <= edges - length
        ):
            if length == edges:
                return self.snapshot
            return self.snapshot.narrow(1, offset, length)
        start = offset - self.snapshot.stride(0)
        if index.ndim == 1 and index.stride() == (1,) and 0 <= start <= edges - length:
            if length == edges:
                return self.target
            return self.target.narrow(0, start, length)
        return None


@dataclass
class _State:
    topology: _Topology | None = None
    checks: int = 0
    hits: int = 0


# Keep dynamic tensors out of Dynamo guards. The opaque operators read the
# corresponding state at execution time, including on compiled replays.
_POLICY = ContextVar("wigner_policy", default=None)
_STATE = ContextVar("wigner_topology", default=None)


@contextmanager
def wigner_prediction(mode, fma="off"):
    """Select the XPU implementation without modifying process-wide switches."""
    if mode not in ("reference", "checked", "shared") or fma not in (
        "off",
        "on",
        "explicit",
    ):
        raise ValueError("invalid Wigner policy")
    if mode == "reference" and fma != "off":
        raise ValueError("Wigner FMA requires compiled XPU kernels")
    state = _State()
    policy_token = _POLICY.set((mode, fma))
    token = _STATE.set(state)
    try:
        if mode in ("checked", "shared"):
            # Python context variables are local to a thread. Keep the single
            # device adjoint with the forward pass for this prediction.
            with torch.autograd.set_multithreading_enabled(False):
                yield state
        else:
            yield state
    finally:
        state.topology = None
        _STATE.reset(token)
        _POLICY.reset(policy_token)


@torch.library.custom_op("fairchem_xpu::wigner_topology", mutates_args=())
def prepare_topology(index: torch.Tensor, nodes: int) -> torch.Tensor:
    """Freeze a new internal edge list before the first message-passing block."""
    if (
        index.ndim != 2
        or index.shape[0] != 2
        or index.dtype not in (torch.int32, torch.int64)
        or nodes < 0
    ):
        raise ValueError("expected integer indices [2, edges] and nonnegative nodes")
    state = _STATE.get()
    if state is not None:
        state.topology = None
        state.checks += 1
    snapshot = index.clone(memory_format=torch.contiguous_format)
    _check_kernel_indices(snapshot, nodes)
    if state is None or snapshot.is_inference() or _POLICY.get()[0] != "shared":
        return snapshot
    carrier = snapshot.clone()
    state.topology = _Topology(carrier, snapshot, nodes)
    return carrier


@prepare_topology.register_fake
def _fake_topology(index, nodes):
    return index.new_empty(index.shape)


def kernel_indices(index, nodes):
    """Return the validated storage that the kernel must read, or check live."""
    state = _STATE.get()
    if state is not None:
        if state.topology is not None:
            snapshot = state.topology.lookup(index, nodes)
            if snapshot is not None:
                state.hits += 1
                if index.device.type == "xpu":
                    # Validation completed on the host. Retain the allocation
                    # until kernels on any consuming stream have completed.
                    snapshot.record_stream(torch.xpu.current_stream(index.device))
                return snapshot
        state.checks += 1
    _check_kernel_indices(index, nodes)
    return index
