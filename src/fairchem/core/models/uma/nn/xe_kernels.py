"""Prediction-local selection of optional Xe FP32 kernels.

The graph sees only the immutable policy. The opaque device operations update
the counts on each execution, including when called from compiled code.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

_POLICY = ContextVar("xe_kernel_policy", default="off")
_FUSION = ContextVar("xe_so2_fusion", default=False)
_PREPACK = ContextVar("xe_so2_prepack", default=False)
_COUNTS = ContextVar("xe_kernel_counts", default=None)


def use_xe_wigner() -> bool:
    return _POLICY.get() in ("wigner", "all")


def use_xe_so2() -> bool:
    return _POLICY.get() in ("so2", "all")


def use_so2_fusion() -> bool:
    return _FUSION.get()


def use_so2_prepack() -> bool:
    return _PREPACK.get()


def record_xe_call(name: str) -> None:
    counts = _COUNTS.get()
    if counts is not None:
        counts[name] = counts.get(name, 0) + 1


@contextmanager
def xe_prediction(mode: str, *, fusion: bool = False, prepack: bool = False):
    """Pair with wigner_prediction to keep the adjoint on this thread."""
    if mode not in ("off", "so2", "wigner", "all"):
        raise ValueError("unknown Xe kernel selection")
    counts = dict(so2=0, so2_dx=0, producer=0, consumer=0)
    if fusion:
        counts.update(gate=0, gate_dx=0)
    packed = _PREPACK.set(prepack)
    gate = _FUSION.set(fusion)
    policy = _POLICY.set(mode)
    calls = _COUNTS.set(counts)
    try:
        yield counts
    finally:
        _COUNTS.reset(calls)
        _POLICY.reset(policy)
        _FUSION.reset(gate)
        _PREPACK.reset(packed)
