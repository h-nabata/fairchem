"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

from numbers import Integral

SPIN_KEYS = ("spin_multiplicity", "spin")


def resolve_spin_multiplicity(info, default: int | None = None) -> int | None:
    """Read the spin multiplicity (2S+1) from ASE-style metadata."""
    value = None
    for key in SPIN_KEYS:
        if key not in info:
            continue
        candidate = info[key]
        if isinstance(candidate, bool) or not isinstance(candidate, Integral):
            raise TypeError(
                f"Invalid type for {key}: {type(candidate)}. "
                "Spin multiplicity must be an integer."
            )
        if value is not None and candidate != value:
            raise ValueError(
                f"Conflicting spin multiplicity: spin_multiplicity={value}, "
                f"spin={candidate}."
            )
        value = int(candidate)
    return default if value is None else value
