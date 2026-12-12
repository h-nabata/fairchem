"""Compare the C++ host instantiation with the fork's portable PyTorch producer."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import torch

from fairchem.core.models.uma.nn.portable_wigner import producer_reference


def check(executable: Path):
    raw = bytearray(subprocess.check_output([str(executable.resolve()), "--oracle"]))
    channels, nodes, edges = 128, 7, 11
    index = torch.frombuffer(raw, dtype=torch.int64, count=2 * edges).view(2, edges)
    values = torch.frombuffer(raw, dtype=torch.float32, offset=2 * edges * 8)
    x, w, radial, packed = values.split(
        (nodes * 9 * channels, edges * 35, edges * 12 * channels, edges * 18 * channels)
    )
    expected = producer_reference(
        x.view(nodes, 9, channels),
        index,
        w.view(edges, 35),
        radial.view(edges, -1),
        channels,
    )
    for m, reference in enumerate(expected):
        actual = packed[: reference.numel()].view_as(reference)
        torch.testing.assert_close(actual, reference, rtol=0, atol=2e-6)
        print(
            f"m={m} elements={actual.numel()} max_abs={float((actual - reference).abs().max()):.8g}"
        )
        packed = packed[reference.numel() :]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    check(parser.parse_args().executable)
