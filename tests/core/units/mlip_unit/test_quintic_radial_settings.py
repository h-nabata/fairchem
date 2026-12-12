"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from hydra.utils import instantiate

from fairchem.core.units.mlip_unit.api.inference import (
    NAME_TO_INFERENCE_SETTING,
    InferenceSettings,
    describe_inference_settings,
)
from fairchem.core.units.mlip_unit.predict import MLIPPredictUnit


def table_settings():
    return InferenceSettings(
        quintic_radial_mode="table",
        execution_mode="umas_fast_portable",
        merge_mole=True,
        activation_checkpointing=False,
    )


def test_quintic_radial_opt_in_round_trip():
    assert all(
        s.quintic_radial_mode == "off" for s in NAME_TO_INFERENCE_SETTING.values()
    )
    settings = table_settings()
    assert settings.quintic_radial_intervals == 1024
    assert settings.quintic_radial_max_bytes == 256 * 1024**2
    assert instantiate(settings.to_omegaconf()) == settings
    assert "quintic_radial_mode='table'" in describe_inference_settings(settings)


@pytest.mark.parametrize(
    "change",
    [
        {"quintic_radial_mode": "unknown"},
        {"quintic_radial_intervals": False},
        {"quintic_radial_max_bytes": 0},
        {"execution_mode": "general"},
        {"merge_mole": False},
        {"activation_checkpointing": True},
        {"base_precision_dtype": torch.float64},
        {"tf32": True},
        {"compile": True},
        {"xpu_graph": True},
        {"nitro": True},
    ],
)
def test_unsupported_quintic_radial_settings_fail(change):
    with pytest.raises(ValueError, match="(?i)quintic"):
        replace(table_settings(), **change)


def test_fused_quintic_radial_requires_xpu_before_loading_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="requires an Intel XPU"):
        MLIPPredictUnit(
            tmp_path / "unused.pt",
            device="cpu",
            inference_settings=replace(table_settings(), quintic_radial_mode="fused"),
        )
