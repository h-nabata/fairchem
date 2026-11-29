"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from ase.build import molecule
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from fairchem.core.scripts.create_finetune_dataset import (
    compute_normalizer_and_linear_reference,
    launch_processing,
    write_ase_db,
)
from fairchem.core.scripts.create_uma_finetune_dataset import create_yaml
from fairchem.core.units.mlip_unit.mlip_unit import (
    compute_loss,
    compute_metrics,
    filter_inference_only_tasks,
)
from tests.core.regression_suite.tiny_model import write_tiny_checkpoint


@pytest.mark.parametrize("mode", ["e", "ef", "efs"])
def test_finetune_computes_only_supervised_properties(tmp_path, mode):
    atoms = molecule("H2O")
    labels = {"energy": -1.5}
    if "f" in mode:
        labels["forces"] = np.zeros((len(atoms), 3))
        # No three-dimensional stress exists for the zero-volume slab.
        atoms.set_cell([12, 12, 0])
        atoms.pbc = [True, True, False]
    if "s" in mode:
        atoms.set_cell([12, 12, 12])
        labels["stress"] = np.zeros(6)
    atoms.calc = SinglePointCalculator(atoms, **labels)
    source = tmp_path / "water.traj"
    write(source, atoms)
    folder = tmp_path / "lmdb"
    folder.mkdir()
    write_ase_db((folder / "data.aselmdb", [source], 0), required_properties=labels)
    rms, refs = compute_normalizer_and_linear_reference(
        folder, 1, use_forces="forces" in labels
    )
    assert rms == 1.0
    create_yaml(
        str(folder), str(folder), float(rms), refs, tmp_path, "omol", mode, "tiny"
    )
    with initialize_config_dir(config_dir=str(tmp_path), version_base=None):
        cfg = compose(config_name="uma_sm_finetune_template")
    cfg.runner.train_eval_unit.model.checkpoint_location = str(
        write_tiny_checkpoint(tmp_path / "tiny.pt")
    )
    model = instantiate(cfg.runner.train_eval_unit.model)
    tasks = filter_inference_only_tasks(instantiate(cfg.data.tasks_list))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for training, loader in (
        (True, cfg.train_dataloader),
        (False, cfg.eval_dataloader),
    ):
        model.train(training)
        dataset = instantiate(loader.dataset)
        batch = instantiate(loader.collate_fn)([dataset[0]])
        pred = model(batch)
        assert set(pred) == labels.keys()
        assert batch.cell.requires_grad == ("stress" in labels)
        loss = sum(compute_loss(tasks, pred, batch).values())
        assert loss.isfinite()
        if training:
            optimizer.zero_grad()
            loss.backward()
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            assert gradients
            assert all(g.isfinite().all() for g in gradients)
            assert any(g.count_nonzero() for g in gradients)
            optimizer.step()
        else:
            for task in tasks:
                metrics = compute_metrics(task, pred, batch, dataset_name="omol")
                assert metrics.keys() == set(task.metrics)
                assert all(np.isfinite(metric.metric) for metric in metrics.values())


def test_finetune_rejects_unlabeled_split(tmp_path):
    atoms = molecule("H2O")
    atoms.calc = SinglePointCalculator(atoms, energy=-1.5)
    source = tmp_path / "source"
    source.mkdir()
    write(source / "water.traj", atoms)
    output = tmp_path / "val"
    with pytest.raises(
        ValueError, match=r"No structures with all required labels .*energy, forces"
    ):
        launch_processing(source, output, 1)
    assert "Missing forces" in (output / "data.0000.failed").read_text()
