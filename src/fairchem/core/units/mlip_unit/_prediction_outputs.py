"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

from collections import defaultdict

import torch

AUXILIARY_LEVELS = {
    "forces": "atom",
    "stress": "system",
    "hessian": "system",
    "hessian_vector_product": "atom",
    "embeddings": "atom",
}


def energy_auxiliary_fields(energy_name):
    """Yield the output key, property and row level for an energy head."""
    prefix = energy_name.removesuffix("energy")
    for prop, level in AUXILIARY_LEVELS.items():
        yield prefix + prop, prop, level


def _task_fields(tasks, predictions):
    for task in tasks:
        if task.name in predictions:
            yield task.name, task.property, task.level

    # Explicit checkpoint tasks take precedence, even if their output is absent.
    declared = {task.property for task in tasks}
    for task in tasks:
        if task.property == "energy":
            for name, prop, level in energy_auxiliary_fields(task.name):
                if prop not in declared and name in predictions:
                    yield name, prop, level


def _can_use_whole_batch(data, dataset_to_tasks):
    if len(data.dataset) < 2 or len(set(data.dataset)) != 1:
        return False
    properties = [task.property for task in dataset_to_tasks.get(data.dataset[0], ())]
    if len(set(properties)) != len(properties):
        return False
    batch = data.batch
    return bool(
        (batch[1:] >= batch[:-1]).all()
        & (batch >= 0).all()
        & (batch < len(data.dataset)).all()
    )


def collate_task_outputs(data, dataset_to_tasks, predictions, requested):
    """Group checkpoint and energy-head outputs by property in system order."""
    whole_batch = _can_use_whole_batch(data, dataset_to_tasks)
    datasets = data.dataset[:1] if whole_batch else data.dataset
    collated = defaultdict(list)
    provided = []
    batch_by_device = {}

    def select_rows(name, value, level, system):
        if not torch.is_tensor(value) or value.ndim == 0:
            raise ValueError(
                f"Prediction {name!r} must be a tensor with a {level} dimension"
            )
        expected = len(data.dataset) if level == "system" else data.batch.numel()
        if value.shape[0] != expected:
            raise ValueError(
                f"Prediction {name!r} has {value.shape[0]} {level} rows; expected {expected}"
            )
        if level == "system":
            return value if whole_batch else value[system].unsqueeze(0)
        if level != "atom":
            raise RuntimeError(
                f"Unrecognized task level={level} found in data batch at position {system}"
            )
        if whole_batch or len(datasets) == 1:
            return value
        # Heads can live on different devices. Share each index transfer across
        # properties without changing the device of the caller's batch.
        if value.device not in batch_by_device:
            batch_by_device[value.device] = data.batch.to(value.device)
        return value[batch_by_device[value.device] == system]

    for system, dataset in enumerate(datasets):
        if dataset not in dataset_to_tasks:
            raise ValueError(
                f"Unknown prediction dataset {dataset!r} at system {system}"
            )
        properties = set()
        for name, prop, level in _task_fields(dataset_to_tasks[dataset], predictions):
            collated[prop].append(select_rows(name, predictions[name], level, system))
            properties.add(prop)
        provided.append(properties)

    if requested is not None:
        for system, properties in enumerate(provided):
            if missing := set(requested) - properties:
                raise ValueError(
                    f"Requested properties {sorted(missing)} are unavailable for system {system} (dataset={datasets[system]!r})"
                )

    if whole_batch:
        # The predictor can reuse its output buffers on its next call.
        return {prop: values[0].clone() for prop, values in collated.items()}
    return {
        prop: values[0]
        if len(datasets) == 1 and len(values) == 1
        else torch.cat(values)
        for prop, values in collated.items()
    }
