"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import io
import json
import logging
import math
import time
from collections import OrderedDict, defaultdict, deque
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from multiprocessing import cpu_count
from numbers import Integral, Real
from statistics import median
from threading import Lock, RLock
from typing import TYPE_CHECKING, Any
from weakref import WeakValueDictionary

import numpy as np
import torch
from monty.dev import requires

try:
    import ray
    from ray import serve

    ray_installed = True
except ImportError:
    ray_installed = False

    def _identity_decorator(*args, **kwargs):
        def decorator(obj):
            return obj

        return decorator

    class _ServeStub:
        batch = staticmethod(_identity_decorator)
        deployment = staticmethod(_identity_decorator)
        multiplexed = staticmethod(_identity_decorator)

        class schema:
            LoggingConfig = staticmethod(lambda **kwargs: None)

    serve = _ServeStub()

from fairchem.core.common._exception_frames import clear_exception_tracebacks
from fairchem.core.components.serve_utils import (
    get_app_handle_with_retry,
    get_ray_connection_info,
    wait_for_serve_ready,
)
from fairchem.core.datasets.atomic_data import atomicdata_list_to_batch
from fairchem.core.units.mlip_unit.api.model_spec import (
    ModelSpec,
    ModelSpecNotRegisteredError,
)

# ``ModelSpec`` and the Ray Serve lifecycle helpers live in leaf modules so that
# ``units.mlip_unit.predict`` can import them without importing this module (a
# cycle: batch_server -> units.mlip_unit -> predict -> batch_server). They are
# re-exported here because this module was their original home.
__all__ = [
    "AutobatchConfig",
    "AutobatchResult",
    "BatchConfig",
    "BatchPredictServer",
    "DeploymentConfig",
    "ModelSpec",
    "ModelSpecNotRegisteredError",
    "MultiplexedBatchPredictServer",
    "delete_batch_predict_server",
    "get_app_handle_with_retry",
    "get_ray_connection_info",
    "probe_optimal_batch_size",
    "setup_batch_predict_server",
    "setup_multiplexed_batch_predict_server",
    "update_batch_config",
    "update_served_predict_unit",
    "wait_for_serve_ready",
]

if TYPE_CHECKING:
    from fairchem.core.datasets.atomic_data import AtomicData
    from fairchem.core.units.mlip_unit import MLIPPredictUnit


def _to_cpu(obj: Any) -> Any:
    """Return a CPU-resident copy of ``obj`` so it can be deserialized on CPU-only Ray workers.

    Uses ``torch.save`` + ``torch.load(map_location="cpu")`` which transparently
    handles arbitrary object graphs containing tensors, ``nn.Module`` instances,
    OmegaConf containers, etc., without needing to walk and mutate the structure.
    """

    buf = io.BytesIO()
    torch.save(obj, buf)
    buf.seek(0)
    return torch.load(buf, map_location="cpu", weights_only=False)


# Centralized batching defaults. Kept here (not on the server class
# __init__s) so the two setup helpers can't drift apart silently.
DEFAULT_MAX_BATCH_SIZE = 512
DEFAULT_BATCH_WAIT_TIMEOUT_S = 0.1
MAX_NUM_MODELS_PER_REPLICA = 3
MODEL_SPEC_CACHE_CAPACITY = MAX_NUM_MODELS_PER_REPLICA * 4
_RAY_STARTUP_LOCK = Lock()


def _batch_atom_count(batch: list[AtomicData]) -> int:
    """Count atoms using tensor shapes, without reductions or device synchronization."""
    return sum(sample.num_nodes for sample in batch)


@dataclass
class DeploymentConfig:
    """Typed mirror of the most common ``@serve.deployment`` / ``.options()`` kwargs.

    Fields default to ``None`` and are dropped before being forwarded to
    Ray Serve, so unspecified options inherit Ray Serve's own defaults
    rather than this class re-asserting them.
    """

    num_replicas: int | None = None
    ray_actor_options: dict | None = None
    # ``autoscaling_config`` accepts a dict or a ``ray.serve.schema.AutoscalingConfig``;
    # ``logging_config`` accepts a dict or ``ray.serve.schema.LoggingConfig``.
    autoscaling_config: Any = None
    max_ongoing_requests: int | None = None
    max_queued_requests: int | None = None
    max_replicas_per_node: int | None = None
    graceful_shutdown_timeout_s: float | None = None
    graceful_shutdown_wait_loop_s: float | None = None
    health_check_period_s: float | None = None
    health_check_timeout_s: float | None = None
    logging_config: Any = None
    user_config: dict | None = None
    placement_group_bundles: list | None = None
    placement_group_strategy: str | None = None
    request_router_config: Any = None

    def to_options_kwargs(self) -> dict[str, Any]:
        """Return ``{name: value}`` for fields that were explicitly set (non-None)."""
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class BatchConfig:
    """Typed mirror of kwargs accepted by ``BatchPredictServer.__init__`` and
    ``MultiplexedBatchPredictServer.__init__``.
    """

    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE
    batch_wait_timeout_s: float = DEFAULT_BATCH_WAIT_TIMEOUT_S
    split_oom_batch: bool = False

    def __post_init__(self):
        if (
            isinstance(self.max_batch_size, bool)
            or not isinstance(self.max_batch_size, Integral)
            or self.max_batch_size < 1
        ):
            raise ValueError("max_batch_size must be a positive integer")
        if (
            isinstance(self.batch_wait_timeout_s, bool)
            or not isinstance(self.batch_wait_timeout_s, Real)
            or not math.isfinite(self.batch_wait_timeout_s)
            or self.batch_wait_timeout_s < 0
        ):
            raise ValueError("batch_wait_timeout_s must be a finite nonnegative number")
        if not isinstance(self.split_oom_batch, (bool, np.bool_)):
            raise ValueError("split_oom_batch must be a boolean")
        self.max_batch_size = int(self.max_batch_size)
        self.batch_wait_timeout_s = float(self.batch_wait_timeout_s)
        self.split_oom_batch = bool(self.split_oom_batch)

    def to_init_kwargs(self) -> dict[str, Any]:
        """Return ``{name: value}`` for fields that were explicitly set (non-None)."""
        return {k: v for k, v in asdict(self).items() if v is not None}

    def to_user_config(self) -> dict[str, Any]:
        """
        Return this config as a Ray Serve ``user_config`` payload.

        Ray Serve pushes ``user_config`` to *every* replica and invokes
        ``reconfigure`` there, which is the only supported way to change
        batching across a multi-replica deployment: a ``DeploymentHandle``
        call reaches exactly one replica.

        The payload must be JSON-serializable, which all fields already are.
        """
        return asdict(self)


class BatchPredictServerMixin:
    """
    Shared batched-inference logic mixed into Ray Serve deployment classes.

    This mixin is **not** decorated with ``@serve.deployment`` so that it
    can be used as a regular base class.  The concrete subclasses
    ``BatchPredictServer`` and ``MultiplexedBatchPredictServer`` apply the
    decorator themselves.
    """

    def configure_batching(
        self,
        max_batch_size: int,
        batch_wait_timeout_s: float,
    ) -> None:
        """
        Configure batching parameters at runtime.

        Args:
            max_batch_size: Maximum number of atoms in a batch.
            batch_wait_timeout_s: Timeout in seconds to wait for a full batch.
        """
        config = BatchConfig(max_batch_size, batch_wait_timeout_s)
        self.predict.set_max_batch_size(config.max_batch_size)
        self.predict.set_batch_wait_timeout_s(config.batch_wait_timeout_s)

    def reconfigure(self, user_config: dict) -> None:
        """
        Apply batching parameters pushed by Ray Serve to every replica.

        Ray Serve calls this on each replica after ``__init__`` and again
        whenever the deployment's ``user_config`` changes, so it is the only
        mechanism that updates batching fleet-wide. Prefer it over calling
        ``configure_batching`` through a ``DeploymentHandle``, which reaches
        exactly one replica and silently leaves the rest on their old config.

        Args:
            user_config: Payload produced by :meth:`BatchConfig.to_user_config`.
                Unknown keys are ignored; absent keys leave the current value
                in place.
        """
        if not user_config:
            return

        max_batch_size = user_config.get("max_batch_size")
        batch_wait_timeout_s = user_config.get("batch_wait_timeout_s")
        split_oom_batch = user_config.get("split_oom_batch")

        config = BatchConfig(
            max_batch_size=max_batch_size
            if max_batch_size is not None
            else DEFAULT_MAX_BATCH_SIZE,
            batch_wait_timeout_s=batch_wait_timeout_s
            if batch_wait_timeout_s is not None
            else DEFAULT_BATCH_WAIT_TIMEOUT_S,
            split_oom_batch=split_oom_batch if split_oom_batch is not None else False,
        )

        if max_batch_size is not None:
            self.predict.set_max_batch_size(config.max_batch_size)
        if batch_wait_timeout_s is not None:
            self.predict.set_batch_wait_timeout_s(config.batch_wait_timeout_s)
        if split_oom_batch is not None:
            self.split_oom_batch = config.split_oom_batch

        logging.info(
            f"Reconfigured batching: max_batch_size={max_batch_size} "
            f"batch_wait_timeout_s={batch_wait_timeout_s} "
            f"split_oom_batch={split_oom_batch}"
        )

    def get_predict_unit_attribute(self, attribute_name: str, **kwargs) -> Any:
        # Move the returned value to CPU so that callers running on
        # CPU-only Ray workers can deserialize it without requiring CUDA
        # (e.g. ``atom_refs`` typically contains tensors stored on the
        # server's device).
        return _to_cpu(getattr(self.predict_unit, attribute_name))

    def validate_atoms_data(self, atoms_info: dict, task_name: str, **kwargs) -> dict:
        """
        Run the predict unit's validation and return the (possibly mutated) atoms.info.

        Validation may set defaults (e.g. charge, spin) on ``atoms.info``.
        Because the caller needs those mutations applied locally, this method
        accepts and returns the ``atoms.info`` dict rather than a full
        ``Atoms`` object.

        Args:
            atoms_info: Copy of ``atoms.info`` from the caller's Atoms object.
            task_name: Task name passed through to the predict unit.

        Returns:
            The mutated ``atoms.info`` dict with any defaults applied.
        """
        from ase import Atoms

        # Build a minimal Atoms stub just for validation — only atoms.info
        # is read/mutated by validate_atoms_data implementations.
        stub = Atoms()
        stub.info = atoms_info
        self.predict_unit.validate_atoms_data(stub, task_name)
        return stub.info

    def update_predict_unit(self, predict_unit) -> None:
        """
        Update the predict unit with a new checkpoint.

        Args:
            predict_unit: New MLIPPredictUnit instance (Ray resolves any ObjectRef
                before invoking this method, so the argument is always the actual object)
        """
        self.predict_unit = predict_unit
        logging.info("predict_unit updated")

    def _run_batched_inference(
        self,
        items: list[AtomicData],
        predict_unit: MLIPPredictUnit,
        undo_element_references: bool,
    ) -> list[dict]:
        """
        Run batched inference with OOM splitting.
        """
        from fairchem.core.calculate.batched_inference import (
            _compatibility_key,
            _normalize_requested_properties,
            _requires_single_system,
        )

        if not items:
            return []
        settings = getattr(predict_unit, "inference_settings", None)
        default_requested = getattr(settings, "requested_properties", None)
        groups = defaultdict(list)
        for index, data in enumerate(items):
            if data.num_graphs != 1:
                raise ValueError("Each server request must contain exactly one system")
            requested = _normalize_requested_properties(
                data.get("_requested_properties", None)
            )
            if requested is not None and not getattr(
                predict_unit, "supports_requested_properties", False
            ):
                raise ValueError("The predictor does not support requested_properties")
            if len(items) == 1:
                return self._run_compatible_batch(
                    items, predict_unit, undo_element_references, requested
                )
            effective = default_requested if requested is None else requested
            # A property need not exist for every dataset. Mixing datasets can
            # produce a shortened collated tensor that cannot be assigned back
            # to the right request by its shape alone.
            # Dense Hessians have system-dependent square shapes, and UMA
            # computes them for one structure at a time. A batch window may
            # still contain several such requests; isolate their forward calls.
            key = (
                requested,
                index
                if _requires_single_system(predict_unit, data, effective)
                else _compatibility_key(data),
            )
            groups[key].append(index)
        if len(groups) == 1:
            return self._run_compatible_batch(
                items, predict_unit, undo_element_references, requested
            )
        ordered = [None] * len(items)
        for (requested, _), indices in groups.items():
            outputs = self._run_compatible_batch(
                [items[index] for index in indices],
                predict_unit,
                undo_element_references,
                requested,
            )
            for index, output in zip(indices, outputs, strict=True):
                ordered[index] = output
        return ordered

    def _run_compatible_batch(
        self, items, predict_unit, undo_element_references, requested
    ) -> list[dict]:
        # Property selection is a per-call option, not per-atom metadata.
        # The selection is shared by every retry when a batch is split on OOM.
        predict_kwargs = (
            {} if requested is None else {"requested_properties": requested}
        )
        data_deque: deque[list[AtomicData]] = deque([items])
        results: list[dict] = []
        while data_deque:
            oom = False
            current = data_deque.popleft()
            try:
                batch = atomicdata_list_to_batch(
                    current, exclude_keys=["_requested_properties"]
                )
                predict = getattr(
                    predict_unit, "_predict_owned_batch", predict_unit.predict
                )
                preds = predict(
                    batch,
                    undo_element_references=undo_element_references,
                    **predict_kwargs,
                )
                results.extend(self._split_predictions(preds, batch, predict_unit))
            except torch.OutOfMemoryError as err:
                if not self.split_oom_batch:
                    raise torch.OutOfMemoryError(
                        "Out of memory during batched inference. "
                        "This can happen when the batch contains systems of very different sizes. "
                        "Consider reducing max_batch_size or setting split_oom_batch=True "
                        "to automatically split OOM batches. "
                        "Note: split_oom_batch is useful for heterogeneous batches but may "
                        "impact performance for homogeneous workloads."
                    ) from err
                if len(current) == 1:
                    raise torch.OutOfMemoryError(
                        "Out of memory for a single system left in batch. "
                        "Try reducing max_batch_size or using a model with lower memory requirements."
                    ) from err
                logging.warning(
                    "Caught out of memory error. Splitting batch and retrying."
                )
                oom = True
                clear_exception_tracebacks(err)
                device = torch.device(
                    getattr(predict_unit, "device", current[0].pos.device)
                )
            finally:
                # Split results own CPU storage. Do not keep the failed or
                # completed collated tensors alive during allocator cleanup or
                # while allocating the next (possibly smaller) batch.
                preds = None
                batch = None
            if oom:
                if device.type in {"cuda", "xpu"}:
                    accelerator = getattr(torch, device.type)
                    with accelerator.device(device):
                        accelerator.empty_cache()
                mid = len(current) // 2
                data_deque.appendleft(current[mid:])
                data_deque.appendleft(current[:mid])
        return results

    @staticmethod
    def _normalize_undo_flags(
        undo_element_references: bool | list[bool],
        num_requests: int,
    ) -> list[bool]:
        """
        Normalize a batched ``undo_element_references`` argument to one flag
        per request.

        ``@serve.batch`` collects *every* argument of the decorated function
        into a list, so a scalar-looking parameter arrives as a list with one
        entry per co-batched request. A non-empty list is always truthy, so
        forwarding it straight to ``predict_unit.predict`` would silently undo
        element references even when every caller asked not to.

        Args:
            undo_element_references: The value as received by the batch
                function: a list (one entry per request) when at least one
                caller supplied the argument, or the scalar default otherwise.
            num_requests: Number of requests in the batch window.

        Returns:
            A list of ``num_requests`` booleans.

        Raises:
            ValueError: If a list was received whose length does not match
                ``num_requests``.
        """
        if isinstance(undo_element_references, (list, tuple)):
            if len(undo_element_references) != num_requests:
                raise ValueError(
                    "Batched undo_element_references has length "
                    f"{len(undo_element_references)} but the batch contains "
                    f"{num_requests} request(s)."
                )
            flags = list(undo_element_references)
        else:
            flags = [undo_element_references] * num_requests
        if any(not isinstance(flag, (bool, np.bool_)) for flag in flags):
            raise TypeError("undo_element_references must contain boolean values")
        return [bool(flag) for flag in flags]

    def _run_grouped_inference(
        self,
        data_list: list[AtomicData],
        undo_flags: list[bool],
        predict_unit: MLIPPredictUnit,
    ) -> list[dict]:
        """
        Run inference for one model, grouped by ``undo_element_references``.

        Requests that disagree on ``undo_element_references`` cannot share a
        forward pass, so they are dispatched as separate sub-batches and the
        results are reassembled in the original request order.

        Args:
            data_list: AtomicData objects collected by ``@serve.batch``.
            undo_flags: One ``undo_element_references`` flag per request.
            predict_unit: The predict unit to run all of these requests with.

        Returns:
            List of prediction dictionaries, one per input, in original order.
        """
        undo_flags = self._normalize_undo_flags(undo_flags, len(data_list))
        results: list[dict | None] = [None] * len(data_list)

        groups: dict[bool, list[int]] = defaultdict(list)
        for index, flag in enumerate(undo_flags):
            groups[flag].append(index)

        for flag, indices in groups.items():
            group_results = self._run_batched_inference(
                [data_list[index] for index in indices], predict_unit, flag
            )
            for index, prediction in zip(indices, group_results, strict=True):
                results[index] = prediction

        return results

    async def __call__(
        self,
        data: AtomicData,
        undo_element_references: bool = True,
        **kwargs,
    ) -> dict:
        """
        Main entry point for inference requests.

        Args:
            data: Single AtomicData object
            undo_element_references: Whether to undo element references in predictions

        Returns:
            Prediction dictionary for this system
        """
        predictions = await self.predict(data, undo_element_references)
        return predictions

    def _split_predictions(
        self,
        predictions: dict,
        batch: AtomicData,
        predict_unit=None,
    ) -> list[dict]:
        """
        Split batched predictions back into individual system predictions.

        Args:
            predictions: Dictionary of batched prediction tensors
            batch: The batched AtomicData used for inference

        Returns:
            List of prediction dictionaries, one per system
        """
        levels = {}
        for dataset, tasks in getattr(predict_unit, "dataset_to_tasks", {}).items():
            if dataset not in batch.dataset:
                continue
            for task in tasks:
                if task.level not in {"atom", "system"}:
                    continue
                if task.property in levels and levels[task.property] != task.level:
                    raise ValueError(
                        f"Conflicting prediction levels for {task.property!r}"
                    )
                levels[task.property] = task.level
        system_count = batch.num_graphs
        atom_count = batch.num_nodes
        # AtomicData validates contiguous system ordering. Count-based slices
        # avoid rescanning every atom and allocating a dynamic boolean-index
        # result for each request/property (and avoid accelerator nonzero syncs).
        atom_sizes = batch.natoms.tolist()
        atom_start = 0
        split_preds = []
        for i in range(system_count):
            system_predictions = {}
            atom_end = atom_start + atom_sizes[i]

            for key, pred in predictions.items():
                if not torch.is_tensor(pred) or pred.ndim == 0:
                    raise TypeError(
                        f"Prediction {key!r} must be a tensor with a leading batch dimension"
                    )
                level = levels.get(key)
                if pred.shape[0] == system_count and level != "atom":
                    # Per-system prediction
                    system_predictions[key] = pred[i : i + 1]
                elif pred.shape[0] == atom_count and level != "system":
                    # Per-atom prediction
                    system_predictions[key] = pred[atom_start:atom_end]
                else:
                    raise ValueError(
                        f"Cannot split prediction for key '{key}': "
                        f"unexpected shape {pred.shape} for batch size {system_count} "
                        f"and num_atoms {atom_count}"
                    )

                # Move to CPU before returning so the caller (which may be a
                # CPU-only Ray worker) can deserialize the result without
                # requiring CUDA.
                if hasattr(system_predictions[key], "detach"):
                    system_predictions[key] = (
                        system_predictions[key].detach().to("cpu", copy=True)
                    )

            split_preds.append(system_predictions)
            atom_start = atom_end

        return split_preds


@serve.deployment(
    logging_config=serve.schema.LoggingConfig(log_level="WARNING"),
    max_ongoing_requests=300,
)
class BatchPredictServer(BatchPredictServerMixin):
    """
    Ray Serve deployment that batches incoming inference requests
    for a single pre-loaded model.
    """

    def __init__(
        self,
        predict_unit_ref,
        max_batch_size: int,
        batch_wait_timeout_s: float,
        split_oom_batch: bool = False,
    ):
        """
        Initialize with a Ray object reference to a PredictUnit.

        Args:
            predict_unit_ref: Ray object reference to an MLIPPredictUnit instance
            max_batch_size: Maximum number of atoms in a batch.
                The actual number of atoms will likely be larger than this as batches
                are split when num atoms exceeds this value.
            batch_wait_timeout_s: Timeout in seconds to wait for a prediction
            split_oom_batch: If True, automatically split batches that cause OOM errors
                and retry with smaller sub-batches. This is useful when running batches
                with very different sized systems (e.g., mixed molecules and bulk
                materials), but may impact performance for homogeneous workloads.
                Defaults to False.
        """
        self.predict_unit = ray.get(predict_unit_ref)
        self.split_oom_batch = split_oom_batch
        self.configure_batching(max_batch_size, batch_wait_timeout_s)

        logging.info(
            "BatchPredictServer initialized with predict_unit from object store"
        )

    @serve.batch(batch_size_fn=_batch_atom_count)
    async def predict(
        self,
        data_list: list[AtomicData],
        undo_element_references: bool | list[bool] = True,
    ) -> list[dict]:
        """
        Process a batch of AtomicData objects with the pre-loaded model.

        Args:
            data_list: List of AtomicData objects (automatically batched by
                Ray Serve).
            undo_element_references: Whether to undo element references. Ray
                Serve batches this into one value per request; requests that
                disagree are dispatched as separate sub-batches.

        Returns:
            List of prediction dictionaries, one per input, in original order.
        """
        undo_flags = self._normalize_undo_flags(undo_element_references, len(data_list))
        return self._run_grouped_inference(data_list, undo_flags, self.predict_unit)

    async def is_multiplexed(self) -> bool:
        return False


@serve.deployment(
    logging_config=serve.schema.LoggingConfig(log_level="WARNING"),
    max_ongoing_requests=300,
)
class MultiplexedBatchPredictServer(BatchPredictServerMixin):
    """
    Ray Serve deployment that supports multiplexed model loading with batching.

    Unlike ``BatchPredictServer`` which serves a single pre-loaded model,
    this deployment loads models on demand using ``@serve.multiplexed``.
    Different clients request models with a :class:`ModelSpec`; its deterministic
    ``model_id`` is used only for Serve routing and LRU cache identity. The spec
    travels with each request and supplies the loader configuration.

    **Batching with per-model routing.**  ``@serve.batch`` collects requests
    from concurrent ``__call__`` invocations.  Because
    ``serve.get_multiplexed_model_id()`` is only reliable in per-request
    context (``__call__``), each request captures its ``model_id`` there and
    passes it explicitly as a second positional argument to ``predict()``.
    Inside the batch function, requests are grouped by ``model_id``, each
    group is processed with the correct cached ``predict_unit`` via
    ``await self.get_model(model_id)`` (LRU cache hit), and results are
    reassembled in original request order.
    """

    def __init__(
        self,
        max_batch_size: int,
        batch_wait_timeout_s: float,
        split_oom_batch: bool = False,
    ):
        """
        Initialize the multiplexed predict server.

        Args:
            max_batch_size: Maximum number of atoms in a batch.
            batch_wait_timeout_s: Timeout in seconds to wait for a prediction.
            split_oom_batch: If True, automatically split batches that cause OOM errors
                and retry with smaller sub-batches. This is useful when running batches
                with very different sized systems (e.g., mixed molecules and bulk
                materials), but may impact performance for homogeneous workloads.
                Defaults to False.
        """
        self.split_oom_batch = split_oom_batch
        self._specs: OrderedDict[str, ModelSpec] = OrderedDict()
        self._active_spec_counts: dict[str, int] = defaultdict(int)
        self._spec_capacity = MODEL_SPEC_CACHE_CAPACITY
        self.configure_batching(max_batch_size, batch_wait_timeout_s)
        logging.info("MultiplexedBatchPredictServer initialized")

    def _register_spec(self, spec: ModelSpec, *, pin: bool = False) -> str:
        """Record a model configuration long enough for the multiplexed loader."""
        if not isinstance(spec, ModelSpec):
            raise TypeError(f"spec must be a ModelSpec, got {type(spec).__name__}")

        model_id = spec.model_id
        existing = self._specs.get(model_id)
        if existing is not None and existing.canonical_dict() != spec.canonical_dict():
            raise ValueError(f"ModelSpec hash collision for model_id={model_id!r}")
        self._specs[model_id] = spec
        self._specs.move_to_end(model_id)
        if pin:
            self._active_spec_counts[model_id] += 1
        self._evict_specs()
        return model_id

    def _release_spec(self, model_id: str) -> None:
        """Unpin an in-flight spec and restore the steady-state cache bound."""
        remaining = self._active_spec_counts[model_id] - 1
        if remaining > 0:
            self._active_spec_counts[model_id] = remaining
        else:
            self._active_spec_counts.pop(model_id, None)
        self._evict_specs()

    def _evict_specs(self) -> None:
        """Evict least-recent specs that are not needed by active requests."""
        while len(self._specs) > self._spec_capacity:
            evictable_id = next(
                (
                    candidate_id
                    for candidate_id in self._specs
                    if candidate_id not in self._active_spec_counts
                ),
                None,
            )
            if evictable_id is None:
                return
            del self._specs[evictable_id]

    async def is_multiplexed(self) -> bool:
        return True

    @serve.batch(
        batch_size_fn=_batch_atom_count,
        max_concurrent_batches=1,
    )
    async def predict(
        self,
        data_list: list[AtomicData],
        model_id_list: list[str],
        spec_list: list[ModelSpec],
        undo_element_references: bool | list[bool] = True,
    ) -> list[dict]:
        """
        Process a batch of AtomicData objects, grouped by model_id.

        Requests for different models accumulate in the same ``@serve.batch``
        window and are then dispatched in sequential per-model groups.  The
        ``model_id`` for each request is passed explicitly from ``__call__``
        (where ``serve.get_multiplexed_model_id()`` is still valid) rather than
        being read inside this function (where only one request context is
        active).

        Args:
            data_list: List of AtomicData objects (automatically batched by
                Ray Serve).
            model_id_list: Corresponding model IDs, one per request.
            spec_list: Corresponding model specs, used to keep in-flight requests
                registered even when the bounded spec table evicts older entries.
            undo_element_references: Whether to undo element references. Ray
                Serve batches this into one value per request; requests that
                disagree are dispatched as separate sub-batches.

        Returns:
            List of prediction dictionaries, one per input, in original order.
        """
        num_requests = len(data_list)
        if len(model_id_list) != num_requests or len(spec_list) != num_requests:
            raise ValueError(
                "Batched request arguments have mismatched lengths: "
                f"{num_requests} data, {len(model_id_list)} model_id(s), "
                f"{len(spec_list)} spec(s)."
            )
        undo_flags = self._normalize_undo_flags(undo_element_references, num_requests)

        # Group (original_index, data, spec, undo_flag) tuples by model_id.
        groups: dict[str, list[tuple[int, AtomicData, ModelSpec, bool]]] = defaultdict(
            list
        )
        for i, (data, model_id, spec, undo_flag) in enumerate(
            zip(data_list, model_id_list, spec_list, undo_flags)
        ):
            # Validate every request before running any group. Checking only
            # the first spec would let a later mismatched request use another
            # model's weights/precision settings when the route IDs agree.
            if not isinstance(spec, ModelSpec):
                raise TypeError(f"spec must be a ModelSpec, got {type(spec).__name__}")
            if spec.model_id != model_id:
                raise ValueError(
                    f"Batched ModelSpec identity mismatch: received {model_id!r}, "
                    f"derived {spec.model_id!r}."
                )
            groups[model_id].append((i, data, spec, undo_flag))

        results: list[dict | None] = [None] * num_requests

        for model_id, indexed_items in groups.items():
            group_spec = indexed_items[0][2]
            registered_model_id = self._register_spec(group_spec)
            if registered_model_id != model_id:
                raise ValueError(
                    f"Batched ModelSpec identity mismatch: received {model_id!r}, "
                    f"derived {registered_model_id!r}."
                )
            predict_unit = await self.get_model(model_id)  # LRU cache hit

            indices, group_data, _, group_flags = zip(*indexed_items)
            try:
                group_results = self._run_grouped_inference(
                    list(group_data), list(group_flags), predict_unit
                )
            finally:
                # The next get_model() may evict this model before allocating
                # its replacement. A loop-local owner would prevent that
                # eviction from releasing model RAM/VRAM until loading ended.
                predict_unit = None
            for orig_idx, pred in zip(indices, group_results, strict=True):
                results[orig_idx] = pred

        return results

    @serve.multiplexed(max_num_models_per_replica=MAX_NUM_MODELS_PER_REPLICA)
    async def get_model(self, model_id: str):
        """Load or retrieve the predict unit identified by a registered spec."""
        try:
            spec = self._specs[model_id]
        except KeyError as err:
            raise ModelSpecNotRegisteredError(
                f"No ModelSpec is registered for model_id={model_id!r} on this "
                "replica. Send the ModelSpec with the request before loading it."
            ) from err
        self._specs.move_to_end(model_id)

        loader_kwargs = {
            "inference_settings": spec.loader_settings(),
            "device": spec.resolve_device(),
        }
        overrides = spec.loader_overrides()
        if overrides:
            loader_kwargs["overrides"] = overrides

        # ``ModelSpec`` resolves ``source="auto"`` at construction time, so the
        # loader choice here must match the one already baked into ``model_id``
        # rather than being re-derived from this replica's filesystem.
        if spec.source == "path":
            from fairchem.core.units.mlip_unit import load_predict_unit

            predict_unit = load_predict_unit(spec.checkpoint, **loader_kwargs)
        else:
            from fairchem.core.calculate import pretrained_mlip

            predict_unit = pretrained_mlip.get_predict_unit(
                spec.checkpoint, **loader_kwargs
            )

        logging.info(
            f"MultiplexedBatchPredictServer loaded model_id={model_id!r} "
            f"spec={json.dumps(spec.canonical_dict(), sort_keys=True)}"
        )
        return predict_unit

    async def get_predict_unit_attribute(
        self, attribute_name: str, spec: ModelSpec
    ) -> Any:
        """Get an attribute after registering and loading the requested model."""
        model_id = self._register_spec(spec, pin=True)
        try:
            predict_unit = await self.get_model(model_id)
            return _to_cpu(getattr(predict_unit, attribute_name))
        finally:
            self._release_spec(model_id)

    async def validate_atoms_data(
        self, atoms_info: dict, task_name: str, spec: ModelSpec
    ) -> dict:
        """Run model-specific validation after registering the requested model."""
        from ase import Atoms

        model_id = self._register_spec(spec, pin=True)
        try:
            predict_unit = await self.get_model(model_id)
            stub = Atoms()
            stub.info = atoms_info
            predict_unit.validate_atoms_data(stub, task_name)
            return stub.info
        finally:
            self._release_spec(model_id)

    async def __call__(
        self,
        data: AtomicData,
        spec: ModelSpec,
        undo_element_references: bool = True,
    ) -> dict:
        """Register the request's spec and forward its identity into the batch."""
        model_id = self._register_spec(spec, pin=True)
        try:
            routed_model_id = serve.get_multiplexed_model_id()
            if routed_model_id != model_id:
                raise ValueError(
                    "Ray Serve multiplexed_model_id does not match the request's "
                    f"ModelSpec: routed={routed_model_id!r}, expected={model_id!r}."
                )
            return await self.predict(data, model_id, spec, undo_element_references)
        finally:
            self._release_spec(model_id)


if not ray_installed:
    BatchPredictServer = requires(
        ray_installed, message="Requires `ray[serve]` to be installed"
    )(BatchPredictServer)
    MultiplexedBatchPredictServer = requires(
        ray_installed, message="Requires `ray[serve]` to be installed"
    )(MultiplexedBatchPredictServer)


def _init_ray_and_serve(
    ray_actor_options: dict,
    num_replicas: int,
) -> None:
    """
    Ensure Ray and Ray Serve are initialised.
    """
    cpus_per_actor = ray_actor_options.get("num_cpus", min(cpu_count(), 8))
    ray_actor_options["num_cpus"] = cpus_per_actor

    requested_cpus = cpus_per_actor * num_replicas

    # Deployment locks are per app, but the Ray driver and Serve controller
    # are shared. Serialize their initialization across concurrent batchers.
    with _RAY_STARTUP_LOCK:
        if not ray.is_initialized():
            ray.init(
                log_to_driver=False,
                logging_config=ray.LoggingConfig(log_level="WARNING"),
                # Actors may reserve fractional CPUs, but a local Ray
                # node's total capacity must be an integer.
                num_cpus=math.ceil(requested_cpus),
            )
            logging.info("Ray initialized")

        # Always enforce proxy_location, even if Serve was started earlier.
        # Batch clients use Python handles and don't need port 8000.
        serve.start(
            proxy_location="Disabled",
            logging_config=serve.schema.LoggingConfig(log_level="WARNING"),
        )
        logging.info("Ray Serve started (proxy_location=Disabled)")

    # If the deployment's CPU request exceeds what's currently available,
    # replicas will queue until capacity frees up. Warn (don't raise)
    # because multi-node Ray clusters can auto-grow as workers join, and
    # autoscaling deployments only need capacity for ``min_replicas`` at
    # startup. ``available_resources()`` already accounts for CPUs used by
    # the Serve controller/proxy and other live actors, so no manual
    # overhead adjustment is needed.
    available_cpus = ray.available_resources().get("CPU", 0)
    if requested_cpus > available_cpus:
        logging.warning(
            f"Ray Serve deployment requests {cpus_per_actor} CPU(s) x "
            f"{num_replicas} replica(s) = {requested_cpus} CPU(s), but only "
            f"{available_cpus:g} CPU(s) are currently available on the Ray "
            "cluster. Replicas will queue until workers join or autoscaling "
            "adds capacity. If the cluster is fixed-size and small, reduce "
            "ray_actor_options['num_cpus'] / num_replicas."
        )


def _effective_replicas(deployment_config: dict) -> int:
    """
    Best-effort estimate of the number of replicas that need to be
    schedulable at startup, for CPU-sizing warnings.

    For autoscaling configs, returns ``min_replicas`` (autoscaling will
    grow to ``max_replicas`` later if capacity becomes available).
    Otherwise returns ``num_replicas`` if it is an int, else ``1``.
    """
    ac = deployment_config.get("autoscaling_config") or {}
    if ac:
        for key in ("min_replicas", "max_replicas"):
            value = ac.get(key) if isinstance(ac, Mapping) else getattr(ac, key, None)
            if value is not None:
                try:
                    return max(1, int(value))
                except (TypeError, ValueError, OverflowError):
                    pass
    nr = deployment_config.get("num_replicas")
    if isinstance(nr, int):
        return max(1, nr)
    return 1


def _prepare_deployment_config(
    deployment_config: DeploymentConfig | dict | None,
    default_num_gpus: float,
    default_basis: str,
) -> DeploymentConfig:
    """
    Normalize ``deployment_config`` and settle the replica's GPU allocation.

    Args:
        deployment_config: Caller-supplied config, or ``None``.
        default_num_gpus: GPUs per replica to use when the caller did not pin
            ``ray_actor_options["num_gpus"]``.
        default_basis: Human-readable description of where ``default_num_gpus``
            came from, used in the log line so an unexpected allocation is
            traceable rather than silent.

    Returns:
        A :class:`DeploymentConfig` with ``ray_actor_options`` populated.
    """
    if not isinstance(deployment_config, DeploymentConfig):
        deployment_config = DeploymentConfig(**(deployment_config or {}))
    actor_opts = dict(deployment_config.ray_actor_options or {})
    if "num_gpus" not in actor_opts:
        actor_opts["num_gpus"] = default_num_gpus
        logging.info(
            f"Replicas will request num_gpus={default_num_gpus} "
            f"({default_basis}). Pass num_gpus or set "
            "ray_actor_options['num_gpus'] to override."
        )
    for key in ("num_cpus", "num_gpus"):
        if key not in actor_opts:
            continue
        value = actor_opts[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or value < 0
            or not math.isfinite(value)
        ):
            raise ValueError(
                f"ray_actor_options[{key!r}] must be a finite nonnegative number"
            )
    return replace(deployment_config, ray_actor_options=actor_opts)


def _check_predict_unit_device(predict_unit: MLIPPredictUnit, num_gpus: float) -> None:
    """
    Reject a predict unit pinned to a CUDA ordinal the replica will not have.

    Ray remaps ``CUDA_VISIBLE_DEVICES`` per replica, so a replica's ordinals
    always start at ``cuda:0`` regardless of which physical GPUs it was given:
    with the usual ``num_gpus=1`` it sees *only* ``cuda:0``, and with
    ``num_gpus=n`` it sees ``cuda:0`` through ``cuda:n-1``.

    The driver, on the other hand, sees every GPU on its node, so a predict
    unit built here can legitimately sit on ``cuda:1``. Serializing that unit
    into a ``num_gpus=1`` replica fails on deserialization with an opaque
    "invalid device ordinal", so fail here with an actionable message instead.

    Args:
        predict_unit: The unit about to be placed in the object store.
        num_gpus: GPUs granted to each replica. Ray exposes one visible device
            for each whole or partial GPU allocation.

    Raises:
        ValueError: If the unit is pinned to a CUDA ordinal at or beyond the
            number of GPUs the replica will be able to see.
    """
    device = torch.device(predict_unit.device)
    if device.type == "xpu":
        raise ValueError(
            "XPU model serving through Ray is not supported by this "
            "implementation: device allocation and isolation are CUDA-specific. "
            "Use a local MLIPPredictUnit or FAIRChemCalculator instead."
        )
    if device.type != "cuda":
        return

    if num_gpus <= 0:
        raise ValueError(
            f"predict_unit is on {predict_unit.device!r}, but each replica is "
            f"granted num_gpus={num_gpus} and will not see a CUDA device. Grant "
            "the replica a GPU or load the predict unit on 'cpu' before serving it."
        )

    # Each whole or partial allocation can contribute a visible device. For
    # example, 0.5 exposes one shared device and 1.5 can expose two devices.
    visible = math.ceil(num_gpus)
    ordinal = device.index or 0
    if ordinal >= visible:
        raise ValueError(
            f"predict_unit is on {predict_unit.device!r}, but each replica is "
            f"granted num_gpus={num_gpus} and Ray remaps CUDA_VISIBLE_DEVICES so "
            f"the replica only sees ordinals 0..{visible - 1}. Deserializing "
            "the unit there would fail with 'invalid device ordinal'. Load the "
            "predict unit on 'cuda:0' (or 'cpu') before serving it, or raise "
            "num_gpus."
        )


def _infer_num_gpus_per_replica() -> tuple[float, str]:
    """
    Pick a default ``num_gpus`` per replica when there is no local model.

    The multiplexed server loads models lazily inside the replicas, so unlike
    the single-model server there is no ``predict_unit.device`` to read. The
    reliable source of truth is the Ray cluster the replicas will actually be
    scheduled on, so use its GPU capacity whenever Ray is already connected.
    Only when Ray has not been initialised yet -- i.e. the cluster is about to
    be spun up locally -- does this fall back to the driver's own CUDA
    visibility.

    Returns:
        A ``(num_gpus, basis)`` pair, where ``basis`` describes where the value
        came from so an unexpected allocation is traceable in the logs.
    """
    if ray.is_initialized():
        cluster_gpus = ray.cluster_resources().get("GPU", 0)
        return (
            1 if cluster_gpus > 0 else 0,
            f"inferred from the Ray cluster's GPU capacity ({cluster_gpus:g})",
        )
    return (
        1 if torch.cuda.is_available() else 0,
        "guessed from the driver's CUDA visibility (Ray is not connected yet)",
    )


@dataclass
class _DeployedApp:
    """
    State needed to redeploy an app in place.

    Retained so :func:`update_batch_config` can push a new ``user_config``
    while holding every other deployment option byte-identical, which is what
    makes Ray Serve treat the redeploy as a lightweight update (``reconfigure``
    on the existing replicas) rather than a rolling restart.
    """

    deployment: Any
    options_kwargs: dict[str, Any]
    bind_args: tuple
    bind_kwargs: dict[str, Any]
    route_prefix: str
    batch_config: BatchConfig
    owner: object = field(default_factory=object)


# Process-local: only the process that deployed an app can redeploy it, since
# redeploying requires the bound arguments (e.g. the predict unit ObjectRef).
_DEPLOYED_APPS: dict[str, _DeployedApp] = {}


_DEPLOYMENT_LOCKS = WeakValueDictionary()
_REGISTRY_LOCK = Lock()


def _deployment_lock(name):
    # Waiters keep a strong reference until they exit their critical section.
    # Unrelated deployments proceed independently, including slow serve.run calls.
    with _REGISTRY_LOCK:
        lock = _DEPLOYMENT_LOCKS.get(name)
        if lock is None:
            lock = RLock()
            _DEPLOYMENT_LOCKS[name] = lock
        return lock


@contextmanager
def _owned_deployment(name, owner):
    with _deployment_lock(name):
        record = _DEPLOYED_APPS.get(name)
        if owner is not None and (record is None or record.owner is not owner):
            raise RuntimeError(f"The client no longer owns deployment {name!r}")
        yield


@requires(ray_installed, message="Requires `ray[serve]` to be installed")
def delete_batch_predict_server(deployment_name: str, *, owner=None) -> None:
    """Delete a Serve app and release its local model reference after success."""
    with _deployment_lock(deployment_name):
        record = _DEPLOYED_APPS.get(deployment_name)
        if owner is not None and (record is None or record.owner is not owner):
            # A client for a superseded generation no longer owns this name.
            return
        if not ray.is_initialized():
            raise RuntimeError("Reconnect to Ray before deleting the deployment")
        serve.delete(deployment_name)
        _DEPLOYED_APPS.pop(deployment_name, None)


def _deploy_app(
    deployment: Any,
    options_kwargs: dict[str, Any],
    bind_args: tuple,
    bind_kwargs: dict[str, Any],
    batch_config: BatchConfig,
    deployment_name: str,
    route_prefix: str,
    owner=None,
) -> serve.handle.DeploymentHandle:
    """
    Deploy (or redeploy) an app with batching pushed through ``user_config``.

    Batch settings are sent as ``user_config`` in addition to the constructor
    kwargs so that Ray Serve applies them to every replica via ``reconfigure``,
    including replicas that autoscaling adds later.
    """
    with _deployment_lock(deployment_name):
        batch_config = replace(batch_config)
        merged_options = {
            **options_kwargs,
            "user_config": {
                **(options_kwargs.get("user_config") or {}),
                **batch_config.to_user_config(),
            },
        }
        app = deployment.options(**merged_options).bind(*bind_args, **bind_kwargs)
        # ``serve.run`` blocks until the app reaches RUNNING, so a failed update
        # raises here instead of being silently dropped.
        handle = serve.run(app, name=deployment_name, route_prefix=route_prefix)
        _DEPLOYED_APPS[deployment_name] = _DeployedApp(
            deployment=deployment,
            options_kwargs=options_kwargs,
            bind_args=bind_args,
            bind_kwargs=bind_kwargs,
            route_prefix=route_prefix,
            batch_config=batch_config,
            owner=object() if owner is None else owner,
        )
        return handle


@requires(ray_installed, message="Requires `ray[serve]` to be installed")
def update_batch_config(
    deployment_name: str,
    batch_config: BatchConfig | dict,
) -> BatchConfig:
    """
    Broadcast new batching parameters to every replica of a deployment.

    A ``DeploymentHandle`` method call reaches exactly one replica, so calling
    ``configure_batching.remote(...)`` leaves every other replica on its old
    settings. This pushes the new values through ``user_config`` instead, which
    Ray Serve applies fleet-wide via ``reconfigure``. Because only
    ``user_config`` changes, replicas are reconfigured in place rather than
    restarted, so no model is reloaded.

    Args:
        deployment_name: Name passed to the original ``setup_*`` call.
        batch_config: New :class:`BatchConfig` (or equivalent dict).

    Returns:
        The applied :class:`BatchConfig`.

    Raises:
        KeyError: If ``deployment_name`` was not deployed from this process.
    """
    if not isinstance(batch_config, BatchConfig):
        batch_config = BatchConfig(**(batch_config or {}))

    with _deployment_lock(deployment_name):
        record = _DEPLOYED_APPS.get(deployment_name)
        if record is None:
            raise KeyError(
                f"No deployment named {deployment_name!r} was created by this "
                "process, so its batching config cannot be updated. Batch config "
                "updates must be issued from the process that called "
                "setup_batch_predict_server / setup_multiplexed_batch_predict_server."
            )

        _deploy_app(
            deployment=record.deployment,
            options_kwargs=record.options_kwargs,
            bind_args=record.bind_args,
            bind_kwargs=record.bind_kwargs,
            batch_config=batch_config,
            deployment_name=deployment_name,
            route_prefix=record.route_prefix,
            owner=record.owner,
        )
        logging.info(
            f"Broadcast batch config to all replicas of {deployment_name!r}: "
            f"{batch_config}"
        )
        return batch_config


@requires(ray_installed, message="Requires `ray[serve]` to be installed")
def update_served_predict_unit(
    deployment_name: str,
    predict_unit: MLIPPredictUnit,
) -> None:
    """
    Replace the model served by every replica of a single-model deployment.

    Unlike ``update_predict_unit`` invoked through a handle -- which mutates
    one replica and leaves the others, plus any replica autoscaling adds later,
    serving the old checkpoint -- this rebinds the deployment so Ray Serve rolls
    the new checkpoint out to the whole fleet.

    Args:
        deployment_name: Name passed to the original ``setup_*`` call.
        predict_unit: The replacement predict unit.

    Raises:
        KeyError: If ``deployment_name`` was not deployed from this process.
    """
    with _deployment_lock(deployment_name):
        record = _DEPLOYED_APPS.get(deployment_name)
        if record is None:
            raise KeyError(
                f"No deployment named {deployment_name!r} was created by this "
                "process, so its checkpoint cannot be updated."
            )

        if not record.bind_args:
            raise ValueError(
                "Cannot replace a single predict unit in a multiplexed deployment. "
                "Register a ModelSpec for the replacement model."
            )

        _check_predict_unit_device(
            predict_unit,
            record.options_kwargs.get("ray_actor_options", {}).get("num_gpus", 0),
        )
        predict_unit_ref = ray.put(predict_unit)
        _deploy_app(
            deployment=record.deployment,
            options_kwargs=record.options_kwargs,
            # The predict unit ref is the first bound positional argument.
            bind_args=(predict_unit_ref, *record.bind_args[1:]),
            bind_kwargs=record.bind_kwargs,
            batch_config=record.batch_config,
            deployment_name=deployment_name,
            route_prefix=record.route_prefix,
            owner=record.owner,
        )
        logging.info(
            f"Rolled new predict unit out to all replicas of {deployment_name!r}"
        )


@requires(ray_installed, message="Requires `ray[serve]` to be installed")
def setup_batch_predict_server(
    predict_unit: MLIPPredictUnit,
    deployment_config: DeploymentConfig | dict | None = None,
    batch_config: BatchConfig | dict | None = None,
    deployment_name: str = "predict-server",
    route_prefix: str = "/predict",
    num_gpus: float | None = None,
    *,
    _owner=None,
) -> serve.handle.DeploymentHandle:
    """
    Deploy a ``BatchPredictServer`` that serves a single pre-loaded model.

    Args:
        predict_unit: An MLIPPredictUnit instance to use for inference.
        deployment_config: :class:`DeploymentConfig` (or equivalent dict) of
            kwargs forwarded to ``BatchPredictServer.options(...)``. Any field
            on :class:`DeploymentConfig` is valid (e.g. ``num_replicas``,
            ``autoscaling_config``, ``ray_actor_options``,
            ``max_ongoing_requests``, ``graceful_shutdown_timeout_s``,
            ``logging_config``).
        batch_config: :class:`BatchConfig` (or equivalent dict) of kwargs
            forwarded into ``BatchPredictServer.__init__`` via
            ``.bind(**batch_config)``. Accepts ``max_batch_size``,
            ``batch_wait_timeout_s``, and ``split_oom_batch``.
        deployment_name: Name for the Ray Serve deployment.
        route_prefix: HTTP route prefix for the deployment.
        num_gpus: GPUs to request per replica. Defaults to ``1`` when
            ``predict_unit`` is on CUDA and ``0`` otherwise. An explicit value
            in ``deployment_config["ray_actor_options"]["num_gpus"]`` wins over
            this argument.

    Returns:
        Ray Serve deployment handle.
    """
    if num_gpus is None:
        # Safe to infer here: the predict unit is a local object whose device is
        # ground truth for this deployment, unlike a driver-side CUDA probe.
        num_gpus = 1 if torch.device(predict_unit.device).type == "cuda" else 0
        basis = f"inferred from predict_unit.device={predict_unit.device!r}"
    else:
        basis = "explicit num_gpus argument"

    dc = _prepare_deployment_config(deployment_config, num_gpus, basis)
    if not isinstance(batch_config, BatchConfig):
        batch_config = BatchConfig(**(batch_config or {}))

    dc_kwargs = dc.to_options_kwargs()
    _check_predict_unit_device(predict_unit, dc_kwargs["ray_actor_options"]["num_gpus"])
    _init_ray_and_serve(dc_kwargs["ray_actor_options"], _effective_replicas(dc_kwargs))

    predict_unit_ref = ray.put(predict_unit)
    logging.info("Predict unit stored in Ray object store")

    handle = _deploy_app(
        deployment=BatchPredictServer,
        options_kwargs=dc_kwargs,
        bind_args=(predict_unit_ref,),
        bind_kwargs=batch_config.to_init_kwargs(),
        batch_config=batch_config,
        deployment_name=deployment_name,
        route_prefix=route_prefix,
        owner=_owner,
    )
    logging.info(f"BatchPredictServer deployed: name={deployment_name}")
    return handle


@requires(ray_installed, message="Requires `ray[serve]` to be installed")
def setup_multiplexed_batch_predict_server(
    deployment_config: DeploymentConfig | dict | None = None,
    batch_config: BatchConfig | dict | None = None,
    deployment_name: str = "multiplexed-predict-server",
    route_prefix: str = "/multiplex-predict",
    num_gpus: float | None = None,
) -> serve.handle.DeploymentHandle:
    """
    Deploy a ``MultiplexedBatchPredictServer`` that loads models on demand.

    Models are loaded lazily when a request arrives with a
    ``multiplexed_model_id`` set on the handle.

    Args:
        deployment_config: :class:`DeploymentConfig` (or equivalent dict)
            forwarded to ``MultiplexedBatchPredictServer.options(...)``.
        batch_config: :class:`BatchConfig` (or equivalent dict) forwarded
            into ``MultiplexedBatchPredictServer.__init__`` via
            ``.bind(**batch_config)``.
        deployment_name: Name for the Ray Serve deployment.
        route_prefix: HTTP route prefix for the deployment.
        num_gpus: GPUs to request per replica. When ``None``, this is inferred
            from the GPU capacity of the Ray cluster the replicas will run on
            (or, if Ray is not connected yet, from the driver's own CUDA
            visibility). Pass it explicitly to pin a value, to request more
            than one GPU per replica, or when connecting to a cluster whose
            GPU workers have not joined yet. An explicit value in
            ``deployment_config["ray_actor_options"]["num_gpus"]`` wins over
            this argument.

    Returns:
        Ray Serve deployment handle.
    """
    if not isinstance(deployment_config, DeploymentConfig):
        deployment_config = DeploymentConfig(**(deployment_config or {}))
    actor_opts = deployment_config.ray_actor_options or {}

    if num_gpus is None and "num_gpus" in actor_opts:
        num_gpus = actor_opts["num_gpus"]
        basis = "explicit ray_actor_options['num_gpus']"
    elif num_gpus is None:
        num_gpus, basis = _infer_num_gpus_per_replica()
        if num_gpus == 0:
            # Warn loudly rather than silently loading every model on CPU.
            logging.warning(
                f"No num_gpus was given and no GPU was found ({basis}), so "
                "replicas will be scheduled with num_gpus=0 and every model will "
                "load on CPU. Pass num_gpus=1 explicitly if the cluster does have "
                "GPUs (for example when its GPU workers have not joined yet)."
            )
    else:
        basis = "explicit num_gpus argument"

    dc = _prepare_deployment_config(deployment_config, num_gpus, basis)
    if not isinstance(batch_config, BatchConfig):
        batch_config = BatchConfig(**(batch_config or {}))

    dc_kwargs = dc.to_options_kwargs()
    _init_ray_and_serve(dc_kwargs["ray_actor_options"], _effective_replicas(dc_kwargs))

    handle = _deploy_app(
        deployment=MultiplexedBatchPredictServer,
        options_kwargs=dc_kwargs,
        bind_args=(),
        bind_kwargs=batch_config.to_init_kwargs(),
        batch_config=batch_config,
        deployment_name=deployment_name,
        route_prefix=route_prefix,
    )
    logging.info(f"MultiplexedBatchPredictServer deployed: name={deployment_name}")
    return handle


@dataclass
class AutobatchConfig:
    """
    Configuration for probing-based autobatching.

    Attributes:
        min_batch_size: Minimum batch size (in atoms) to start probing from.
        max_batch_size_cap: Maximum batch size cap to avoid excessive probing.
        probe_steps: Number of probe steps to run at each batch size.
        backoff_factor: Factor to reduce batch size by after OOM (e.g., 0.8 = 80%).
        timeout_floor_s: Minimum batch wait timeout in seconds.
        timeout_ceil_s: Maximum batch wait timeout in seconds.
        timeout_latency_multiplier: Multiplier applied to the median single-request
            latency to compute the batch wait timeout.
        warmup_steps: Number of warmup inference steps before probing.
    """

    min_batch_size: int = 128
    max_batch_size_cap: int = 16384
    probe_steps: int = 3
    backoff_factor: float = 0.8
    timeout_floor_s: float = 0.01
    timeout_ceil_s: float = 1.0
    timeout_latency_multiplier: float = 2.0
    warmup_steps: int = 2

    def __post_init__(self):
        for name in (
            "min_batch_size",
            "max_batch_size_cap",
            "probe_steps",
            "warmup_steps",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < (0 if name == "warmup_steps" else 1)
            ):
                raise ValueError(f"Invalid autobatch {name}: {value!r}")
        if self.max_batch_size_cap < self.min_batch_size:
            raise ValueError("max_batch_size_cap must be at least min_batch_size")
        if not 0 < self.backoff_factor <= 1:
            raise ValueError("backoff_factor must be in (0, 1]")
        if not (0 <= self.timeout_floor_s <= self.timeout_ceil_s < math.inf):
            raise ValueError("Invalid autobatch timeout bounds")
        if not (0 <= self.timeout_latency_multiplier < math.inf):
            raise ValueError("Invalid timeout_latency_multiplier")


@dataclass
class AutobatchResult:
    """
    Result from autobatch probing.

    Attributes:
        max_batch_size: Optimal maximum batch size in atoms.
        batch_wait_timeout_s: Optimal batch wait timeout in seconds.
        median_latency_s: Median single-request inference latency observed during
            probing (the basis for ``batch_wait_timeout_s``), or None for CPU defaults.
        probe_timestamp: Unix timestamp when probing was performed.
    """

    max_batch_size: int
    batch_wait_timeout_s: float
    median_latency_s: float | None
    probe_timestamp: float = field(default_factory=time.time)


def _expand_probe_data(
    data_list: list[AtomicData], target_num_atoms: int
) -> list[AtomicData]:
    """
    Expand probe data by repeating items to reach target atom count.

    Args:
        data_list: List of AtomicData objects to use as base data.
        target_num_atoms: Target total number of atoms for the batch.

    Returns:
        List of AtomicData objects with total atoms >= target_num_atoms.
    """
    if not data_list:
        raise ValueError("data_list cannot be empty")

    base_num_atoms = sum(data.num_nodes for data in data_list)
    if base_num_atoms == 0:
        raise ValueError("probe data must contain atoms")

    if base_num_atoms >= target_num_atoms:
        return data_list

    num_repeats = (target_num_atoms + base_num_atoms - 1) // base_num_atoms
    return data_list * num_repeats


@requires(ray_installed, message="Requires `ray[serve]` to be installed")
def probe_optimal_batch_size(
    predict_unit: MLIPPredictUnit,
    probe_data: list[AtomicData],
    config: AutobatchConfig | None = None,
) -> AutobatchResult:
    """
    Probe for optimal batch size and timeout using runtime GPU memory behavior.

    This function performs a binary search-like probing to find the maximum
    batch size that doesn't cause OOM errors, then derives an appropriate
    batch wait timeout from the measured single-request latency.

    Args:
        predict_unit: The MLIPPredictUnit to probe with.
        probe_data: List of AtomicData objects to use for probing. If the total
            number of atoms is less than the target batch size being probed,
            the data will be repeated to reach the target size.
        config: Autobatch configuration. Uses defaults if None.

    Returns:
        AutobatchResult with optimal parameters.
    """
    if config is None:
        config = AutobatchConfig()

    if not probe_data:
        raise ValueError("probe_data cannot be empty")

    device = torch.device(predict_unit.device)
    if device.type == "xpu":
        raise ValueError(
            "Automatic batch-size probing is implemented only for CUDA GPUs. "
            "XPU performance must be measured with explicit synchronized timings; "
            "the CPU defaults are not XPU measurements."
        )
    if device.type == "cpu":
        logging.info("Autobatch probing skipped for CPU device, using defaults")
        return AutobatchResult(
            max_batch_size=config.min_batch_size,
            batch_wait_timeout_s=config.timeout_ceil_s,
            median_latency_s=None,
        )
    if device.type != "cuda":
        raise ValueError(f"Unsupported device for autobatching: {device}")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    # Some allocator operations (empty_cache) act on the current ordinal.
    with torch.cuda.device(device):
        free_mem, total_mem = torch.cuda.mem_get_info(device)
        free_mem += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(
            device
        )
        logging.info(
            "GPU %s: %.2fGB free / %.2fGB total",
            device,
            free_mem / 1e9,
            total_mem / 1e9,
        )

        def measure(items):
            # Keep batch and model temporaries inside this frame so an OOM
            # unwinds them before the allocator is cleared or the next trial starts.
            batch = atomicdata_list_to_batch(items)
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            predict_unit.predict(batch, undo_element_references=False)
            torch.cuda.synchronize(device)
            return time.perf_counter() - start

        def trial(items):
            try:
                return measure(items)
            except torch.OutOfMemoryError:
                pass
            torch.cuda.empty_cache()
            return None

        for _ in range(config.warmup_steps):
            trial(probe_data)
        latencies = [
            elapsed
            for _ in range(config.probe_steps)
            if (elapsed := trial(probe_data)) is not None
        ]
        if not latencies:
            raise torch.OutOfMemoryError(
                f"No single-request probe succeeded on {device}"
            )

        low, high = config.min_batch_size, config.max_batch_size_cap
        best_batch_size = None
        while low <= high:
            mid = (low + high) // 2
            expanded = _expand_probe_data(probe_data, mid)
            if all(trial(expanded) is not None for _ in range(config.probe_steps)):
                best_batch_size = mid
                low = mid + 1
            else:
                high = mid - 1
        if best_batch_size is None:
            raise torch.OutOfMemoryError(
                f"No batch within the configured probe range fit on {device}"
            )

    latency = median(latencies)
    return AutobatchResult(
        max_batch_size=max(
            config.min_batch_size, int(best_batch_size * config.backoff_factor)
        ),
        batch_wait_timeout_s=max(
            config.timeout_floor_s,
            min(config.timeout_ceil_s, latency * config.timeout_latency_multiplier),
        ),
        median_latency_s=latency,
    )
