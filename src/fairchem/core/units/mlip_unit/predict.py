"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import copy
import dataclasses
import enum
import gc
import logging
import math
import os
import pickle
import random
import sys
import threading
import weakref
from collections import defaultdict
from collections.abc import Collection, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import cached_property, wraps
from importlib.util import find_spec
from typing import TYPE_CHECKING, ClassVar, Protocol

import hydra
import numpy as np
import torch
import torch.distributed as dist
from monty.dev import requires
from torch.distributed.elastic.utils.distributed import get_free_port
from torchtnt.framework import PredictUnit, State

from fairchem.core.common import gp_utils
from fairchem.core.common._exception_frames import clear_exception_tracebacks
from fairchem.core.common._model_state import MODEL_STATE_LOCK
from fairchem.core.common.distutils import (
    CURRENT_DEVICE_TYPE_STR,
    assign_device_for_local_rank,
    get_device_for_local_rank,
    parse_device,
    resolve_cuda_device,
    resolve_xpu_device,
    setup_env_local_multi_gpu,
)
from fairchem.core.common.utils import get_commit_hash_for_repo
from fairchem.core.datasets.atomic_data import (
    AtomicData,
    _clone_tensor_tree,
    warn_if_upcasting,
)
from fairchem.core.models.uma.compat import get_uma_version
from fairchem.core.models.uma.nn.execution_backends import (
    ExecutionMode,
    maybe_update_settings_backend,
)
from fairchem.core.units.mlip_unit import InferenceSettings
from fairchem.core.units.mlip_unit.api.inference import (
    NITRO_CHECKPOINT,
    NITRO_MODEL_ID,
    MergeMoleConsistencyError,
    UMANitroNotSupportedError,
    describe_inference_settings,
)
from fairchem.core.units.mlip_unit.api.model_spec import ModelSpec
from fairchem.core.units.mlip_unit.inference_runtime import (
    ModelStreamGuard,
    PreparedModelCache,
    _preflight_fp64,
    configure_numeric_runtime,
    model_tensor_signature,
    mole_composition_key,
    probe_fp64_support,
    validate_xpu_policy,
)
from fairchem.core.units.mlip_unit.mlip_unit import OutputSpec, Task
from fairchem.core.units.mlip_unit.series_b_runtime import (
    prepare_series_b,
    validate_series_b,
)
from fairchem.core.units.mlip_unit.single_atom_patch import (
    single_atom_prediction_from_lookup,
)
from fairchem.core.units.mlip_unit.utils import (
    get_backbone_class_from_checkpoint,
    load_inference_checkpoint,
    load_inference_model,
    tf32_context_manager,
)

if TYPE_CHECKING:
    from ase import Atoms
    from ray.serve.handle import DeploymentHandle

    from fairchem.core.common.gp_utils import GraphParallelConfig
    from fairchem.core.units.mlip_unit.api.inference import MLIPInferenceCheckpoint


ray_installed = find_spec("ray") is not None

_AUXILIARY_LEVELS = {
    "forces": "atom",
    "stress": "system",
    "hessian": "system",
    "hessian_vector_product": "atom",
    "embeddings": "atom",
}
_NITRO_PROPERTIES = frozenset({"energy", "forces", "stress"})

_PREDICTOR_STATES = weakref.WeakKeyDictionary()
_PREDICTOR_STATE_LOCK = threading.RLock()


def _predictor_state(predictor):
    with _PREDICTOR_STATE_LOCK:
        return _PREDICTOR_STATES.setdefault(predictor, [threading.RLock(), None])


def _validation_info_snapshot(value, active=None):
    """
    Snapshot small immutable metadata; mutable arrays require fresh validation.
    """
    if value is None or isinstance(value, (str, bytes, bool, int, float, np.generic)):
        if isinstance(value, np.generic):
            scalar = value.item()
            return (
                (type(value), scalar)
                if scalar is None
                or type(scalar) in (str, bytes, bool, int, float, complex)
                else None
            )
        return (type(value), value)
    if isinstance(value, (list, tuple, dict)):
        active = set() if active is None else active
        if id(value) in active:
            return None
        active.add(id(value))
        try:
            if isinstance(value, dict):
                children = [
                    (
                        _validation_info_snapshot(key, active),
                        _validation_info_snapshot(item, active),
                    )
                    for key, item in value.items()
                ]
                return (
                    None
                    if any(key is None or item is None for key, item in children)
                    else (dict, tuple(children))
                )
            children = [_validation_info_snapshot(item, active) for item in value]
            return (
                None
                if any(item is None for item in children)
                else (type(value), tuple(children))
            )
        finally:
            active.remove(id(value))
    return None


def _isolated_model_initialization(initialize):
    @wraps(initialize)
    def isolated(*args, **kwargs):
        # Checkpoints and their newly created parameters are initialized on CPU.
        # Do not seed an accelerator here: manual_seed() would enqueue lazy
        # seed changes even on devices this predictor never uses.
        with (
            MODEL_STATE_LOCK,
            torch.inference_mode(False),
            torch.random.fork_rng(devices=[]),
            torch.device("cpu"),
        ):
            python_state, numpy_state = random.getstate(), np.random.get_state()
            prior_device = os.environ.get(CURRENT_DEVICE_TYPE_STR)
            try:
                return initialize(*args, **kwargs)
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)
                if prior_device is None:
                    os.environ.pop(CURRENT_DEVICE_TYPE_STR, None)
                else:
                    os.environ[CURRENT_DEVICE_TYPE_STR] = prior_device

    return isolated


def _model_reload_scope(load):
    @wraps(load)
    def reload(*args, **kwargs):
        # Reloads can run while holding a predictor lock. Waiting for a training
        # callback that itself calls that predictor would invert the lock order.
        if not MODEL_STATE_LOCK.acquire(blocking=False):
            raise RuntimeError(
                "Predictor loading conflicts with model construction or distillation "
                "in another thread; retry after that operation completes"
            )
        try:
            with torch.inference_mode(False), torch.device("cpu"):
                return load(*args, **kwargs)
        finally:
            MODEL_STATE_LOCK.release()

    return reload


@contextmanager
def _serialized_prediction(predictor):
    """
    Serialize mutable predictor state through postprocessing and GPU submission.

    Locks/events live outside predictor objects so copying or pickling a model
    does not copy a lock or an event associated with another model's execution.
    """
    if not isinstance(predictor, MLIPPredictUnit):
        yield
        return
    state = _predictor_state(predictor)
    with state[0]:
        device = torch.device(predictor.device)
        accelerator = getattr(torch, device.type, None)
        stream = None
        if device.type in {"cuda", "xpu"} and accelerator.is_available():
            stream = accelerator.current_stream(device)
            if state[1] is not None:
                if isinstance(state[1], str):
                    raise RuntimeError(
                        f"Previous prediction's GPU completion could not be established; construct a new predictor ({state[1]})"
                    )
                stream.wait_event(state[1])
        try:
            yield
        finally:
            # A failed call may have enqueued work before raising. Subsequent
            # calls still must not overwrite buffers used by that submission.
            if stream is not None:
                failed = sys.exc_info()[0] is not None
                try:
                    event = accelerator.Event()
                    event.record(stream)
                    state[1] = event
                except Exception as error:
                    state[1] = f"{type(error).__name__}: {error}"
                    if not failed:
                        raise
                    logging.warning(
                        "Unable to record failed prediction's completion: %s", error
                    )


def collate_predictions(predict_fn):
    @wraps(predict_fn)
    def collated_predict(
        predict_unit, data: AtomicData, undo_element_references: bool = True, **kwargs
    ):
        with _serialized_prediction(predict_unit):
            return _collated_predict(
                predict_unit, data, undo_element_references, **kwargs
            )

    def _collated_predict(
        predict_unit, data: AtomicData, undo_element_references: bool = True, **kwargs
    ):
        # Get the full prediction dictionary from the original predict method
        preds = predict_fn(predict_unit, data, undo_element_references, **kwargs)
        collated_preds = defaultdict(list)
        batch_by_device = {}
        # A homogeneous batch with grouped atom rows already has precisely the
        # public output order. Keep the original gather path for interleaved
        # atoms and for heads with multiple tasks providing the same property.
        whole_batch = False
        if len(data.dataset) > 1 and len(set(data.dataset)) == 1:
            tasks = predict_unit.dataset_to_tasks.get(data.dataset[0], ())
            properties = [task.property for task in tasks]
            indices = data.batch
            whole_batch = len(properties) == len(set(properties)) and bool(
                (indices[1:] >= indices[:-1]).all()
                & (indices >= 0).all()
                & (indices < len(data.dataset)).all()
            )
        datasets = data.dataset[:1] if whole_batch else data.dataset
        provided = [set() for _ in datasets]

        def validate_output(name, value, level):
            if not torch.is_tensor(value) or value.ndim == 0:
                raise ValueError(
                    f"Prediction {name!r} must be a tensor with a {level} dimension"
                )
            expected = len(data.dataset) if level == "system" else data.batch.numel()
            if value.shape[0] != expected:
                raise ValueError(
                    f"Prediction {name!r} has {value.shape[0]} {level} rows; expected {expected}"
                )

        for i, dataset in enumerate(datasets):
            if dataset not in predict_unit.dataset_to_tasks:
                raise ValueError(
                    f"Unknown prediction dataset {dataset!r} at system {i}"
                )
            for task in predict_unit.dataset_to_tasks[dataset]:
                if task.name not in preds:
                    continue
                prediction = preds[task.name]
                validate_output(task.name, prediction, task.level)
                provided[i].add(task.property)
                if whole_batch and task.level in {"atom", "system"}:
                    collated_preds[task.property].append(prediction)
                elif task.level == "system":
                    collated_preds[task.property].append(prediction[i].unsqueeze(0))
                elif task.level == "atom":
                    if len(data.dataset) == 1:
                        # A valid single-system batch already has the required
                        # atom order. Boolean indexing would copy it and can
                        # require a device synchronization for the output size.
                        collated_preds[task.property].append(prediction)
                    else:
                        # Prediction no longer moves the caller's batch in place.
                        # Share one index transfer across properties on a device.
                        if prediction.device not in batch_by_device:
                            batch_by_device[prediction.device] = data.batch.to(
                                prediction.device
                            )
                        batch = batch_by_device[prediction.device]
                        collated_preds[task.property].append(prediction[batch == i])
                else:
                    raise RuntimeError(
                        f"Unrecognized task level={task.level} found in data batch at position {i}"
                    )

            # Requested derivatives/embeddings need not be learned checkpoint
            # tasks. Their energy task supplies the head prefix and dataset.
            task_properties = {
                task.property for task in predict_unit.dataset_to_tasks[dataset]
            }
            for task in predict_unit.dataset_to_tasks[dataset]:
                if task.property != "energy":
                    continue
                for prop, level in _AUXILIARY_LEVELS.items():
                    name = task.name.removesuffix("energy") + prop
                    if prop in task_properties or name not in preds:
                        continue
                    value = preds[name]
                    validate_output(name, value, level)
                    provided[i].add(prop)
                    if level == "system" and not whole_batch:
                        value = value[i].unsqueeze(0)
                    elif level == "atom" and len(datasets) > 1:
                        if value.device not in batch_by_device:
                            batch_by_device[value.device] = data.batch.to(value.device)
                        value = value[batch_by_device[value.device] == i]
                    collated_preds[prop].append(value)

        requested = kwargs.get("requested_properties")
        if requested is None:
            requested = getattr(
                getattr(predict_unit, "inference_settings", None),
                "requested_properties",
                None,
            )
        if requested is not None:
            for i, properties in enumerate(provided):
                if missing := set(requested) - properties:
                    raise ValueError(
                        f"Requested properties {sorted(missing)} are unavailable for system {i} (dataset={data.dataset[i]!r})"
                    )

        if whole_batch:
            # A predictor may reuse its output buffers. Preserve the independent
            # lifetime formerly provided by concatenation, with one bulk copy.
            return {prop: values[0].clone() for prop, values in collated_preds.items()}
        return {
            prop: values[0]
            if len(datasets) == 1 and len(values) == 1
            else torch.cat(values)
            for prop, values in collated_preds.items()
        }

    return collated_predict


_owned_batch = ContextVar("owned_prediction_batch", default=None)


def _copy_data_to_device(
    data: AtomicData,
    device: str | torch.device,
    dtype: torch.dtype,
    *,
    copy: bool = True,
) -> AtomicData:
    """Copy a batch once per tensor, combining device and dtype conversion.

    Deep-copying with a tensor memo preserves metadata and non-leaf autograd
    inputs without re-running AtomicData's scalar validation on an accelerator.
    """
    return _clone_tensor_tree(
        data,
        tensor_transform=lambda value: value.to(
            device=device,
            dtype=dtype if value.is_floating_point() else value.dtype,
            copy=copy or value.is_inference(),
        ),
    )


def _has_standard_mole_check(model) -> bool:
    """Inspect hooks without retaining the current model across a fallback reload."""
    from fairchem.core.models.base import HydraModel
    from fairchem.core.models.uma.escn_moe import _MergedDatasetHead, eSCNMDMoeBackbone

    return (
        getattr(model.on_predict_check, "__func__", None) is HydraModel.on_predict_check
        and getattr(model.backbone.on_predict_check, "__func__", None)
        is eSCNMDMoeBackbone.on_predict_check
        # A routing-key hit covers the built-in dataset checks. A custom
        # head may check other, uncached request metadata.
        and all(
            getattr(head, "on_predict_check", None) is None
            or getattr(head.on_predict_check, "__func__", None)
            is _MergedDatasetHead.on_predict_check
            for head in model.output_heads.values()
        )
    )


def _prepare_inference_gradients(backbone, data: AtomicData) -> None:
    regress_config = getattr(backbone, "regress_config", None)
    if regress_config is None or regress_config.direct_forces:
        return
    requested = data.get("_requested_properties", None)
    derivatives = {"forces", "stress", "hessian", "hessian_vector_product"}
    need_derivatives = (
        bool(derivatives.intersection(requested))
        if requested is not None
        else any(getattr(regress_config, name, False) for name in derivatives)
    )
    if need_derivatives:
        data["pos"].requires_grad_(True)
    if regress_config.stress and (requested is None or "stress" in requested):
        data["cell"].requires_grad_(True)


_REDUCED_PRECISION_WARNING = (
    "Running in a reduced-precision mode: some values, such as higher-order "
    "derivatives and phonon calculations, will be less accurate. For standard "
    "FP32 precision, use inference_settings='high-precision'."
)

_NITRO_BANNER = r"""
    _   ________________  ____
   / | / /  _/_  __/ __ \/ __ \
  /  |/ // /  / / / /_/ / / / /
 / /|  // /  / / / _, _/ /_/ /
/_/ |_/___/ /_/ /_/ |_|\____/

          >>> ENGAGED >>>
"""


def _uses_reduced_precision(settings: InferenceSettings, device: str) -> bool:
    """
    Whether inference opts into Series B, or CUDA TF32/UMA Nitro.
    """
    if settings.series_b.enabled:
        return True
    if torch.device(device).type != "cuda":
        return False
    return settings.nitro or (
        settings.tf32 and settings.base_precision_dtype == torch.float32
    )


def _describe_settings_change(
    before: InferenceSettings, after: InferenceSettings, device: str
) -> str:
    """
    Name the settings a fallback changed and the precision now in effect.
    """
    changed = []
    for field in dataclasses.fields(after):
        value = getattr(after, field.name)
        if value != getattr(before, field.name):
            if isinstance(value, enum.Enum):  # e.g. ExecutionMode
                value = value.value
            changed.append(f"{field.name}={value!r}")
    if _uses_reduced_precision(after, device):
        precision = "TF32"
    elif after.base_precision_dtype in (torch.float64, "float64"):
        precision = "FP64"
    else:
        precision = "FP32"
    return (
        f"Now running with {', '.join(changed) or 'unchanged settings'} ({precision})."
    )


def _checkpoint_model_name(model_config: dict) -> str:
    """
    Name a checkpoint's model for messages, e.g. "UMA 1.1" or "UMA-S-1.2".
    """
    version = get_uma_version(model_config)
    if version == "1.1":
        return "UMA 1.1"
    if version == "tagged":
        return model_config["model_id"]
    return "This checkpoint"


def _same_prepared_settings(current: InferenceSettings, prepared: InferenceSettings):
    """
    Compare prepared policy without copying the configuration on every MD step.

    Output selection is a per-call option; all other fields, including nested
    Series B policy and mutable dataset sets, must still match the owned snapshot.
    """
    return all(
        getattr(current, field.name) == getattr(prepared, field.name)
        for field in dataclasses.fields(prepared)
        if field.name != "requested_properties"
    )


class _ModelWrapper(torch.nn.Module):
    """
    Expose a model as ``.module``, like the ``AveragedModel`` that
    ``load_inference_model`` returns.
    """

    def __init__(self, module: torch.nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, data: AtomicData, **kwargs) -> dict:
        return self.module(data, **kwargs)


class MLIPPredictUnitProtocol(Protocol):
    def predict(self, data: AtomicData, undo_element_references: bool) -> dict: ...

    def validate_atoms_data(self, atoms: Atoms, task_name: str) -> None: ...

    @property
    def dataset_to_tasks(self) -> dict[str, list]: ...


class MLIPPredictUnit(PredictUnit[AtomicData], MLIPPredictUnitProtocol):
    supports_requested_properties = True

    @_isolated_model_initialization
    def __init__(
        self,
        inference_model_path: str,
        device: str = "cpu",
        overrides: dict | None = None,
        inference_settings: InferenceSettings | None = None,
        seed: int = 41,
        atom_refs: dict | None = None,
        form_elem_refs: dict | None = None,
        assert_on_nans: bool = False,
    ):
        super().__init__()
        device = str(device)
        os.environ[CURRENT_DEVICE_TYPE_STR] = device
        # Fail before loading a potentially large checkpoint if the requested
        # accelerator is unavailable; never silently substitute CPU inference.
        self._setup_device(device)
        os.environ[CURRENT_DEVICE_TYPE_STR] = self.device

        self._seed = seed
        random.seed(seed)
        np.random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        self._setup_refs(atom_refs, form_elem_refs)

        if inference_settings is None:
            inference_settings = InferenceSettings()
        if not isinstance(inference_settings, InferenceSettings):
            raise ValueError("inference_settings must be an InferenceSettings instance")

        # Named inference modes (e.g., default, multigpu) are shared module-level
        # instances. We keep a private copy so a change driven by a contract break
        # does not alter other predictors.
        self.inference_settings = copy.deepcopy(inference_settings)
        self.inference_settings.__post_init__()
        if (
            self.inference_settings.quintic_radial_mode == "fused"
            and torch.device(device).type != "xpu"
        ):
            raise ValueError("Fused quintic radial inference requires an Intel XPU")
        self._inference_model_path = inference_model_path
        self._overrides = copy.deepcopy(overrides)
        self._requested_device = device
        validate_series_b(self.inference_settings, device)
        if torch.device(device).type == "xpu":
            self._validate_xpu_settings()
        self._setup_threads(self.inference_settings)

        if self.inference_settings.wigner_cuda:
            logging.warning(
                "The wigner_cuda flag is deprecated and will be removed in future versions."
            )

        self._load_model()
        # After _load_model, so a request UMA Nitro could not serve is judged by
        # the mode that actually runs.
        if _uses_reduced_precision(self.inference_settings, device):
            logging.warning(_REDUCED_PRECISION_WARNING)

        self.model.eval()
        self.lazy_model_intialized = False
        self._preparation_failed = False
        self.assert_on_nans = assert_on_nans
        self._warned_upcast = False
        self._nitro_announced = False
        self._prepared_models = None
        self._mole_template = None
        self._active_mole_key = None
        self._active_model_signature = None
        self._numeric_runtimes = []

        if self.model.module.backbone.regress_config.direct_forces:
            logging.warning(
                "This is a direct-force model. Direct force predictions may lead to "
                "discontinuities in the potential energy surface and energy conservation errors."
            )

    def __getstate__(self):
        state = self.__dict__.copy()
        # Cache signatures describe original tensor identities and generations.
        # Copies must establish their own observations and prepared-model LRU.
        for name in ("_prepared_models", "_active_mole_key", "_active_model_signature"):
            state[name] = None
        return state

    @_model_reload_scope
    def _load_model(self) -> None:
        """Load a fresh, unprepared model from the inference checkpoint."""
        # Load checkpoint first to get model type; UMA compat fixups run downstream
        # in load_inference_model.
        checkpoint = load_inference_checkpoint(self._inference_model_path)

        if self.inference_settings.nitro:
            before = copy.deepcopy(self.inference_settings)
            try:
                requested = self.inference_settings.requested_properties
                unsupported = (
                    set(requested) - _NITRO_PROPERTIES
                    if requested is not None
                    else set()
                )
                if unsupported:
                    self.inference_settings.execution_mode = ExecutionMode.GENERAL
                    self.inference_settings.compile = False
                    raise UMANitroNotSupportedError(
                        f"Nitro cannot provide requested properties {sorted(unsupported)}"
                    )
                self._load_nitro_model(checkpoint)
            except UMANitroNotSupportedError as error:
                logging.warning(f"UMA Nitro cannot serve this request: {error}.")
                # Nitro can reject checkpoint tensors after constructing its
                # backbone. Release that partial model before building Hydra.
                clear_exception_tracebacks(error)
                self.inference_settings.nitro = False
                self._load_hydra_model(checkpoint)
                self._log_settings_change(before)
        else:
            self._load_hydra_model(checkpoint)

        # Get backbone's default untrained tasks (if supported and enabled)
        default_backbone_tasks = []
        if self.inference_settings.auto_add_default_untrained_tasks:
            backbone = self.model.module.backbone
            if hasattr(backbone, "get_default_untrained_tasks"):
                default_backbone_tasks = backbone.get_default_untrained_tasks(
                    self.model.module.tasks,
                    self.inference_settings,
                )

        # Create explicitly requested untrained tasks
        untrained_tasks = self._create_untrained_tasks(
            self.inference_settings, self.model.module.tasks
        )

        explicit_task_names = {t.name for t in untrained_tasks}
        checkpoint_task_names = set(self.model.module.tasks.keys())

        for task in default_backbone_tasks:
            if (
                task.name not in explicit_task_names
                and task.name not in checkpoint_task_names
            ):
                untrained_tasks.append(task)

        if untrained_tasks:
            logging.info(
                f"Adding {len(untrained_tasks)} untrained task(s): "
                f"{[t.name for t in untrained_tasks]}"
            )
            self.model.module.add_tasks(untrained_tasks)
        self.model.eval()

    def _load_nitro_model(self, checkpoint: MLIPInferenceCheckpoint) -> None:
        """
        Build the standalone UMA Nitro model from the checkpoint weights.

        Raises:
            UMANitroNotSupportedError: If Nitro cannot serve this request.
        """
        # Checked here, before importing Nitro, so these requests get a clear
        # reason even where its kernels cannot be imported (e.g. no Triton). A
        # fine-tune added to Nitro's MD5 allowlist must keep model_id
        # UMA-S-1.2.1, or this check rejects it before the allowlist is read.
        model_name = _checkpoint_model_name(checkpoint.model_config)
        if model_name != NITRO_MODEL_ID:
            raise UMANitroNotSupportedError(
                f"{model_name} is not supported in nitro mode; use UMA 1.2.1 "
                f"({NITRO_CHECKPOINT}) for the nitro speedup"
            )
        if torch.device(self._requested_device).type != "cuda":
            raise UMANitroNotSupportedError("nitro mode requires a CUDA device")
        if getattr(self, "_overrides", None):
            # Nitro reconstructs a fixed architecture directly from checkpoint
            # tensors; it cannot apply Hydra overrides such as a changed cutoff.
            raise UMANitroNotSupportedError(
                "Nitro cannot apply explicit model overrides; use Hydra inference"
            )
        # Nitro chooses its architecture-specific kernels on first import.
        # An unrelated current GPU must not select kernels for another ordinal.
        # This context changes neither the caller's default tensor device nor
        # its current CUDA device after construction (including failed imports).
        with torch.cuda.device(self.device):
            try:
                from fairchem.core.models.uma.uma_nitro import UMANitroModel
            except ImportError as error:
                raise UMANitroNotSupportedError(
                    f"nitro mode's kernels could not be imported ({error})"
                ) from error

            UMANitroModel.validate(
                self.inference_settings, self._inference_model_path, self.device
            )
            self.model = _ModelWrapper(UMANitroModel.from_checkpoint(checkpoint))

    def _fall_back_with(self, reason: str, **changes) -> None:
        """
        Warn with the reason, change settings, reload, and warn with what runs.

        The reason is logged first so it survives a reload that fails.

        Args:
            reason: Why the current model cannot serve the request.
            changes: The ``InferenceSettings`` fields to change.
        """
        logging.warning(reason)
        before = copy.deepcopy(self.inference_settings)
        for name, value in changes.items():
            setattr(self.inference_settings, name, value)
        self.clear_prepared_model_cache(release_template=True)
        release = getattr(self.model.module, "release_inference_resources", None)
        if release is not None:
            release()
        # A bound callback keeps its module alive even after deleting self.model.
        # Release that reference before collecting and loading the replacement.
        del release
        self.lazy_model_intialized = False
        self._preparation_failed = True
        # Numeric runtimes keep bound block/backbone methods (and graph pools).
        # Release the predictor's extra ownership before allocating a new model.
        self._numeric_runtimes = []
        del self.model
        gc.collect()
        device_type = torch.device(self._requested_device).type
        if device_type == "cuda":
            torch.cuda.empty_cache()
        elif device_type == "xpu":
            torch.xpu.empty_cache()
        self._load_model()
        self._preparation_failed = False
        self._log_settings_change(before)

    def _log_settings_change(self, before: InferenceSettings) -> None:
        """
        Warn with the settings a fallback changed and the precision now in use.
        """
        logging.warning(
            _describe_settings_change(
                before, self.inference_settings, self._requested_device
            )
        )

    def _fall_back(self, error: Exception) -> None:
        """
        Take the next step down: nitro to multigpu, or multigpu to the general model.
        """
        settings = self.inference_settings
        if not (
            settings.nitro
            or settings.merge_mole
            or settings.compile
            or settings.execution_mode == ExecutionMode.UMAS_FAST_GPU
        ):
            # Reloading the same general model cannot resolve the failure.
            # Retain the original traceback for errors that must propagate.
            raise error
        # Recoverable exceptions may retain the failed model and its large
        # intermediates through forward/prepare traceback frames. They must be
        # dropped before the replacement model is allocated, including chained
        # kernel errors. The error messages remain available for the warning.
        clear_exception_tracebacks(error)
        if self.inference_settings.nitro:
            # The same settings without nitro: multigpu, for the default preset.
            self._fall_back_with(
                f"UMA Nitro cannot serve this request: {error}.", nitro=False
            )
        else:
            self._fall_back_from_fast_path(error)

    def _initialize(self, data: AtomicData) -> None:
        """
        Lazily initialize, falling back until a model accepts ``data``.

        A heterogeneous batch, for example, falls back from nitro to multigpu,
        whose MOLE merge rejects it too, and then to the general model.
        """
        for _ in range(2):  # nitro -> multigpu -> general
            try:
                self._lazy_init(data)
                return
            except (MergeMoleConsistencyError, UMANitroNotSupportedError) as error:
                self._fall_back(error)
        self._lazy_init(data)

    @_isolated_model_initialization
    def _load_hydra_model(self, checkpoint: MLIPInferenceCheckpoint) -> None:
        """Build the composable HydraModel from the checkpoint."""
        # if the model is uma-s and the execution mode is not explicitly set, default to the optimized uma-s gpu execution mode.
        # only for CUDA predict units: the fast backend uses Triton kernels that cannot run on CPU tensors.
        if torch.device(self._requested_device).type == "cuda":
            self.inference_settings = maybe_update_settings_backend(
                self.inference_settings, checkpoint.model_config
            )

        # Build model-specific overrides
        final_overrides = self._build_overrides_from_settings(
            checkpoint, self._overrides, self.inference_settings
        )

        # Set default dtype during model construction so that non-persistent
        # buffers (SO3_Grid matrices, CoefficientMapping) are created at the
        # requested precision rather than being cast from float32 later.
        prev_dtype = torch.get_default_dtype()
        if prev_dtype != self.inference_settings.base_precision_dtype:
            torch.set_default_dtype(self.inference_settings.base_precision_dtype)

        try:
            # Load model with overrides, passing pre-loaded checkpoint
            self.model, checkpoint = load_inference_model(
                self._inference_model_path,
                use_ema=True,
                overrides=final_overrides,
                preloaded_checkpoint=checkpoint,
            )

            # Model sets up tasks
            self.model.module.setup_tasks(checkpoint.tasks_config)
        finally:
            if torch.get_default_dtype() != prev_dtype:
                torch.set_default_dtype(prev_dtype)

    @property
    def dataset_to_tasks(self) -> dict[str, list]:
        return self.model.module.dataset_to_tasks

    @property
    def graph_settings(self):
        backbone = self.model.module.backbone
        return {
            "otf_graph": getattr(backbone, "otf_graph", None),
            "cutoff": getattr(backbone, "cutoff", 6.0),
            "max_neighbors": getattr(backbone, "max_neighbors", 300),
            "enforce_max_neighbors_strictly": getattr(
                backbone, "enforce_max_neighbors_strictly", True
            ),
        }

    @property
    def tasks(self) -> dict:
        return self.model.module.tasks

    def set_seed(self, seed: int) -> None:
        """
        Initialize random seeds.
        """
        logging.debug(f"Setting random seed to {seed}")
        self._seed = seed
        random.seed(seed)
        np.random.seed(seed)
        # torch.manual_seed seeds all available device backends, including XPU.
        torch.manual_seed(seed)

    def _setup_refs(self, atom_refs: dict | None, form_elem_refs: dict | None) -> None:
        """
        Setup element references.
        """
        self.atom_refs = (
            {
                task.replace("_elem_refs", ""): copy.deepcopy(refs)
                for task, refs in atom_refs.items()
            }
            if atom_refs
            else {}
        )
        self.form_elem_refs = copy.deepcopy(form_elem_refs) if form_elem_refs else {}

    def _setup_threads(self, settings: InferenceSettings) -> None:
        """
        Configure CPU intra-op threads, leaving the process-owned inter-op pool.

        PyTorch permits set_num_interop_threads only once, before inter-op work
        starts. Predictor construction must not consume that application-wide
        initialization or fail when another library already initialized it.
        """
        if (
            settings.torch_num_threads is not None
            and torch.get_num_threads() != settings.torch_num_threads
        ):
            torch.set_num_threads(settings.torch_num_threads)

    def _setup_device(self, device: str) -> None:
        """
        Setup inference device.
        """
        device = str(device)
        if device == "cpu":
            self.device = "cpu"
            return
        requested = parse_device(device)
        if requested.type == "cuda":
            self.device = resolve_cuda_device(requested)
            return
        if requested.type != "xpu":
            raise ValueError(
                "device must be 'cpu', 'cuda', 'cuda:<index>', 'xpu', or 'xpu:<index>'"
            )
        self.device = resolve_xpu_device(requested)

    def _validate_xpu_settings(self) -> None:
        """
        Reject CUDA-only paths instead of reaching unsupported kernels on XPU.
        """
        settings = self.inference_settings
        validate_xpu_policy(settings)
        if settings.base_precision_dtype == torch.float64:
            evidence = _preflight_fp64.get()
            self.fp64_probe = (
                evidence[1]
                if evidence is not None and evidence[0] == self.device
                else probe_fp64_support(self.device)
            )
        if settings.execution_mode is None:
            settings.execution_mode = ExecutionMode.GENERAL

    def clear_prepared_model_cache(self, *, release_template: bool = False) -> None:
        """
        Release cached models, optionally also the CPU preparation template.

        Keep the template for subsequent exact re-preparation by default.
        Reload paths discard it because their settings can change.
        """
        with _predictor_state(self)[0]:
            cache = getattr(self, "_prepared_models", None)
            if cache is not None:
                cache.clear()
            self._prepared_models = None
            if release_template:
                self._mole_template = None
            self._active_mole_key = None
            self._active_model_signature = None

    def _mole_key(self, data):
        # Output selection does not change merged weights. It remains mutable
        # after preparation and must not create duplicate cache entries.
        settings_key = repr(
            tuple(
                (field.name, getattr(self.inference_settings, field.name))
                for field in dataclasses.fields(self.inference_settings)
                if field.name != "requested_properties"
            )
        )
        return mole_composition_key(
            data,
            device=self.device,
            dtype=self.inference_settings.base_precision_dtype,
            model_id=getattr(self.model.module, "model_id", None),
            settings_key=settings_key,
            batch_size_dependent=getattr(
                self.model.module.backbone, "_mole_batch_size_dependent", True
            ),
        )

    @torch.inference_mode(False)
    def _select_prepared_model(self, data) -> bool:
        """
        Select or prepare an exact-composition model without disabling merging.
        """
        settings = self.inference_settings
        if not settings.mole_cache_size or not settings.merge_mole or settings.nitro:
            return False
        if getattr(self, "_prepared_models", None) is None:
            self._prepared_models = PreparedModelCache(
                settings.mole_cache_size, settings.mole_cache_max_bytes
            )
        signature = getattr(self, "_active_model_signature", None)
        if signature is not None and signature != model_tensor_signature(self.model):
            self.clear_prepared_model_cache(release_template=True)
            raise RuntimeError(
                "Prepared model weights/buffers changed after MoLE caching. "
                "Construct a predictor from the updated checkpoint before reusing merged models."
            )
        key = self._mole_key(data)
        if key == getattr(self, "_active_mole_key", None):
            return self.lazy_model_intialized
        cached = self._prepared_models.get(key)
        if cached is not None:
            self.model = cached
            self.lazy_model_intialized = True
            self._active_mole_key = key
            self._active_model_signature = model_tensor_signature(self.model)
            self._numeric_runtimes = getattr(self.model.module, "_numeric_runtimes", [])
            return True
        template = getattr(self, "_mole_template", None)
        if self.lazy_model_intialized and template is not None:
            self._prepared_models.reserve_entry()
            self.model = copy.deepcopy(template)
            self.lazy_model_intialized = False
            self._numeric_runtimes = []
            self._active_model_signature = None
        self._active_mole_key = key
        return False

    def _build_overrides_from_settings(
        self,
        checkpoint: MLIPInferenceCheckpoint,
        user: dict | None,
        settings: InferenceSettings,
    ) -> dict:
        """Build backbone config overrides by delegating to model-specific logic."""
        # The backbone mapping is updated below. A shallow copy would overwrite
        # the caller's nested values before they can take precedence, and would
        # conceal unsupported XPU overrides from the validation below.
        overrides = {} if user is None else copy.deepcopy(user)
        if "backbone" not in overrides:
            overrides["backbone"] = {}

        # Delegate to model-specific classmethod
        backbone_cls = get_backbone_class_from_checkpoint(checkpoint)
        backbone_overrides = backbone_cls.build_inference_settings(settings)

        overrides["backbone"].update(backbone_overrides)

        # User overrides take precedence
        if user is not None and "backbone" in user:
            overrides["backbone"].update(user["backbone"])

        if settings.quintic_radial_mode != "off":
            from fairchem.core.models.uma.escn_moe import eSCNMDMoeBackbone

            if not issubclass(backbone_cls, eSCNMDMoeBackbone):
                raise ValueError(
                    "Quintic radial inference requires a UMA MoLE backbone"
                )
            if (
                overrides["backbone"].get("execution_mode")
                != ExecutionMode.UMAS_FAST_PORTABLE
            ):
                raise ValueError(
                    "Quintic radial inference requires the umas_fast_portable backend"
                )

        # User overrides take precedence, so validate the effective settings as
        # well; otherwise an override can re-enable a CUDA-only implementation.
        if torch.device(self._requested_device).type == "xpu":
            backbone = overrides["backbone"]
            if backbone.get("execution_mode") == ExecutionMode.UMAS_FAST_GPU:
                raise ValueError("The umas_fast_gpu backbone override requires CUDA.")
            if backbone.get("radius_pbc_version", 2) not in (1, 2):
                raise ValueError(
                    "XPU backbone overrides require radius_pbc_version=1 or 2."
                )

        return overrides

    def _create_untrained_tasks(
        self,
        settings: InferenceSettings,
        checkpoint_tasks: dict[str, Task],
    ) -> list[Task]:
        """
        Generate Task objects for untrained derivative properties.

        For each requested property+dataset combination:
        1. Verify an energy task exists for that dataset
        2. Create a new Task with:
           - inference_only=True (exclude from training/eval)
           - Normalizer copied from energy task
           - element_references=None (derivatives don't use elem refs)
           - Appropriate out_spec for the property type

        Args:
            settings: InferenceSettings with compute_untrained_* flags
            checkpoint_tasks: Dictionary of Task objects from checkpoint

        Returns:
            List of Task objects for untrained properties
        """
        untrained_tasks = []
        energy_task_by_dataset = {}

        for task in checkpoint_tasks.values():
            if task.property == "energy":
                for dataset in task.datasets:
                    energy_task_by_dataset[dataset] = task

        # Generate forces tasks
        for dataset in settings.predict_untrained_forces:
            if dataset not in energy_task_by_dataset:
                logging.warning(
                    f"Cannot create forces task for dataset '{dataset}': "
                    f"no energy task found. Skipping."
                )
                continue

            energy_task = energy_task_by_dataset[dataset]
            # Infer task name prefix from energy task naming convention
            task_prefix = "" if energy_task.name == "energy" else f"{dataset}_"
            untrained_tasks.append(
                Task(
                    name=f"{task_prefix}forces",
                    level="atom",
                    property="forces",
                    out_spec=OutputSpec(
                        dim=[3], dtype=self.inference_settings.base_precision_dtype
                    ),
                    normalizer=energy_task.normalizer,  # Copy from energy
                    datasets=[dataset],
                    loss_fn=None,
                    element_references=None,  # Forces are derivatives, no elem refs
                    metrics=[],
                    train_on_free_atoms=True,
                    eval_on_free_atoms=True,
                    inference_only=True,  # KEY: Skip training/eval
                )
            )

        # Generate stress tasks
        for dataset in settings.predict_untrained_stress:
            if dataset not in energy_task_by_dataset:
                logging.warning(
                    f"Cannot create stress task for dataset '{dataset}': "
                    f"no energy task found. Skipping."
                )
                continue

            energy_task = energy_task_by_dataset[dataset]
            # Infer task name prefix from energy task naming convention
            task_prefix = "" if energy_task.name == "energy" else f"{dataset}_"
            untrained_tasks.append(
                Task(
                    name=f"{task_prefix}stress",
                    level="system",
                    property="stress",
                    out_spec=OutputSpec(
                        dim=[1, 9], dtype=self.inference_settings.base_precision_dtype
                    ),
                    normalizer=energy_task.normalizer,
                    datasets=[dataset],
                    loss_fn=None,
                    element_references=None,
                    metrics=[],
                    train_on_free_atoms=True,
                    eval_on_free_atoms=True,
                    inference_only=True,
                )
            )

        # Generate hessian tasks
        for dataset in settings.predict_untrained_hessian:
            if dataset not in energy_task_by_dataset:
                logging.warning(
                    f"Cannot create hessian task for dataset '{dataset}': "
                    f"no energy task found. Skipping."
                )
                continue

            energy_task = energy_task_by_dataset[dataset]
            # Infer task name prefix from energy task naming convention
            task_prefix = "" if energy_task.name == "energy" else f"{dataset}_"
            untrained_tasks.append(
                Task(
                    name=f"{task_prefix}hessian",
                    level="system",
                    property="hessian",
                    out_spec=OutputSpec(
                        dim=[None, None],
                        dtype=self.inference_settings.base_precision_dtype,
                    ),  # [N*3, N*3]
                    normalizer=energy_task.normalizer,
                    datasets=[dataset],
                    loss_fn=None,
                    element_references=None,
                    metrics=[],
                    train_on_free_atoms=True,
                    eval_on_free_atoms=True,
                    inference_only=True,
                )
            )

        return untrained_tasks

    def move_to_device(self):
        self.model.to(self.device)
        for task in self.model.module.tasks.values():
            task.normalizer.to(self.device)
            if task.element_references is not None:
                task.element_references.to(self.device)

    def _fall_back_from_fast_path(
        self, consistency_error: MergeMoleConsistencyError
    ) -> None:
        reason = (
            "The UMA fast path (merge_mole + compile) is only available for "
            "fixed composition, task, charge, and spin. This is optimized for "
            "MD applications. Falling back to a less optimized version for "
            "subsequent evaluations. "
            f"Reason: '{consistency_error}'.\n"
            "Use inference_settings='batch' for heterogeneous batched evaluations."
        )
        if self.inference_settings.quintic_radial_mode != "off":
            raise ValueError(
                "Quintic radial inference requires fixed merged composition, task, "
                "charge and spin within a batch. Use mole_cache_size>0 to reuse "
                "separately prepared models across homogeneous batches."
            ) from consistency_error
        if self.inference_settings.series_b.low_rank_fraction is not None:
            raise ValueError(
                "Series B low-rank weights belong to one merged composition. "
                "Use mole_cache_size>0 or construct a predictor for the new composition."
            )
        # Fall back to the unmerged and uncompiled model.
        changes = {"merge_mole": False, "compile": False, "xpu_graph": False}
        # Every specialized UMA-S backend uses merged expert weights. Keeping
        # a portable/PyTorch backend here would make the replacement model fail
        # its own preparation validation; XPU graph capture also needs merging.
        backbone_overrides = (getattr(self, "_overrides", None) or {}).get(
            "backbone", {}
        )
        execution_mode = backbone_overrides.get(
            "execution_mode", self.inference_settings.execution_mode
        )
        if execution_mode in (
            ExecutionMode.UMAS_FAST_GPU,
            ExecutionMode.UMAS_FAST_PYTORCH,
            ExecutionMode.UMAS_FAST_PORTABLE,
        ):
            changes["execution_mode"] = ExecutionMode.GENERAL
            if "execution_mode" in backbone_overrides:
                # The predictor owns this copy. An explicit override otherwise
                # takes precedence and silently restores the incompatible mode.
                backbone_overrides["execution_mode"] = ExecutionMode.GENERAL
        self._fall_back_with(reason, **changes)

    def validate_atoms_data(self, atoms: Atoms, task_name: str) -> None:
        """
        Validate and set defaults for calculator input data.

        Delegates to the model's backbone for model-specific validation.
        """
        with _predictor_state(self)[0]:
            self._restore_failed_preparation()
            self.model.module.validate_atoms_data(atoms, task_name)

    def predict_step(self, state: State, data: AtomicData) -> dict[str, torch.tensor]:
        return self.predict(data)

    def _predict_owned_batch(self, data, **kwargs):
        token = _owned_batch.set(data)
        try:
            return self.predict(data, **kwargs)
        finally:
            _owned_batch.reset(token)

    @collate_predictions
    def predict(
        self,
        data: AtomicData,
        undo_element_references: bool = True,
        requested_properties: tuple[str, ...] | list[str] | None = None,
    ) -> dict[str, torch.tensor]:
        """
        Return completed predictions, computing requested derivatives internally.

        Conservative evaluation outputs are detached after post-processing so
        retaining them does not retain forward autograd graphs. Use the raw
        model API for differentiable training losses or custom derivatives.
        """
        self._restore_failed_preparation()
        if requested_properties is not None and (
            isinstance(requested_properties, (str, bytes, Mapping))
            or not isinstance(requested_properties, Collection)
        ):
            raise ValueError(
                "requested_properties must be a sequence of names, not a string"
            )
        requested = (
            self.inference_settings.requested_properties
            if requested_properties is None
            else tuple(requested_properties)
        )
        if requested is not None and (
            not requested
            or any(not isinstance(prop, str) or not prop for prop in requested)
        ):
            raise ValueError("requested_properties must contain property names")
        if requested is not None:
            supported = {"energy", *_AUXILIARY_LEVELS}
            supported.update(task.property for task in self.tasks.values())
            if unknown := set(requested) - supported:
                raise ValueError(f"Unknown requested properties: {sorted(unknown)}")
        prepared_options = getattr(self.model.module, "_prepared_series_b", None)
        if (
            self.lazy_model_intialized
            and prepared_options is not None
            and prepared_options != self.inference_settings.series_b
        ):
            raise ValueError(
                "Series B settings cannot change after preparation; construct a new predictor"
            )
        prepared_settings = getattr(
            self.model.module, "_prepared_inference_settings", None
        )
        if (
            self.lazy_model_intialized
            and prepared_settings is not None
            and not _same_prepared_settings(self.inference_settings, prepared_settings)
        ):
            raise ValueError(
                "Inference settings cannot change after preparation; construct a new predictor. "
                "Use requested_properties for per-call output selection."
            )
        if self.inference_settings.nitro and requested is not None:
            unsupported = set(requested) - _NITRO_PROPERTIES
            if unsupported:
                # The normal Nitro -> multigpu fallback may choose custom CUDA
                # backward operators without higher-order/vmap support. Select
                # the general eager path before allocating Nitro graph buffers.
                self._fall_back_with(
                    "UMA Nitro cannot provide requested properties "
                    f"{sorted(unsupported)}; selecting the general model.",
                    nitro=False,
                    execution_mode=ExecutionMode.GENERAL,
                    compile=False,
                )
        # Handle single-atom systems (natoms==1 and pbc all False)
        # Skip this check if the model natively supports single atoms
        if not self.model.module.supports_single_atoms:
            single_atom_result = single_atom_prediction_from_lookup(
                data=data,
                atom_refs=self.atom_refs,
                tasks=self.tasks,
                device=self.device,
                dtype=self.inference_settings.base_precision_dtype,
                undo_element_references=undo_element_references,
            )
            if single_atom_result is not None:
                if requested is not None:
                    single_atom_result = {
                        name: value
                        for name, value in single_atom_result.items()
                        if self.tasks[name].property in requested
                    }
                    available = {
                        self.tasks[name].property for name in single_atom_result
                    }
                    if missing := set(requested) - available:
                        raise ValueError(
                            "Single-atom reference lookup cannot provide requested "
                            f"properties: {sorted(missing)}"
                        )
                return single_atom_result

        cached_routing = self._select_prepared_model(data)
        regress_config = getattr(self.model.module.backbone, "regress_config", None)
        if (
            torch.is_inference_mode_enabled()
            and regress_config is not None
            and not regress_config.direct_forces
            and (
                bool(
                    {
                        "forces",
                        "stress",
                        "hessian",
                        "hessian_vector_product",
                    }.intersection(requested)
                )
                if requested is not None
                else any(
                    getattr(regress_config, property_name, False)
                    for property_name in ("forces", "stress", "hessian")
                )
            )
        ):
            raise RuntimeError(
                "Energy-derived forces, stress, and Hessians require autograd. "
                "Call predict() outside torch.inference_mode(); torch.no_grad() "
                "can be used instead."
            )
        if not self.lazy_model_intialized:
            self._initialize(data)  # may fall back: nitro -> multigpu -> general
            revision = get_commit_hash_for_repo(os.path.dirname(__file__))
            backend_name = type(
                getattr(self.model.module.backbone, "backend", None)
                or self.model.module
            ).__name__
            logging.warning(
                f"Running ({revision or 'unknown commit'}) with inference settings: "
                f"{describe_inference_settings(self.inference_settings)}\n"
                f"execution_mode={self.inference_settings.execution_mode}, "
                f"backend={backend_name}, nitro={self.inference_settings.nitro}"
            )

        # Nitro's merged contract only reads composition/task/charge/spin.
        # Check CPU-origin metadata before uploading it: copying those fields
        # to CUDA only to read them back on every ASE MD step adds host waits.
        # The full owned input copy below is retained for model-side mutations.
        standard_mole_check = _has_standard_mole_check(self.model.module)
        # An exact cache hit has revalidated every system's element counts,
        # spin, charge, dataset, and (where relevant) the p-norm batch size.
        metadata_checked = cached_routing and standard_mole_check
        if not metadata_checked and (
            self.inference_settings.nitro
            or (standard_mole_check and data.atomic_numbers.device.type == "cpu")
        ):
            try:
                self.model.module.on_predict_check(data)
                metadata_checked = True
            except MergeMoleConsistencyError as error:
                self._fall_back(error)
                self._initialize(data)

        dtype = self.inference_settings.base_precision_dtype
        if not self._warned_upcast:
            self._warned_upcast = warn_if_upcasting(data.pos.dtype, dtype)
        inference_kwargs = {}
        if self.inference_settings.nitro and hasattr(
            self.model.module, "_cpu_geometry_key"
        ):
            # Keep this immutable capacity hint local to this request. Computing
            # it before upload avoids reading CPU-origin geometry back from CUDA.
            geometry_key = self.model.module._cpu_geometry_key(data, dtype)
            if geometry_key is not None:
                inference_kwargs["nitro_geometry_key"] = geometry_key
        # Keep the caller isolated from graph-parallel/MOLE mutations without
        # first retaining another full copy on the accelerator.
        data_device = (
            _copy_data_to_device(data, self.device, dtype, copy=False)
            if _owned_batch.get() is data
            else _copy_data_to_device(data, self.device, dtype)
        )
        data_device["_present_datasets_only"] = True
        if requested is not None:
            data_device["_requested_properties"] = tuple(requested)

        _prepare_inference_gradients(self.model.module.backbone, data_device)

        # Model handles any per-prediction checks (e.g., MOLE consistency)
        if not metadata_checked:
            try:
                self.model.module.on_predict_check(data_device)
            except MergeMoleConsistencyError as error:
                self._fall_back(error)
                # The multigpu model re-merges for this input, or falls back further.
                # _lazy_init prepares its own CPU copy even if data is already on GPU.
                self._initialize(data)
                self.model.module.on_predict_check(data_device)

        try:
            return self._run_inference(
                data_device, undo_element_references, **inference_kwargs
            )
        except UMANitroNotSupportedError as error:
            # e.g. a geometry whose radius graph outgrows Nitro's capacity.
            self._fall_back(error)
            self._initialize(data)
            return self._run_inference(data_device, undo_element_references)
        finally:
            cache = getattr(self, "_prepared_models", None)
            if cache is not None:
                cache.refresh_storage(self._active_mole_key)

    @torch.inference_mode(False)
    def _lazy_init(self, data: AtomicData) -> None:
        """
        Lazy initialization on first predict call.
        """
        self._restore_failed_preparation()
        validate_series_b(
            self.inference_settings, self.device, self.model.module.backbone
        )
        try:
            # Merging creates new modules; an ambient foreign default device
            # must not move these away from the CPU checkpoint/preparation data.
            with torch.device("cpu"):
                self._prepare_model(data)
        except BaseException:
            # Preparation replaces modules before device allocation/compilation.
            # Retrying those operations in place can reuse merged weights for a
            # different input or apply Series B transformations a second time.
            self._preparation_failed = True
            self.lazy_model_intialized = False
            raise

    @torch.inference_mode(False)
    def _restore_failed_preparation(self) -> None:
        """
        Retry an interrupted preparation from pristine weights, without cloning
        an extra full model on every successful preparation.
        """
        if not getattr(self, "_preparation_failed", False):
            return
        logging.warning("Reloading model after interrupted inference preparation")
        self.clear_prepared_model_cache()
        self._numeric_runtimes = []
        # A failed device move or compiler setup may leave a large partial
        # model, including module/runtime cycles. Drop it before constructing
        # its replacement, just as the normal fast-path fallback does. A retry
        # after a failed checkpoint read may already have no model attribute.
        model = getattr(self, "model", None)
        release = getattr(
            getattr(model, "module", None), "release_inference_resources", None
        )
        if release is not None:
            release()
        del release, model
        if hasattr(self, "model"):
            del self.model
        gc.collect()
        template = getattr(self, "_mole_template", None)
        if template is not None:
            self.model = copy.deepcopy(template)
        else:
            self._load_model()
        # Keep the failed flag if loading raises, so a later retry cannot use
        # any partially reconstructed model or mistake it for a prepared one.
        self._preparation_failed = False
        self.lazy_model_intialized = False

    def _prepare_model(self, data: AtomicData) -> None:
        # Checkpoints are loaded on CPU. Preparing MOLE with an already-device-
        # resident batch would mix accelerator inputs and CPU weights; float64
        # inputs also break the head's FP32 expert contraction before predict()
        # gets a chance to cast them. Prepare from a private CPU copy at the
        # loaded model's precision, preserving the caller's batch and placement.
        # The final requested precision is applied after preparation, as before.
        if (
            self.inference_settings.mole_cache_size
            and self.inference_settings.merge_mole
            and not self.inference_settings.nitro
            and getattr(self, "_mole_template", None) is None
        ):
            self._mole_template = copy.deepcopy(self.model).cpu()
        dtype = next(
            (
                parameter.dtype
                for parameter in self.model.parameters()
                if parameter.is_floating_point()
            ),
            self.inference_settings.base_precision_dtype,
        )
        preparation_data = _copy_data_to_device(data, "cpu", dtype)
        # Model handles its own preparation (MOLE merge, eval mode, etc.).
        # CPU autocast must not permanently round the merged FP32 parameters.
        with torch.autocast("cpu", enabled=False):
            self.model.module.prepare_for_inference(
                preparation_data, self.inference_settings
            )
        # Preparation owns any metadata it retains. The extra complete CPU
        # input copy is no longer needed during approximation or device upload.
        del preparation_data
        # Inference differentiates outputs with respect to inputs, not weights.
        self.model.requires_grad_(False)

        self.model.to(self.inference_settings.base_precision_dtype)

        if self.inference_settings.series_b.enabled:
            self.model.module._series_b_manifest = prepare_series_b(
                self.model.module, self.inference_settings, self.device
            )
        self.model.module._prepared_series_b = self.inference_settings.series_b
        self.model.module._prepared_inference_settings = copy.deepcopy(
            self.inference_settings
        )

        self.move_to_device()
        self.model.module._inference_stream_guard = ModelStreamGuard(self.model)

        self._numeric_runtimes = configure_numeric_runtime(
            self.model.module.backbone, self.inference_settings
        )
        self.model.module._numeric_runtimes = self._numeric_runtimes

        # torch.compile is for the HydraModel; Nitro has its own kernels.
        if (
            self.inference_settings.compile
            and self.inference_settings.compile_scope == "model"
            and not self.inference_settings.nitro
        ):
            logging.warning(
                "Model is being compiled. This might take a while the first time."
            )
            # Dynamo configuration is process-global and may be shared with
            # other models/jobs. Keep the caller's compiler policy unchanged.
            self.model = torch.compile(
                self.model, dynamic=self.inference_settings.compile_dynamic
            )

        self.lazy_model_intialized = True
        cache = getattr(self, "_prepared_models", None)
        if cache is not None and self.inference_settings.merge_mole:
            key = self._mole_key(data)
            cache.put(key, self.model)
            self._active_mole_key = key
            self._active_model_signature = model_tensor_signature(self.model)

    def _run_inference(
        self, data: AtomicData, undo_refs: bool, *, nitro_geometry_key=None
    ) -> dict:
        """
        Execute model inference.
        """
        inference_context = (
            torch.no_grad()
            if self.model.module.backbone.regress_config.direct_forces
            else torch.enable_grad()
        )
        device_type = torch.device(getattr(self, "device", "cpu")).type
        if device_type == "xpu" and self.inference_settings.compile:
            from torch._inductor import config as inductor_config

            # Inductor's live setting can differ from its import-time env var;
            # Intel Triton also has a separate live knob/environment override.
            intel_knobs = getattr(
                getattr(sys.modules.get("triton"), "knobs", None), "intel", None
            )
            intel_fast_math = (
                bool(intel_knobs.fast_math)
                if intel_knobs is not None and hasattr(intel_knobs, "fast_math")
                else os.environ.get(
                    "TRITON_INTEL_FAST_MATH",
                    os.environ.get("TORCHINDUCTOR_USE_FAST_MATH", "0"),
                ).lower()
                in {"1", "true", "on", "yes"}
            )
            if inductor_config.use_fast_math or intel_fast_math:
                raise ValueError(
                    "Strict XPU compilation requires Inductor use_fast_math=False "
                    "and Intel Triton fast_math=False. The predictor does not change "
                    "these process-global settings."
                )
        stream_guard = getattr(self.model.module, "_inference_stream_guard", None)
        if stream_guard is not None:
            stream_guard.wait_and_record(self.model)
        requested = (
            data.get("_requested_properties", None) if hasattr(data, "get") else None
        )
        higher_order = (
            bool({"hessian", "hessian_vector_product"}.intersection(requested))
            if requested is not None
            else getattr(self.model.module.backbone.regress_config, "hessian", False)
        )
        for runtime in getattr(self, "_numeric_runtimes", ()):
            runtime.higher_order = higher_order
        inference_model = (
            getattr(self.model, "_orig_mod", self.model) if higher_order else self.model
        )
        # XPU's oneDNN precision control is separate from CUDA TF32 controls.
        # Strict XPU leaves it unchanged; B03 scopes and restores its opt-in flag.
        precision_context = nullcontext()
        if device_type == "cuda":
            precision_context = tf32_context_manager(self.inference_settings.tf32)
        elif device_type == "xpu":
            precision_context = tf32_context_manager(
                self.inference_settings.series_b.onednn_tf32, device_type="xpu"
            )
        # InferenceSettings owns precision on every device. An enclosing
        # library's autocast must not silently turn strict A inference into
        # BF16/FP16. Explicit approximate modules still choose their operands,
        # while model-owned AMP scopes and raw training APIs remain unchanged.
        autocast_context = (
            torch.autocast(device_type, enabled=False)
            if device_type in {"cpu", "cuda", "xpu"}
            or self.inference_settings.nitro
            or self.inference_settings.series_b.enabled
            else nullcontext()
        )
        from fairchem.core.models.uma.nn.approximate_ops import approximate_ops_context

        approximation_context = approximate_ops_context(
            self.inference_settings.series_b
        )
        with (
            inference_context,
            precision_context,
            autocast_context,
            approximation_context,
        ):
            if self.inference_settings.nitro and nitro_geometry_key is not None:
                output = inference_model(data, geometry_key=nitro_geometry_key)
            else:
                output = inference_model(data)
            predictions = self._process_outputs(data, output, undo_refs)

        if self.inference_settings.series_b.enabled:
            by_device = defaultdict(dict)
            for name, value in predictions.items():
                if isinstance(value, torch.Tensor) and value.is_floating_point():
                    by_device[value.device][name] = torch.isfinite(value).all()
            for checks in by_device.values():
                if not torch.stack(list(checks.values())).all():
                    name = next(name for name, ok in checks.items() if not ok)
                    raise FloatingPointError(f"Series B produced nonfinite {name}")

        if self.inference_settings.nitro and not self._nitro_announced:
            print(_NITRO_BANNER, file=sys.stderr, flush=True)
            self._nitro_announced = True
        return predictions

    @property
    def approximation_manifest(self) -> dict:
        """
        Return the applied approximation coverage after the first prediction.
        """
        with _predictor_state(self)[0]:
            return copy.deepcopy(
                getattr(self.model.module, "_series_b_manifest", {"enabled": False})
            )

    def _process_outputs(self, data: AtomicData, output: dict, undo_refs: bool) -> dict:
        """
        Denormalize and post-process model outputs.
        """
        pred_output = {}
        datasets = set(data.dataset)
        active_tasks = [
            task
            for task in self.model.module.tasks.values()
            if datasets.intersection(getattr(task, "datasets", datasets))
        ]

        def check_finite(task, value, prop, level):
            if not self.assert_on_nans:
                return
            selected = [
                dataset in getattr(task, "datasets", datasets)
                for dataset in data.dataset
            ]
            if not all(selected):
                mask = torch.tensor(selected, dtype=torch.bool, device=value.device)
                if level == "atom":
                    mask = mask[data.batch.to(value.device)]
                value = value[mask]
            assert torch.isfinite(
                value
            ).all(), f"NaNs/Infs found in prediction for task {task.name}.{prop}"

        for task in active_tasks:
            task_name = task.name
            requested = data.get("_requested_properties", None)
            if requested is not None and task.property not in requested:
                continue
            # A model may omit tasks for datasets outside the current batch.
            if task_name not in output:
                continue
            value = output[task_name][task.property]
            pred_output[task_name] = (
                value * task.normalizer.rmsd
                if getattr(task, "inference_only", False)
                and task.property in _AUXILIARY_LEVELS.keys() - {"embeddings"}
                else task.normalizer.denorm(value)
            )
            check_finite(task, pred_output[task_name], task.property, task.level)
            if undo_refs and task.element_references is not None:
                pred_output[task_name] = task.element_references.undo_refs(
                    data, pred_output[task_name]
                )
        requested = data.get("_requested_properties", None)
        for task in active_tasks:
            if task.property != "energy":
                continue
            for prop in _AUXILIARY_LEVELS:
                key = task.name.removesuffix("energy") + prop
                source = (
                    "embeddings" if prop == "embeddings" and key not in output else key
                )
                if key in pred_output or source not in output:
                    continue
                if prop != "hessian_vector_product" and (
                    requested is None or prop not in requested
                ):
                    continue
                value = output[source]
                if isinstance(value, dict):
                    value = value[prop]
                # Derivatives scale by rmsd only; the energy mean and element
                # reference constants have zero coordinate derivative.
                pred_output[key] = (
                    value if prop == "embeddings" else value * task.normalizer.rmsd
                )
                check_finite(task, pred_output[key], prop, _AUXILIARY_LEVELS[prop])
        # Conservative evaluation needs autograd internally for forces and
        # requested higher derivatives. Completed predictions must not retain
        # those forward graphs when callers save a trajectory of outputs.
        # Keep the training/direct-force contracts and raw model API unchanged.
        if (
            not self.model.training
            and not self.model.module.backbone.regress_config.direct_forces
        ):
            pred_output = {name: value.detach() for name, value in pred_output.items()}
        return pred_output


def move_tensors_to_cpu(data):
    """
    Recursively move all PyTorch tensors in a nested data structure to CPU.

    Args:
        data: Input data structure (dict, list, tuple, tensor, or other)

    Returns:
        Data structure with all tensors moved to CPU
    """
    if isinstance(data, torch.Tensor):
        return data.cpu()
    elif isinstance(data, dict):
        return {key: move_tensors_to_cpu(value) for key, value in data.items()}
    elif isinstance(data, list):
        return [move_tensors_to_cpu(item) for item in data]
    elif isinstance(data, tuple):
        return tuple(move_tensors_to_cpu(item) for item in data)
    else:
        # Return as-is for non-tensor types (str, int, float, etc.)
        return data


class MLIPWorkerLocal:
    _GEOMETRY = 0
    _REFRESH = 1
    _STOP = 2

    def __init__(
        self,
        worker_id: int,
        world_size: int,
        predictor_config: dict,
        master_port: int | None = None,
        master_address: str | None = None,
        gp_config: GraphParallelConfig | None = None,
    ):
        import ray

        self.worker_id = worker_id
        self.world_size = world_size
        self.predictor_config = predictor_config
        self.gp_config = gp_config
        self.master_address = (
            ray.util.get_node_ip_address() if master_address is None else master_address
        )
        self.master_port = get_free_port() if master_port is None else master_port
        self.is_setup = False
        self._owns_process_group = False
        self.last_received_atomic_data = None
        self._broadcast_group = None

    def get_master_address_and_port(self):
        return (self.master_address, self.master_port)

    def get_device_for_local_rank(self):
        return get_device_for_local_rank()

    @staticmethod
    def _cuda_device_uuid():
        value = getattr(torch.cuda.get_device_properties(0), "uuid", None)
        if value is None or not str(value).strip():
            raise RuntimeError(
                "Cannot verify rank-zero CUDA assignment: this PyTorch build "
                "does not expose the CUDA device UUID"
            )
        return str(value)

    def get_cuda_placement(self):
        import ray

        return {
            "node_id": ray.get_runtime_context().get_node_id(),
            "device_uuid": self._cuda_device_uuid(),
        }

    def _distributed_setup(
        self,
    ):
        # initialize distributed environment
        # TODO, this won't work for multi-node, need to fix master addr
        import ray

        logging.info(f"Initializing worker {self.worker_id}...")
        setup_env_local_multi_gpu(self.worker_id, self.master_port, self.master_address)

        device_type = torch.device(self.predictor_config.get("device", "cpu")).type
        if device_type not in {"cpu", "cuda"}:
            raise ValueError("Parallel workers require CPU or CUDA devices")
        # Ray assigns one visible GPU to each remote actor. Never forward an
        # ordinal from the driver's device namespace into that actor.
        self.predictor_config = {**self.predictor_config, "device": device_type}
        assign_device_for_local_rank(device_type == "cpu", 0)
        backend = "gloo" if device_type == "cpu" else "nccl"
        dist.init_process_group(
            backend=backend,
            rank=self.worker_id,
            world_size=self.world_size,
        )
        # The communicator already belongs to us even if subsequent model or
        # graph-parallel initialization fails.
        self._owns_process_group = True
        if self.gp_config is not None:
            gp_utils.setup_graph_parallel_groups(self.world_size, backend)
            gp_utils.set_gp_config(self.gp_config)
        self.predict_unit = hydra.utils.instantiate(self.predictor_config)
        self.device = get_device_for_local_rank()
        logging.info(
            f"Worker {self.worker_id}, gpu_id: {ray.get_gpu_ids()}, loaded predict unit: {self.predict_unit}, "
            f"on port {self.master_port}, with device: {self.device}, config: {self.predictor_config}"
        )
        self.is_setup = True

    def predict(
        self, data: AtomicData, use_nccl: bool = False
    ) -> dict[str, torch.tensor] | None:
        if not self.is_setup:
            self._distributed_setup()
        if use_nccl and self._broadcast_group is None:
            # Keep control messages on CPU, avoiding a CUDA scalar readback.
            self._broadcast_group = (
                dist.group.WORLD
                if dist.get_backend() == "gloo"
                else dist.new_group(backend="gloo")
            )

        if self.worker_id != 0 and use_nccl:
            self.last_received_atomic_data = data.clone().to(self.device)
            self.last_received_atomic_data.pos = (
                self.last_received_atomic_data.pos.contiguous()
            )
            self.last_received_atomic_data.cell = (
                self.last_received_atomic_data.cell.contiguous()
            )
            command = torch.empty(1, dtype=torch.int64, device="cpu")
            try:
                self.predict_unit.predict(self.last_received_atomic_data)
                while True:
                    dist.broadcast(command, src=0, group=self._broadcast_group)
                    if command.item() == self._STOP:
                        break
                    if command.item() == self._REFRESH:
                        payload = [None]
                        dist.broadcast_object_list(
                            payload, src=0, group=self._broadcast_group
                        )
                        # Only rank zero's internally serialized request arrives
                        # here, through the trusted distributed process group.
                        self.last_received_atomic_data = pickle.loads(payload[0]).to(
                            self.device
                        )
                        self.last_received_atomic_data.pos = (
                            self.last_received_atomic_data.pos.contiguous()
                        )
                        self.last_received_atomic_data.cell = (
                            self.last_received_atomic_data.cell.contiguous()
                        )
                    elif command.item() == self._GEOMETRY:
                        dist.broadcast(self.last_received_atomic_data.pos, src=0)
                        dist.broadcast(self.last_received_atomic_data.cell, src=0)
                    else:
                        raise RuntimeError("Unknown parallel inference command")
                    self.predict_unit.predict(self.last_received_atomic_data)
            finally:
                self.last_received_atomic_data = None
            return None

        out = self.predict_unit.predict(data)
        return move_tensors_to_cpu(out) if self.worker_id == 0 else None


def __getattr__(name):
    if name == "ray":
        import ray

        return ray
    if name == "MLIPWorker":
        if not ray_installed:
            raise ImportError("MLIPWorker requires ray[serve]")
        import ray

        worker = ray.remote(MLIPWorkerLocal)
        globals()[name] = worker
        return worker
    raise AttributeError(name)


def get_app_handle_with_retry(*args, **kwargs):
    from fairchem.core.components.serve_utils import (
        get_app_handle_with_retry as get_handle,
    )

    return get_handle(*args, **kwargs)


class ParallelMLIPPredictUnit(MLIPPredictUnitProtocol):
    """
    Parallel inference with Ray-owned device allocation.

    ``device`` selects CPU or CUDA; an explicit CUDA ordinal does not pin a
    physical GPU. Rank zero runs in the driver process on its logical CUDA 0.
    CUDA construction therefore requires the reservation actor to have the
    same node and GPU UUID as driver CUDA 0; ambiguous placements are rejected.
    """

    @requires(ray_installed, message="Requires `ray[serve]` to be installed")
    def __init__(
        self,
        inference_model_path: str,
        device: str = "cpu",
        overrides: dict | None = None,
        inference_settings: InferenceSettings | None = None,
        seed: int = 41,
        atom_refs: dict | None = None,
        form_elem_refs: dict | None = None,
        assert_on_nans: bool = False,
        num_workers: int = 1,
        num_workers_per_node: int = 8,
        log_level: int = logging.INFO,
        gp_config: GraphParallelConfig | None = None,
    ):
        import ray

        super().__init__()

        device_type = parse_device(device).type
        if device_type == "xpu":
            raise ValueError("ParallelMLIPPredictUnit does not support XPU devices.")
        if device_type not in {"cpu", "cuda"}:
            raise ValueError("ParallelMLIPPredictUnit requires CPU or CUDA devices")
        # In parallel mode the requested device selects the backend; Ray owns
        # per-worker ordinal allocation and CUDA_VISIBLE_DEVICES mapping.
        device = device_type

        if inference_settings is not None and inference_settings.series_b.enabled:
            raise ValueError(
                "Series B currently requires independent single-worker predictors"
            )

        gp_config = gp_utils.resolve_gp_config_for_workers(gp_config, num_workers)

        if inference_settings is not None and inference_settings.nitro:
            without_nitro = dataclasses.replace(inference_settings, nitro=False)
            change = _describe_settings_change(
                inference_settings, without_nitro, device
            )
            logging.warning(
                "UMA Nitro does not support multi-worker or graph-parallel "
                f"inference. {change}"
            )
            inference_settings = without_nitro

        _mlip_pred_unit = MLIPPredictUnit(
            inference_model_path=inference_model_path,
            device="cpu",
            overrides=overrides,
            inference_settings=inference_settings,
            seed=seed,
            atom_refs=atom_refs,
            form_elem_refs=form_elem_refs,
        )
        if inference_settings is None:
            inference_settings = InferenceSettings()
        self.inference_settings = inference_settings
        self._dataset_to_tasks = copy.deepcopy(_mlip_pred_unit.dataset_to_tasks)
        self.supports_single_atoms = bool(
            getattr(_mlip_pred_unit.model.module, "supports_single_atoms", True)
        )
        self.graph_settings = getattr(_mlip_pred_unit, "graph_settings", {})
        self._validate_atoms_data_fn = self._capture_validator(
            _mlip_pred_unit.model.module
        )
        del _mlip_pred_unit

        predict_unit_config = {
            "_target_": "fairchem.core.units.mlip_unit.predict.MLIPPredictUnit",
            "inference_model_path": inference_model_path,
            "device": device,
            "overrides": overrides,
            "inference_settings": inference_settings.to_omegaconf(),
            "seed": seed,
            "atom_refs": atom_refs,
            "form_elem_refs": form_elem_refs,
            "assert_on_nans": assert_on_nans,
        }

        logging.basicConfig(
            level=log_level,
            force=True,
            stream=sys.stdout,
            format="%(asctime)s %(levelname)s [%(processName)s] %(name)s: %(message)s",
        )
        # Optional: keep Ray/uvicorn chatty logs in check
        logging.getLogger("ray").setLevel(log_level)
        logging.getLogger("uvicorn").setLevel(log_level)
        if not ray.is_initialized():
            # in CI environment, we want to control the number of CPUs allocated to limit the pool of IDLE ray workers
            if os.environ.get("CI"):
                logging.info(
                    f"CI environment detected, initializing ray with limited CPUs: {num_workers_per_node}"
                )
                ray.init(
                    logging_level=log_level,
                    num_cpus=num_workers_per_node,
                    runtime_env={
                        "env_vars": {"RAY_DEBUG": "1"},
                    },
                )
            else:
                ray.init(logging_level=log_level)

        self.atomic_data_on_device = None
        self._input_snapshot = None
        # MOLE can fall back after a metadata change. Worker RPCs still listen
        # for broadcasts, so transport must remain independent of model settings.
        self._use_broadcast = self.inference_settings.merge_mole
        self._broadcast_command = torch.empty(1, dtype=torch.int64, device="cpu")
        self._worker_futures = []
        self._closed = False
        self._resources_released = False
        self._prediction_lock = threading.RLock()
        self._placement_groups = []
        self._rank0_reservation = None
        self.workers = []
        self.local_rank0 = None
        try:
            self._start_workers(
                num_workers,
                num_workers_per_node,
                predict_unit_config,
                device,
                gp_config,
            )
        except BaseException:
            self._closed = True
            try:
                self.close()
            except Exception:
                logging.exception("Unable to finish parallel predictor startup cleanup")
            raise

    def _start_workers(
        self, num_workers, num_workers_per_node, predict_unit_config, device, gp_config
    ):
        import ray
        from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

        worker_type = sys.modules[__name__].MLIPWorker

        num_nodes = math.ceil(num_workers / num_workers_per_node)
        num_workers_on_node_array = [num_workers_per_node] * num_nodes
        if num_workers % num_workers_per_node > 0:
            num_workers_on_node_array[-1] = num_workers % num_workers_per_node
        logging.info(
            f"Creating placement groups with {num_workers_on_node_array} workers on {device}"
        )

        # first create one placement group for each node
        num_gpu_per_worker = 1 if device == "cuda" else 0
        placement_groups = self._placement_groups
        for workers in num_workers_on_node_array:
            bundle = {"CPU": workers}
            if device == "cuda":
                bundle["GPU"] = workers
            pg = ray.util.placement_group([bundle], strategy="STRICT_PACK")
            placement_groups.append(pg)
        ray.get([pg.ready() for pg in placement_groups])
        self._placement_groups = placement_groups

        # Need to still place worker to occupy space, otherwise ray double books this GPU
        rank0_worker = worker_type.options(
            num_gpus=num_gpu_per_worker,
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=placement_groups[0],
                placement_group_bundle_index=0,  # Use the first (and only) bundle in the PG
                placement_group_capture_child_tasks=True,  # Ensure child tasks also run in this PG
            ),
        ).remote(0, num_workers, predict_unit_config, gp_config=gp_config)

        self._rank0_reservation = rank0_worker
        if device == "cuda":
            placement = ray.get(rank0_worker.get_cuda_placement.remote())
            node_id = ray.get_runtime_context().get_node_id()
            if not node_id or placement.get("node_id") != node_id:
                raise RuntimeError(
                    "Rank-zero CUDA reservation is not on the driver node; "
                    "parallel inference cannot safely use this placement"
                )
            if placement.get("device_uuid") != MLIPWorkerLocal._cuda_device_uuid():
                raise RuntimeError(
                    "Rank-zero CUDA reservation does not match driver logical CUDA 0; "
                    "parallel inference cannot safely use this placement"
                )
        local_gpu_or_cpu = ray.get(rank0_worker.get_device_for_local_rank.remote())
        os.environ[CURRENT_DEVICE_TYPE_STR] = local_gpu_or_cpu

        self.workers = []
        self.local_rank0 = MLIPWorkerLocal(
            worker_id=0,
            world_size=num_workers,
            predictor_config=predict_unit_config,
            gp_config=gp_config,
        )
        master_addr, master_port = self.local_rank0.get_master_address_and_port()
        logging.info(f"Started rank0 on {master_addr}:{master_port}")

        # next place all ranks in order and pack them on placement groups
        # ie: rank0-7 -> placement group 0, 8->15 -> placement group 1 etc.
        worker_id = 0
        for pg_idx, pg in enumerate(placement_groups):
            workers = num_workers_on_node_array[pg_idx]
            logging.info(
                f"Launching workers for placement group {pg_idx} (Node {pg_idx}), workers={workers}"
            )

            for i in range(workers):
                # skip the first one because it's already been initialized above
                if pg_idx == 0 and i == 0:
                    worker_id += 1
                    continue
                # Each actor requests 1 worker worth of resources and uses the specific placement group
                actor = worker_type.options(
                    num_gpus=num_gpu_per_worker,
                    scheduling_strategy=PlacementGroupSchedulingStrategy(
                        placement_group=pg,
                        placement_group_bundle_index=0,  # Use the first (and only) bundle in the PG
                        placement_group_capture_child_tasks=True,  # Ensure child tasks also run in this PG
                    ),
                ).remote(
                    worker_id,
                    num_workers,
                    predict_unit_config,
                    master_port,
                    master_addr,
                    gp_config=gp_config,
                )
                self.workers.append(actor)
                worker_id += 1

    @staticmethod
    def _capture_validator(model):
        # UMA's standard validator delegates to a stateless function. Keeping
        # its bound method would retain an extra, full CPU model in rank zero.
        # Preserve custom validators which may depend on model/backbone state.
        from fairchem.core.models.base import HydraInterfaceMixin
        from fairchem.core.models.uma.escn_md import eSCNMDBackbone
        from fairchem.core.units.mlip_unit.api.inference import validate_uma_atoms_data

        validator = model.validate_atoms_data
        backbone_validator = getattr(
            getattr(model, "backbone", None), "validate_atoms_data", None
        )
        if (
            getattr(validator, "__func__", None)
            is HydraInterfaceMixin.validate_atoms_data
            and getattr(backbone_validator, "__func__", None)
            is eSCNMDBackbone.validate_atoms_data
        ):
            return validate_uma_atoms_data
        return validator

    @staticmethod
    def _same_metadata(current, previous, seen=None) -> bool:
        if type(current) is not type(previous):
            return False
        if torch.is_tensor(current):
            return (
                current.layout == previous.layout == torch.strided
                and current.dtype == previous.dtype
                and torch.equal(current.detach().cpu(), previous)
            )
        if isinstance(current, np.ndarray):
            return current.dtype == previous.dtype and np.array_equal(current, previous)
        if isinstance(current, (str, bytes, int, float, bool, type(None))):
            return current == previous
        if not isinstance(current, (dict, list, tuple)):
            # Unknown metadata must take the full refresh path; arbitrary
            # __eq__ methods need not return a bool or observe internal changes.
            return False
        seen = set() if seen is None else seen
        pair = (id(current), id(previous))
        if pair in seen:
            return True
        seen.add(pair)
        if isinstance(current, dict):
            return current.keys() == previous.keys() and all(
                ParallelMLIPPredictUnit._same_metadata(value, previous[key], seen)
                for key, value in current.items()
            )
        return len(current) == len(previous) and all(
            ParallelMLIPPredictUnit._same_metadata(value, old, seen)
            for value, old in zip(current, previous)
        )

    @staticmethod
    def _geometry_signature(value):
        return (value.shape, value.dtype, value.layout)

    def _can_reuse_geometry_buffers(self, data: AtomicData) -> bool:
        snapshot = self._input_snapshot
        if snapshot is None or data.keys() != snapshot.keys():
            return False
        return all(
            self._geometry_signature(value) == snapshot[key]
            if key in ("pos", "cell")
            else self._same_metadata(value, snapshot[key])
            for key, value in data
        )

    def _check_stream_workers(self):
        import ray

        if not self._worker_futures:
            return
        ready, _ = ray.wait(self._worker_futures, num_returns=1, timeout=0)
        if ready:
            ray.get(ready)  # Propagate a worker failure before starting a collective.
            raise RuntimeError("A parallel inference worker stopped unexpectedly")

    def predict(self, data: AtomicData) -> dict[str, torch.tensor]:
        with self._prediction_lock:
            return self._predict(data)

    def _predict(self, data: AtomicData) -> dict[str, torch.tensor]:
        import ray

        if self._closed:
            raise RuntimeError(
                "Parallel predictor is closed; construct a new predictor"
            )
        starting = self.atomic_data_on_device is None
        refresh = not self._use_broadcast or not self._can_reuse_geometry_buffers(data)
        # Clone, validate, transfer and serialize before announcing any update.
        # Invalid inputs leave peers waiting for the next valid request.
        if refresh:
            data.validate()
            request = _clone_tensor_tree(
                data, tensor_transform=lambda value: value.detach().cpu().clone()
            )
            request.pos = request.pos.contiguous()
            request.cell = request.cell.contiguous()
            snapshot = (
                {
                    key: self._geometry_signature(value)
                    if key in ("pos", "cell")
                    else value
                    for key, value in request
                }
                if self._use_broadcast
                else None
            )
            # Validate broadcast metadata serialization before even the first
            # request, so later refreshes support the same metadata. RPC mode
            # uses Ray's object store and never consumes this control payload.
            if self._use_broadcast:
                payload = pickle.dumps(request, protocol=pickle.HIGHEST_PROTOCOL)
            prepared = request.clone()
            if self.local_rank0.is_setup:
                prepared.to(self.local_rank0.device)
        else:
            if (
                not torch.isfinite(data.pos).all()
                or not torch.isfinite(data.cell).all()
            ):
                raise ValueError("Atomic positions and cell must contain finite values")
            pos = data.pos.detach().to(self.local_rank0.device, copy=True).contiguous()
            cell = (
                data.cell.detach().to(self.local_rank0.device, copy=True).contiguous()
            )

        try:
            if self._use_broadcast and not starting:
                self._check_stream_workers()
                command = (
                    MLIPWorkerLocal._REFRESH if refresh else MLIPWorkerLocal._GEOMETRY
                )
                self._broadcast_command.fill_(command)
                dist.broadcast(
                    self._broadcast_command,
                    src=0,
                    group=self.local_rank0._broadcast_group,
                )
                if refresh:
                    dist.broadcast_object_list(
                        [payload], src=0, group=self.local_rank0._broadcast_group
                    )
                else:
                    dist.broadcast(pos, src=0)
                    dist.broadcast(cell, src=0)
            else:
                data_ref = ray.put(request)
                self._worker_futures = [
                    worker.predict.remote(data_ref, use_nccl=self._use_broadcast)
                    for worker in self.workers
                ]
            if refresh:
                self.atomic_data_on_device = prepared
                self._input_snapshot = snapshot if self._use_broadcast else None
            else:
                self.atomic_data_on_device.pos = pos
                self.atomic_data_on_device.cell = cell
            predictions = self.local_rank0.predict(
                self.atomic_data_on_device, use_nccl=self._use_broadcast
            )
            if not self._use_broadcast:
                ray.get(self._worker_futures)
                self._worker_futures = []
            self.inference_settings = self.local_rank0.predict_unit.inference_settings
            return predictions
        except BaseException:
            # A collective/model failure can leave ranks at different points.
            # Do not reuse that communicator or silently return partial results.
            self._closed = True
            try:
                self.close()
            except Exception:
                logging.exception("Unable to finish parallel predictor cleanup")
            raise

    def close(self) -> None:
        """
        Stop streaming workers and release this predictor's distributed resources.
        """
        import ray

        with self._prediction_lock:
            if self._resources_released:
                return
            try:
                if (
                    not self._closed
                    and self._use_broadcast
                    and self.atomic_data_on_device is not None
                ):
                    self._check_stream_workers()
                    self._broadcast_command.fill_(MLIPWorkerLocal._STOP)
                    dist.broadcast(
                        self._broadcast_command,
                        src=0,
                        group=self.local_rank0._broadcast_group,
                    )
                    ray.get(self._worker_futures, timeout=30)
            finally:
                self._closed = True
                self._resources_released = True
                self.atomic_data_on_device = None
                self._input_snapshot = None
                self._worker_futures = []
                self._validate_atoms_data_fn = None
                errors = []
                for worker in [*self.workers, self._rank0_reservation]:
                    if worker is None:
                        continue
                    try:
                        ray.kill(worker, no_restart=True)
                    except BaseException as error:
                        errors.append(error)
                for group in self._placement_groups:
                    try:
                        ray.util.remove_placement_group(group)
                    except BaseException as error:
                        errors.append(error)
                if self.local_rank0 is not None and (
                    self.local_rank0.is_setup or self.local_rank0._owns_process_group
                ):
                    if gp_utils.initialized() or self.local_rank0.gp_config is not None:
                        try:
                            gp_utils.cleanup_gp()
                        except BaseException as error:
                            errors.append(error)
                    try:
                        if dist.is_initialized():
                            dist.destroy_process_group()
                    except BaseException as error:
                        errors.append(error)
                    finally:
                        self.local_rank0.predict_unit = None
                        self.local_rank0.is_setup = False
                        self.local_rank0._owns_process_group = dist.is_initialized()
                if errors:
                    self._resources_released = False
                    if any(not isinstance(error, Exception) for error in errors):
                        # Cancellation must not skip later resource releases or
                        # be converted to an ordinary RuntimeError afterward.
                        if len(errors) == 1:
                            raise errors[0]
                        raise BaseExceptionGroup(
                            "Parallel predictor resource cleanup failed", errors
                        )
                    raise RuntimeError(
                        "Parallel predictor resource cleanup failed"
                    ) from errors[0]

    def validate_atoms_data(self, atoms: Atoms, task_name: str) -> None:
        """
        Validate and set defaults for calculator input data.

        Delegates to the model's validate_atoms_data captured at init time.
        """
        if self._closed:
            raise RuntimeError(
                "Parallel predictor is closed; construct a new predictor"
            )
        self._validate_atoms_data_fn(atoms, task_name)

    @property
    def dataset_to_tasks(self) -> dict[str, list]:
        return self._dataset_to_tasks


_DEFAULT_BATCH_SERVER_TIMEOUT_S = 600.0


def _resolve_batch_server_timeout() -> float | None:
    """Read ``FAIRCHEM_BATCH_SERVER_TIMEOUT_S`` once per construction.

    Returns the float seconds to pass as ``DeploymentResponse.result``'s
    ``timeout_s`` (Ray Serve's blocking wait kwarg). ``"none"`` /
    ``"0"`` / negative values disable the bound. Malformed values fall
    back to the default with a warning so a typo can't silently revert
    to an indefinite wait.
    """
    raw = os.environ.get("FAIRCHEM_BATCH_SERVER_TIMEOUT_S")
    if raw is None:
        return _DEFAULT_BATCH_SERVER_TIMEOUT_S
    cleaned = raw.strip().lower()
    if cleaned in ("none", ""):
        return None
    try:
        val = float(cleaned)
    except ValueError:
        logging.warning(
            "FAIRCHEM_BATCH_SERVER_TIMEOUT_S=%r is not a number; "
            "falling back to default %.1fs.",
            raw,
            _DEFAULT_BATCH_SERVER_TIMEOUT_S,
        )
        return _DEFAULT_BATCH_SERVER_TIMEOUT_S
    if val <= 0:
        return None
    return val


class BatchServerPredictUnit(MLIPPredictUnitProtocol):
    """
    PredictUnit wrapper that uses Ray Serve for batched inference.

    This provides a clean interface compatible with MLIPPredictUnitProtocol
    while leveraging Ray Serve's batching capabilities under the hood.

    Works with both ``BatchPredictServer`` (single model) and
    ``MultiplexedBatchPredictServer`` (on-demand model loading). For
    multiplexed deployments, pass a ``ModelSpec`` to
    ``from_deployment_connection_info``. Its deterministic ``model_id`` is
    bound to the Ray Serve handle for replica-affinity routing, while the
    complete spec travels with every request.

    Can be constructed directly with a server handle, or via
    ``from_deployment_connection_info`` to connect to an already-running deployment.

    Every blocking ``.result()`` on a Ray Serve future is bounded by a
    per-call timeout sourced from the ``FAIRCHEM_BATCH_SERVER_TIMEOUT_S``
    environment variable (default ``600.0`` seconds). A wedged handle
    or unresponsive replica surfaces as a clean ``TimeoutError`` instead
    of an indefinite hang.  Use the env var to override; set to a
    floating-point number of seconds, or to ``"none"`` / ``"0"`` to
    disable the timeout entirely.
    """

    # Ray Serve batches independent single-system requests on the server.
    requires_single_system = True
    _handle_cache: ClassVar[dict[str, DeploymentHandle]] = {}

    @requires(ray_installed, message="Requires `ray[serve]` to be installed")
    def __init__(
        self,
        server_handle: DeploymentHandle,
        model_spec: ModelSpec | None = None,
    ):
        """
        Args:
            server_handle: Ray Serve deployment handle for a
                ``BatchPredictServer`` or ``MultiplexedBatchPredictServer``.
            model_spec: Typed model configuration for a multiplexed deployment.
                Its derived ``model_id`` is bound to the handle for routing, and
                the full spec is sent with each remote call.
        """
        self._request_timeout_s = _resolve_batch_server_timeout()
        if model_spec is not None:
            if not isinstance(model_spec, ModelSpec):
                raise TypeError(
                    f"model_spec must be a ModelSpec, got {type(model_spec).__name__}"
                )
            if not server_handle.is_multiplexed.remote().result(
                timeout_s=self._request_timeout_s
            ):
                raise ValueError(
                    f"model_spec={model_spec!r} was provided but the deployment "
                    "is not a multiplexed server. Use "
                    "MultiplexedBatchPredictServer or remove the model_spec argument."
                )
            server_handle = server_handle.options(
                multiplexed_model_id=model_spec.model_id
            )
        self.server_handle = server_handle
        self._model_spec = model_spec
        # Keep one value-based validation result. Array/tensor metadata
        # bypasses the cache because external writes can occur.
        self._validated_info = None
        # Per-call ``.result()`` timeout (seconds). Sourced from
        # ``FAIRCHEM_BATCH_SERVER_TIMEOUT_S`` so callers can override
        # without code changes (tests can shrink it to fail fast;
        # users on slow CPUs can lengthen it). ``None`` disables the
        # bound entirely so behavior matches the pre-timeout default
        # if someone needs it.

    @property
    def model_spec(self) -> ModelSpec | None:
        """The model configuration sent to a multiplexed deployment."""
        return self._model_spec

    @property
    def multiplexed_model_id(self) -> str | None:
        """The identity token derived from ``model_spec`` for Serve routing."""
        return self._model_spec.model_id if self._model_spec is not None else None

    @classmethod
    def from_deployment_connection_info(
        cls,
        deployment_name: str = "predict-server",
        ray_address: str | None = None,
        namespace: str | None = None,
        model_spec: ModelSpec | None = None,
    ) -> BatchServerPredictUnit:
        """
        Connect to an already-running server by deployment name.

        Args:
            deployment_name: Name of the Ray Serve application.
            ray_address: Ray client address (e.g. ``ray://host:10001``).
                Falls back to ``RAY_ADDRESS`` env var. If *None* and env var
                is unset, assumes Ray is already initialised locally.
            namespace: Ray namespace. Falls back to
                ``RAY_NAMESPACE_SERVE_FAIRCHEM`` env var.
            model_spec: Typed model configuration for a multiplexed deployment.

        Returns:
            A ``BatchServerPredictUnit`` connected to the remote deployment.
        """
        import ray

        if ray_address is None:
            ray_address = os.environ.get("RAY_ADDRESS")
        if namespace is None:
            namespace = os.environ.get("RAY_NAMESPACE_SERVE_FAIRCHEM")

        cache_key = f"{ray_address}|{namespace}|{deployment_name}"
        if cache_key not in cls._handle_cache:
            if ray_address and not ray.is_initialized():
                ray.init(ray_address, namespace=namespace)

            handle = get_app_handle_with_retry(deployment_name)
            cls._handle_cache[cache_key] = handle

        return cls(
            cls._handle_cache[cache_key],
            model_spec=model_spec,
        )

    def predict(self, data: AtomicData, undo_element_references: bool = True) -> dict:
        """
        Args:
            data: AtomicData object (single system)
            undo_element_references: Whether to undo element references

        Returns:
            Prediction dictionary
        """
        result = self.server_handle.remote(
            data,
            spec=self._model_spec,
            undo_element_references=undo_element_references,
        ).result(timeout_s=self._request_timeout_s)
        return result

    def validate_atoms_data(self, atoms: Atoms, task_name: str) -> None:
        """
        Validate and set defaults for calculator input data.

        Delegates to the server's predict unit so that validation is
        model-specific rather than hardcoded.  The server runs
        ``predict_unit.validate_atoms_data`` on a stub ``Atoms`` and
        returns the mutated ``atoms.info`` dict which is applied locally.

        A fresh ASE geometry may carry the same task and metadata. Reapply
        the cached defaults to that geometry. Changed values and array
        metadata are revalidated on the server.
        """
        snapshot = _validation_info_snapshot(atoms.info)
        cached = self._validated_info
        if snapshot is not None and cached is not None and cached[0] == task_name:
            _, previous, normalized, updates = cached
            if snapshot == normalized:
                return
            if snapshot == previous:
                atoms.info.update(copy.deepcopy(updates))
                return
        updated_info = self.server_handle.validate_atoms_data.remote(
            copy.deepcopy(atoms.info), task_name, spec=self._model_spec
        ).result(timeout_s=self._request_timeout_s)
        # The server returns a full dictionary. Preserve the caller's existing
        # nested objects when validation only added defaults to other fields.
        updates = updated_info
        if snapshot is not None:
            updates = {
                key: value
                for key, value in updated_info.items()
                if key not in atoms.info
                or _validation_info_snapshot(value)
                != _validation_info_snapshot(atoms.info[key])
            }
        atoms.info.update(copy.deepcopy(updates))
        normalized = _validation_info_snapshot(atoms.info)
        self._validated_info = (
            (task_name, snapshot, normalized, copy.deepcopy(updates))
            if snapshot is not None and normalized is not None
            else None
        )

    @cached_property
    def graph_settings(self):
        return self.server_handle.get_predict_unit_attribute.remote(
            "graph_settings", spec=self._model_spec
        ).result(timeout_s=self._request_timeout_s)

    @cached_property
    def dataset_to_tasks(self) -> dict:
        return self.server_handle.get_predict_unit_attribute.remote(
            "dataset_to_tasks", spec=self._model_spec
        ).result(timeout_s=self._request_timeout_s)

    @cached_property
    def atom_refs(self) -> dict | None:
        return self.server_handle.get_predict_unit_attribute.remote(
            "atom_refs", spec=self._model_spec
        ).result(timeout_s=self._request_timeout_s)

    @cached_property
    def inference_settings(self) -> InferenceSettings:
        return self.server_handle.get_predict_unit_attribute.remote(
            "inference_settings", spec=self._model_spec
        ).result(timeout_s=self._request_timeout_s)

    @cached_property
    def form_elem_refs(self) -> dict:
        return self.server_handle.get_predict_unit_attribute.remote(
            "form_elem_refs", spec=self._model_spec
        ).result(timeout_s=self._request_timeout_s)
