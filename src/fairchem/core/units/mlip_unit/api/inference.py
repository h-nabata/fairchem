"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the LICENSE
file in the root directory of this source tree.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass, field, replace
from numbers import Integral, Real

import torch  # - needed at runtime for dataclass field type resolution

from fairchem.core.common.spin import resolve_spin_multiplicity
from fairchem.core.common.utils import StrEnum
from fairchem.core.units.mlip_unit.api.series_b import SeriesBSettings


class UMATask(StrEnum):
    OMOL = "omol"
    OMAT = "omat"
    ODAC = "odac"
    OC20 = "oc20"
    OC25 = "oc25"
    OMC = "omc"


CHARGE_RANGE = [-100, 100]
SPIN_RANGE = [0, 100]
DEFAULT_CHARGE = 0
DEFAULT_SPIN_OMOL = 1
DEFAULT_SPIN = 0

ALLOWED_DTYPES = [torch.float32, torch.float64]


class MergeMoleConsistencyError(ValueError):
    """Raised when input data is incompatible with an already merged MOLE model."""


# The released checkpoint nitro mode is for, and the model_id of every checkpoint
# it accepts: uma_nitro's MD5 allowlist also admits fine-tunes of uma-s-1p2p1,
# which keep this model_id.
NITRO_CHECKPOINT = "uma-s-1p2p1"
NITRO_MODEL_ID = "UMA-S-1.2.1"


class UMANitroNotSupportedError(RuntimeError):
    """
    Raised when a request is outside what UMA Nitro supports.

    The predict unit warns and runs the same settings with nitro turned off
    (multigpu, for the default and nitro presets); any other exception from Nitro
    propagates.
    """


def validate_uma_atoms_data(atoms, task_name: str, logger=None) -> None:
    """
    Validate UMA charge and spin metadata and apply task-specific defaults.

    Sets default values for charge and spin in atoms.info and validates
    they are within acceptable ranges.

    Args:
        atoms: ASE Atoms object
        task_name: Task name (e.g., "omol", "omat")
        logger: Optional logger for warnings. If None, uses Python logging module.
    """
    import logging as log_module

    import numpy as np

    _logger = logger if logger is not None else log_module

    # Set charge defaults
    if "charge" not in atoms.info:
        if task_name == UMATask.OMOL.value:
            _logger.warning(
                "task_name='omol' detected, but charge is not set in atoms.info. "
                "Defaulting to charge=0. Ensure charge is an integer representing "
                "the total charge on the system and is within the range -100 to 100."
            )
        atoms.info["charge"] = DEFAULT_CHARGE

    # Set spin defaults (OMOL uses spin=1, others use spin=0)
    spin = resolve_spin_multiplicity(atoms.info)
    if spin is None:
        if task_name == UMATask.OMOL.value:
            spin = DEFAULT_SPIN_OMOL
            _logger.warning(
                "task_name='omol' detected, but spin multiplicity is not set in "
                "atoms.info. Defaulting to spin=1 (singlet). Set "
                "spin_multiplicity to the integer multiplicity 2S+1."
            )
        else:
            spin = DEFAULT_SPIN
        atoms.info["spin"] = spin

    # Validate charge range
    charge = atoms.info["charge"]
    if isinstance(charge, (bool, np.bool_)) or not isinstance(
        charge, (int, np.integer)
    ):
        raise TypeError(
            f"Invalid type for charge: {type(charge)}. "
            "Charge must be an integer representing the total charge on the system."
        )
    if not (CHARGE_RANGE[0] <= charge <= CHARGE_RANGE[1]):
        raise ValueError(
            f"Invalid value for charge: {charge}. "
            f"Charge must be within the range {CHARGE_RANGE[0]} to {CHARGE_RANGE[1]}."
        )

    # Validate spin range
    if not (SPIN_RANGE[0] <= spin <= SPIN_RANGE[1]):
        raise ValueError(
            f"Invalid value for spin: {spin}. "
            f"Spin must be within the range {SPIN_RANGE[0]} to {SPIN_RANGE[1]}."
        )


@dataclass
class MLIPInferenceCheckpoint:
    # contains original config that trained the model
    model_config: dict

    # the model state dict
    model_state_dict: dict

    # the ema state dict, used for inference
    ema_state_dict: dict

    # the config containing information about "tasks", a task contains
    # things like normalizers and element references and tells the model
    # how to produce the correct outputs
    tasks_config: dict


def validate_checkpoint_chunk_size(size: int | None) -> int | None:
    """Return a Python integer accepted by Tensor.split on the edge axis."""
    if size is None:
        return None
    if (
        isinstance(size, bool)
        or not isinstance(size, Integral)
        or not 1 <= int(size) <= torch.iinfo(torch.int64).max
    ):
        raise ValueError(
            "activation_checkpoint_chunk_size must be a positive integer in the int64 range"
        )
    return int(size)


@dataclass
class InferenceSettings:
    # Flag to enable or disable the use of tf32 data type for inference.
    # TF32 will slightly reduce accuracy compared to FP32 but will still
    # keep energy conservation in most cases. The predictor warns when it runs
    # in a reduced-precision mode (tf32 or nitro).
    tf32: bool = False

    # Flag to enable or disable activation checkpointing during
    # inference. This will dramatically decrease the memory footprint
    # especially for large number of atoms (i.e. 10k+) at a slight cost to
    # inference speed.
    activation_checkpointing: bool = True

    # Flag to enable or disable the merging of MOLE experts during
    # inference. This slightly increases speed and significantly reduces
    # parameter memory. If composition, task, total charge, or spin changes,
    # MLIPPredictUnit falls back to an unmerged model.
    merge_mole: bool = False

    # Flag to enable or disable the compilation of the inference model.
    compile: bool = False

    # Compile numerical geometry, radial and message-passing cores when graph
    # construction and derivative heads should remain eager. Neither scope
    # enables reduced-precision options.
    compile_scope: str = "model"
    compile_dynamic: bool = True

    # Opt-in, shape-specific XPU graph replay of tensor-only numerical blocks.
    # Higher-order derivative requests always use the eager callable.
    xpu_graph: bool = False
    xpu_graph_cache_size: int = 1

    # Prepared models are independent copies keyed by exact elemental counts,
    # charge/spin/task and runtime configuration. Zero disables this cache.
    mole_cache_size: int = 0
    mole_cache_max_bytes: int | None = None

    # Deprecated
    # Flag to enable or disable the use of CUDA Graphs for compute
    # This flag is no longer used and will be removed in future versions
    wigner_cuda: bool | None = None

    # Flag to enable or disable the generation of external graphs during
    # inference.
    external_graph_gen: bool = False

    # Internal graph generation version to use during inference.
    # version 2 is the an internal implementation that is optimized for gpu.
    # version 3 uses Nvidia alchemi library's neighbor list.
    internal_graph_gen_version: int = 2

    # Exact graph acceleration: skin caches candidate topology only. Distances,
    # physical cutoff filtering and neighbor limits are evaluated every call.
    neighbor_skin: float = 0.0
    neighbor_cache_entries: int = 1
    neighbor_cache_max_bytes: int | None = None

    # Trade packed GEMM throughput for a smaller frozen weight/activation set.
    compact_angular_weights: bool = False
    radial_layer_group_size: int | None = None
    graph_search_method: str = "cell"
    graph_edge_order: str = "original"

    # CPU intra-op threads (process-wide). Does not configure PyTorch's one-shot
    # inter-op pool. Leave None when the application manages thread policy.
    torch_num_threads: int | None = None

    # Used for padding edges during inference, this is useful to reduce recompiling time during dynamic inference runs
    edge_chunk_size: int | None = None

    # Flag to enable quaternion-based Wigner D matrix computation.
    use_quaternion_wigner: bool = True

    # Base precision dtype for model parameters and input data.
    # All model parameters, buffers, and float input tensors will be
    # cast to this dtype. Set to torch.float64 for higher precision.
    # Accepts a torch.dtype or a string in ALLOWED_DTYPES (e.g. "float32").
    base_precision_dtype: torch.dtype | str = torch.float32

    # Run the standalone UMA Nitro model (UMA-S-1.2.1 checkpoints on Nitro's MD5
    # allowlist, CUDA capability 8.x-12.x, one system per call) instead of the
    # HydraModel. Nitro requires tf32=True to allow its reduced-precision kernels;
    # compute capability 8.x uses IEEE matmul to meet the numerical limits.
    # execution_mode does not apply, and compile only affects the HydraModel: a
    # request Nitro cannot serve warns and runs the same settings with
    # nitro=False (multigpu, for the default and nitro presets).
    nitro: bool = False

    # Execution backend mode for the backbone.
    # Set to "general" for the default execution mode that works across all models and hardware.
    # Set to "umas_fast_pytorch" to enable block-diagonal SO2 GEMM conversion for faster inference.
    # "umas_portable" uses compact PyTorch blocks; "umas_fast_portable" also
    # enables compact geometry and lazy radial projection across accelerators.
    # Set to "umas_fast_gpu" to enable highly optimized backend with triton kernels for maximum speed.
    # If None, the predictor will decide the best execution mode based on the model and hardware capabilities (e.g., will choose "umas_fast_gpu" for uma-s if running on compatible Nvidia GPU).
    execution_mode: str | None = None

    # New fields for untrained derivative properties
    # These flags request computation of properties NOT in the checkpoint's task list.
    # If a property is already in the checkpoint (e.g., omol_forces task exists),
    # it will be computed regardless of these flags.
    # Specify datasets as a set of strings (e.g., {"omol", "oc20"}).
    # Empty set means no untrained properties will be computed (default).
    predict_untrained_forces: set[str] = field(default_factory=set)
    predict_untrained_stress: set[str] = field(default_factory=set)
    predict_untrained_hessian: set[str] = field(default_factory=set)
    # Disable for backends whose custom backward operators lack vmap rules.
    # The loop uses less memory but performs one backward pass per force component.
    hessian_vmap: bool = True
    hessian_chunk_size: int = 64

    # None preserves all checkpoint/default outputs. A per-call request can
    # override this tuple without mutating the predictor's shared settings.
    requested_properties: tuple[str, ...] | None = None

    # When True, allow backbones to add their default untrained tasks
    # (e.g., eSCNMDBackbone adds stress for all energy tasks by default)
    auto_add_default_untrained_tasks: bool = True

    # Maximum number of atoms per system for padding. Required when
    # compile=True for models that use padding (e.g., AllScAIP).
    # All inputs will be padded to this size. Larger values consume more
    # VRAM but allow bigger systems; reduce if you run into OOM errors.
    max_atoms: int | None = None

    # Approximation is opt-in and travels with model/server cache identity.
    series_b: SeriesBSettings | dict = field(default_factory=SeriesBSettings)

    # Quintic interpolation of the frozen, merged radial MLP. The byte budget
    # applies to the stored interpolation coefficients for one prepared model.
    quintic_radial_mode: str = "off"
    quintic_radial_intervals: int = 1024
    quintic_radial_max_bytes: int = 256 * 1024**2

    # Maximum edges per recomputed UMA embedding or message-passing chunk.
    activation_checkpoint_chunk_size: int | None = None

    def __post_init__(self):
        if isinstance(self.series_b, Mapping):
            self.series_b = SeriesBSettings(**dict(self.series_b))
        if not isinstance(self.series_b, SeriesBSettings):
            raise ValueError("series_b must be a SeriesBSettings instance or mapping")
        self.series_b.__post_init__()
        if self.series_b.enabled:
            if self.execution_mode is None:
                self.execution_mode = "general"
            if self.execution_mode != "general":
                raise ValueError("Series B currently requires execution_mode='general'")
            if self.compile or self.xpu_graph or self.nitro:
                raise ValueError(
                    "Series B currently requires compile, xpu_graph and nitro disabled"
                )
            if self.activation_checkpointing:
                raise ValueError(
                    "Series B currently requires activation_checkpointing=False"
                )
            if self.base_precision_dtype in (torch.float64, "float64"):
                if not self.series_b.fp64_saved_features_only:
                    raise ValueError(
                        "FP64 Series B only supports saved_feature_dtype='fp32' "
                        "with all other approximations disabled"
                    )
            elif self.base_precision_dtype not in (torch.float32, "float32"):
                raise ValueError("Series B requires float32 or supported FP64 settings")
            elif self.series_b.saved_feature_dtype == "fp32":
                raise ValueError(
                    "saved_feature_dtype='fp32' requires FP64 base precision"
                )
            if self.tf32:
                raise ValueError("Use the separate series_b.onednn_tf32 option for XPU")
            if self.series_b.low_rank_fraction is not None and not self.merge_mole:
                raise ValueError(
                    "Series B low-rank compression requires merge_mole=True"
                )
        for name in (
            "tf32",
            "activation_checkpointing",
            "merge_mole",
            "compile",
            "compile_dynamic",
            "compact_angular_weights",
            "xpu_graph",
            "external_graph_gen",
            "use_quaternion_wigner",
            "nitro",
            "hessian_vmap",
            "auto_add_default_untrained_tasks",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        if self.compile_scope not in {"model", "blocks"}:
            raise ValueError("compile_scope must be 'model' or 'blocks'")
        for name in (
            "xpu_graph_cache_size",
            "neighbor_cache_entries",
            "hessian_chunk_size",
            "quintic_radial_intervals",
            "quintic_radial_max_bytes",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
            setattr(self, name, int(value))
        if (
            isinstance(self.mole_cache_size, bool)
            or not isinstance(self.mole_cache_size, Integral)
            or self.mole_cache_size < 0
        ):
            raise ValueError("mole_cache_size must be a nonnegative integer")
        self.mole_cache_size = int(self.mole_cache_size)
        for name in (
            "mole_cache_max_bytes",
            "neighbor_cache_max_bytes",
            "radial_layer_group_size",
            "edge_chunk_size",
            "torch_num_threads",
            "max_atoms",
        ):
            value = getattr(self, name)
            if value is not None:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, Integral)
                    or value < 1
                ):
                    raise ValueError(f"{name} must be a positive integer")
                setattr(self, name, int(value))
        self.activation_checkpoint_chunk_size = validate_checkpoint_chunk_size(
            self.activation_checkpoint_chunk_size
        )
        if (
            self.activation_checkpoint_chunk_size is not None
            and not self.activation_checkpointing
        ):
            raise ValueError(
                "activation_checkpoint_chunk_size requires activation_checkpointing=True"
            )
        if (
            isinstance(self.neighbor_skin, bool)
            or not isinstance(self.neighbor_skin, Real)
            or not math.isfinite(self.neighbor_skin)
            or self.neighbor_skin < 0
        ):
            raise ValueError("neighbor_skin must be finite and nonnegative")
        self.neighbor_skin = float(self.neighbor_skin)
        if self.graph_search_method == "allpairs":
            self.graph_search_method = "all_pairs"
        if self.graph_search_method not in {"cell", "auto", "all_pairs", "bvh"}:
            raise ValueError("Unsupported graph_search_method")
        if self.graph_edge_order not in {"original", "spatial"}:
            raise ValueError("graph_edge_order must be 'original' or 'spatial'")
        if self.requested_properties is not None:
            if isinstance(
                self.requested_properties, (str, bytes, Mapping)
            ) or not isinstance(self.requested_properties, Collection):
                raise ValueError(
                    "requested_properties must be a sequence of names, not a string"
                )
            self.requested_properties = tuple(self.requested_properties)
            if not self.requested_properties or any(
                not isinstance(prop, str) or not prop
                for prop in self.requested_properties
            ):
                raise ValueError("requested_properties must contain property names")
        if isinstance(self.base_precision_dtype, str):
            self.base_precision_dtype = getattr(torch, self.base_precision_dtype, None)
        if (
            not isinstance(self.base_precision_dtype, torch.dtype)
            or self.base_precision_dtype not in ALLOWED_DTYPES
        ):
            raise ValueError(
                f"base_precision_dtype must be one of {ALLOWED_DTYPES}, got {self.base_precision_dtype}"
            )
        if self.quintic_radial_mode not in ("off", "table", "fused"):
            raise ValueError("quintic_radial_mode must be off, table or fused")
        if self.quintic_radial_mode != "off":
            if self.execution_mode != "umas_fast_portable" or not self.merge_mole:
                raise ValueError(
                    "Quintic radial inference requires execution_mode='umas_fast_portable' "
                    "and merge_mole=True"
                )
            if self.base_precision_dtype != torch.float32 or self.tf32:
                raise ValueError(
                    "Quintic radial inference requires FP32 with tf32=False"
                )
            if (
                self.compile
                or self.xpu_graph
                or self.activation_checkpointing
                or self.nitro
            ):
                raise ValueError(
                    "Quintic radial inference requires compile, xpu_graph, "
                    "activation_checkpointing and nitro disabled"
                )
        for name in (
            "predict_untrained_forces",
            "predict_untrained_stress",
            "predict_untrained_hessian",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, (str, bytes, Mapping))
                or not isinstance(value, Collection)
                or any(not isinstance(dataset, str) or not dataset for dataset in value)
            ):
                raise ValueError(f"{name} must be a collection of dataset names")
            setattr(self, name, set(value))

    def to_omegaconf(self) -> dict:
        """
        Return an OmegaConf-compatible dict for use with hydra.utils.instantiate.

        torch.dtype is not natively serializable by OmegaConf, so
        base_precision_dtype is stored as a string; __post_init__ converts it
        back to a torch.dtype when InferenceSettings is reinstantiated.
        """
        config = asdict(self)
        for name in (
            "predict_untrained_forces",
            "predict_untrained_stress",
            "predict_untrained_hessian",
        ):
            config[name] = sorted(config[name])
        config["base_precision_dtype"] = str(self.base_precision_dtype).replace(
            "torch.", ""
        )
        config["_target_"] = (
            "fairchem.core.units.mlip_unit.api.inference.InferenceSettings"
        )
        return config


# The fast path at full FP32 precision. If the input changes in a way that is
# incompatible with the merged MOLE model, the predictor automatically falls
# back to an unmerged and uncompiled model.
def inference_settings_high_precision():
    return InferenceSettings(
        tf32=False,
        activation_checkpointing=False,
        merge_mole=True,
        compile=True,
        external_graph_gen=False,
        internal_graph_gen_version=2,
    )


# Batch mode is the stable entry point for heterogeneous inputs. It currently
# uses the general unmerged and uncompiled path; keeping it as a named mode lets
# us optimize heterogeneous batches independently in future releases (for
# example, by enabling compilation without merging MOLE).
def inference_settings_batch():
    return InferenceSettings(
        tf32=False,
        activation_checkpointing=True,
        merge_mole=False,
        compile=False,
        external_graph_gen=False,
        internal_graph_gen_version=2,
    )


def inference_settings_xpu():
    """
    FP32 eager inference on a single Intel GPU using portable PyTorch operations.

    MOLE merging reduces repeated work for fixed-composition simulations. XPU
    compilation is opt-in until numerical and performance checks pass on the
    target GPU; CUDA-specific Nitro and Triton kernels are not used.
    """
    return InferenceSettings(
        tf32=False,
        activation_checkpointing=False,
        merge_mole=True,
        compile=False,
        internal_graph_gen_version=2,
        execution_mode="general",
    )


def inference_settings_fp64():
    """
    FP64 eager inference with exact MoLE merging and portable model operations.

    Suitable for CPU, CUDA and XPU devices with working FP64 operators. XPU
    construction probes the selected device before loading model weights. This
    does not enable reduced-precision saved features or other Series B settings.
    Compilation and graph replay remain explicit, separately validated options.
    """
    return InferenceSettings(
        tf32=False,
        activation_checkpointing=False,
        merge_mole=True,
        compile=False,
        internal_graph_gen_version=2,
        execution_mode="general",
        base_precision_dtype=torch.float64,
    )


# The multigpu preset is a reduced-precision fast path: merged MOLE and
# torch.compile with TF32 matrix multiplies on CUDA (tensors stay FP32), trading
# precision for speed. Multi-worker inference runs it, since Nitro is single-GPU.
# TF32 does not apply on the CPU.
def inference_settings_multigpu():
    return InferenceSettings(
        tf32=True,
        activation_checkpointing=False,
        merge_mole=True,
        compile=True,
        external_graph_gen=False,
        internal_graph_gen_version=2,
    )


# Nitro is multigpu plus the standalone UMA Nitro model, so a request Nitro
# cannot serve (another checkpoint, no CUDA, a batch, a composition change, ...)
# runs multigpu: the same settings with nitro=False. Nitro has its own fused
# kernels and CUDA graphs; compile=True only applies to that multigpu fallback.
def inference_settings_nitro():
    settings = inference_settings_multigpu()
    settings.nitro = True
    return settings


# The default is nitro: UMA Nitro where it can run, multigpu everywhere else.
def inference_settings_default():
    return inference_settings_nitro()


# this mode corresponds to the default settings used for training and evaluation
def inference_settings_traineval():
    return InferenceSettings(
        tf32=False,
        activation_checkpointing=False,
        merge_mole=False,
        compile=False,
        internal_graph_gen_version=1,
    )


NAME_TO_INFERENCE_SETTING = {
    "default": inference_settings_default(),
    "high-precision": inference_settings_high_precision(),
    "batch": inference_settings_batch(),
    "multigpu": inference_settings_multigpu(),
    "traineval": inference_settings_traineval(),
    "nitro": inference_settings_nitro(),
    "xpu": inference_settings_xpu(),
    "fp64": inference_settings_fp64(),
    "xpu-fp64": inference_settings_fp64(),
}


def describe_inference_settings(settings: InferenceSettings) -> str:
    """
    A preset's name, or the full settings on one line.

    "default" aliases "nitro" and "xpu-fp64" aliases the portable "fp64" preset,
    so aliases report their canonical mode. Presets
    leave execution_mode to automatic backend selection, which fills it in when
    the model loads, so the comparison accepts a resolved mode for those presets. Explicit
    backend choices on presets such as xpu must still match.
    """
    if settings.quintic_radial_mode != "off":
        return repr(settings)
    auto_backend = replace(settings, execution_mode=None)
    for name, preset in NAME_TO_INFERENCE_SETTING.items():
        if name != "default" and (
            settings == preset
            if preset.execution_mode is not None
            else auto_backend == preset
        ):
            return name
    return repr(settings)


def guess_inference_settings(settings: str | InferenceSettings):
    if settings == "turbo":
        raise ValueError(
            "inference_settings='turbo' is no longer available. Use the default "
            "(nitro), the fastest mode for MD and standard workflows, or "
            "'multigpu' (turbo's former settings) for multi-worker inference."
        )
    if isinstance(settings, str):
        assert (
            settings in NAME_TO_INFERENCE_SETTING
        ), f"inference setting name must be one of {NAME_TO_INFERENCE_SETTING.keys()}"
        # Named presets are shared templates. A caller may customize a returned
        # setting (including its mutable derivative-task sets) before creating
        # a predictor; that must not contaminate subsequent jobs or the presets
        # used to describe active settings.
        return copy.deepcopy(NAME_TO_INFERENCE_SETTING[settings])
    elif isinstance(settings, InferenceSettings):
        return settings
    else:
        raise ValueError(
            f"InferenceSetting can be a str or InferenceSettings object, found {settings.__class__}"
        )
