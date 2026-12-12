"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn as nn
from omegaconf import DictConfig, ListConfig
from torch.profiler import record_function

from fairchem.core.common import gp_utils
from fairchem.core.common.parallelism.graph_parallel_a2a import (
    GPContext,
    build_gp_context,
    compute_a2a_partition,
)
from fairchem.core.common.parallelism.graph_partition import (
    PartitionStrategy,
)
from fairchem.core.common.registry import registry
from fairchem.core.common.utils import conditional_grad
from fairchem.core.graph.compute import (
    canonicalize_external_edges,
    edge_strain_for_stress,
    external_edge_geometry,
    filter_edges_by_node_partition,
    generate_graph,
    spatially_order_graph,
    stress_geometry_risks,
)
from fairchem.core.models.base import HeadInterface, supports_graph_retention
from fairchem.core.models.uma.common.quaternion.quaternion_wigner_utils import (
    create_wigner_data_module,
)
from fairchem.core.models.uma.common.quaternion.wigner_d_hybrid import (
    axis_angle_wigner_hybrid,
)
from fairchem.core.models.uma.common.rotation import (
    eulers_to_wigner,
    init_edge_rot_euler_angles,
)
from fairchem.core.models.uma.common.so3 import CoefficientMapping, SO3_Grid
from fairchem.core.models.uma.nn.embedding import (
    ChgSpinEmbedding,
    DatasetEmbedding,
    EdgeDegreeEmbedding,
)
from fairchem.core.models.uma.nn.execution_backends import (
    get_execution_backend,
)
from fairchem.core.models.uma.nn.layer_norm import (
    EquivariantLayerNormArray,
    EquivariantLayerNormArraySphericalHarmonics,
    EquivariantRMSNormArraySphericalHarmonics,
    EquivariantRMSNormArraySphericalHarmonicsV2,
    get_normalization_layer,
)
from fairchem.core.models.uma.nn.mole_utils import MOLEInterface
from fairchem.core.models.uma.nn.radial import GaussianSmearing, PolynomialEnvelope
from fairchem.core.models.uma.nn.so3_layers import SO3_Linear
from fairchem.core.models.uma.outputs import (
    compute_energy,
    compute_forces,
    compute_forces_and_stress,
    compute_hessian,
    compute_hessian_vector_product,
    get_l_component_range,
    reduce_node_to_system,
    resolve_requested_properties,
)
from fairchem.core.models.utils.irreps import cg_change_mat, irreps_sum
from fairchem.core.units.mlip_unit.api.inference import (
    validate_checkpoint_chunk_size,
    validate_uma_atoms_data,
)
from fairchem.core.units.mlip_unit.mlip_unit import OutputSpec, Task

from .escn_md_block import eSCNMD_Block

if TYPE_CHECKING:
    from ase import Atoms

    from fairchem.core.datasets.atomic_data import AtomicData
    from fairchem.core.units.mlip_unit.api.inference import InferenceSettings


ESCNMD_DEFAULT_EDGE_ACTIVATION_CHECKPOINT_CHUNK_SIZE = 1024 * 128
AUTO_EDGE_CHUNK_FRACTION = 0.05


@dataclass
class GradRegressConfig:
    """
    Configuration for gradient-based computation of forces and stress.
    """

    direct_forces: bool = False
    direct_stress: bool = False
    forces: bool = False
    stress: bool = False
    hessian: bool = False
    hessian_vmap: bool = True
    hessian_chunk_size: int = 64


def add_n_empty_edges(
    graph_dict: dict,
    edges_to_add: int,
    cutoff: float,
    fake_atom_idx: int = 0,
):
    """
    Prepend ``edges_to_add`` fake self-loop edges on ``fake_atom_idx`` to
    graph_dict. Used to keep downstream ops (SO2Conv, gemms, wigner
    permutes) from tripping on 0-edge inputs when a system has no
    neighbors within cutoff.

    Under graph parallelism (esp. A2A), each rank must supply a
    fake_atom_idx that is LOCAL to that rank (from its ``node_partition``)
    so build_gp_context includes the fake edge in ``edge_index_local``.
    Using global atom 0 uniformly across ranks breaks A2A because the
    edge is filtered out on ranks that don't own atom 0.
    """
    if edges_to_add <= 0:
        return
    real_edges = graph_dict["edge_index"].shape[1]
    valid = graph_dict.get(
        "edge_valid",
        torch.ones(
            real_edges, dtype=torch.bool, device=graph_dict["edge_index"].device
        ),
    )
    graph_dict["edge_valid"] = torch.cat((valid.new_zeros(edges_to_add), valid))
    fake_edge = graph_dict["edge_index"].new_full((2, edges_to_add), fake_atom_idx)
    graph_dict["edge_index"] = torch.cat((fake_edge, graph_dict["edge_index"]), dim=1)

    self_edge_distance_vec = graph_dict["edge_distance_vec"].new_ones(1, 3) + cutoff
    graph_dict["edge_distance_vec"] = torch.cat(
        (
            self_edge_distance_vec.expand(edges_to_add, 3),
            graph_dict["edge_distance_vec"],
        ),
        dim=0,
    )

    edge_distance = torch.linalg.norm(self_edge_distance_vec, dim=-1, keepdim=False)
    graph_dict["edge_distance"] = torch.cat(
        (edge_distance.expand(edges_to_add), graph_dict["edge_distance"]), dim=0
    )
    for key in ("cell_offsets", "offset_distances"):
        if key in graph_dict:
            value = graph_dict[key]
            graph_dict[key] = torch.cat(
                (value.new_zeros((edges_to_add,) + value.shape[1:]), value), dim=0
            )


def validate_contiguous_channels(channels: list[int], name: str) -> tuple[int, int]:
    """Validate channels are contiguous, return (start, end) slice indices.

    Args:
        channels: List of channel indices to validate
        name: Name of the channel list for error messages

    Returns:
        Tuple of (start_idx, end_idx) for slicing. Returns (0, 0) if channels is empty.

    Raises:
        ValueError: If channels are not contiguous
    """
    if not channels:
        return 0, 0
    sorted_channels = sorted(channels)
    expected = list(range(sorted_channels[0], sorted_channels[-1] + 1))
    if sorted_channels != expected:
        raise ValueError(f"{name} must be contiguous (e.g., [0, 1, 2]). Got {channels}")
    return sorted_channels[0], sorted_channels[-1] + 1


def _balance_channel_values(channels, targets, natoms, batch):
    # A system may contain tens of thousands of atoms. Accumulating the mean
    # correction in FP32 makes even identical periodic replicas size-dependent.
    values = channels.double()
    if len(natoms) == 1:
        sums = values.sum(dim=0, keepdim=True)
    else:
        sums = values.new_zeros((len(natoms), values.shape[1]))
        sums.index_add_(0, batch, values)
    if gp_utils.initialized():
        # Every rank consumes the global correction, so its backward must also
        # sum across ranks (unlike the final per-system energy reduction).
        sums = gp_utils.all_reduce_sum_with_grad(sums)
    corrections = (sums - targets) / natoms[:, None]
    if len(natoms) != 1:
        corrections = corrections[batch]
    return (values - corrections).to(channels.dtype)


def balance_channels_batched(
    emb: torch.Tensor,
    target: torch.Tensor,
    natoms: torch.Tensor,
    batch: torch.Tensor,
    start_idx: int,
    end_idx: int,
    target_offset: float = 0.0,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Balance a contiguous range of channels to target sum per system.

    This batched version processes all channels in a contiguous range in a single
    call, which is more efficient than processing each channel individually.

    Args:
        emb: Node embeddings of shape [num_atoms, sph_features, channels]
        target: Target sum per system of shape [num_systems]
        natoms: Number of atoms per system of shape [num_systems]
        batch: Batch indices mapping atoms to systems of shape [num_atoms]
        start_idx: Start index of channel range (inclusive)
        end_idx: End index of channel range (exclusive)
        target_offset: Offset to subtract from target (e.g., 1.0 for spin)

    Returns:
        Modified embeddings with the specified channel range balanced to sum to target.

    Under graph parallelism the per-system sums are partial, so they are
    reduced across the group with a differentiable all-reduce.
    """
    out_emb = emb.clone() if output is None else output
    out_emb[:, 0, start_idx:end_idx] = _balance_channel_values(
        emb[:, 0, start_idx:end_idx],
        (target.double() - target_offset)[:, None],
        natoms,
        batch,
    )
    return out_emb


def resolve_dataset_mapping(
    deprecated_list: list[str] | None,
    dataset_mapping: dict[str, str] | None,
    deprecated_param_name: str = "dataset_list",
) -> dict[str, str]:
    """
    Validate and resolve dataset mapping from either a deprecated list or a mapping dict.

    Args:
        deprecated_list: Deprecated list of dataset names. If provided, it is
            converted to a mapping where each name maps to itself.
        dataset_mapping: Mapping from the config dataset name to desired dataset name for embeddings and heads.
            Allows multiple subsets to share the same dataset embedding and/or output head by mapping
            them to the same identifier.
        deprecated_param_name: Name of the deprecated parameter, used in
            warning/error messages.

    Returns:
        The resolved dataset mapping dict.

    Raises:
        ValueError: If both or neither arguments are provided, if the mapping
            is not a non-empty dict, or if mapping values are not a subset of
            mapping keys.
    """
    if deprecated_list is not None and dataset_mapping is not None:
        msg = (
            f"Both '{deprecated_param_name}' (={deprecated_list}) and "
            f"'dataset_mapping' (={dataset_mapping}) have been provided. "
            f"Please provide 'dataset_mapping' only in the config as '{deprecated_param_name}' is deprecated."
        )
        logging.error(msg, stack_info=True)
        raise ValueError(msg)
    if deprecated_list is None and dataset_mapping is None:
        msg = "'dataset_mapping' must be provided in the config to use dataset embeddings."
        logging.error(msg, stack_info=True)
        raise ValueError(msg)
    if deprecated_list is not None:
        if not isinstance(deprecated_list, (list, ListConfig)):
            msg = f"If '{deprecated_param_name}' is provided in the config, it must be a list of dataset names. Got: {deprecated_list!r}"
            logging.error(msg, stack_info=True)
            raise ValueError(msg)
        dataset_mapping = {name: name for name in deprecated_list}
        logging.warning(
            f"If '{deprecated_param_name}' is provided in the config, the code assumes that each dataset "
            f"maps to itself. Please use 'dataset_mapping' as '{deprecated_param_name}' "
            "is deprecated and will be removed in the future."
        )
    if not isinstance(dataset_mapping, (dict, DictConfig)) or not dataset_mapping:
        msg = f"'dataset_mapping' must be a non-empty dictionary, got: {dataset_mapping!r}"
        logging.error(msg, stack_info=True)
        raise ValueError(msg)
    if not set(dataset_mapping.values()) <= set(dataset_mapping.keys()):
        missing = set(dataset_mapping.values()) - set(dataset_mapping.keys())
        msg = (
            f"dataset_mapping values {missing} are not present in "
            f"dataset_mapping keys {set(dataset_mapping.keys())}. "
            f"Values must be a subset of keys. Full mapping provided: {dataset_mapping}"
        )
        logging.error(msg, stack_info=True)
        raise ValueError(msg)
    return dataset_mapping


@registry.register_model("escnmd_backbone")
class eSCNMDBackbone(nn.Module, MOLEInterface):
    def __init__(
        self,
        max_num_elements: int = 100,
        sphere_channels: int = 128,
        lmax: int = 2,
        mmax: int = 2,
        grid_resolution: int | None = None,
        num_sphere_samples: int = 128,  # NOTE not used
        # NOTE: graph construction related, to remove
        otf_graph: bool = False,
        max_neighbors: int = 300,
        use_pbc: bool = True,  # deprecated
        use_pbc_single: bool = True,  # deprecated
        cutoff: float = 5.0,
        edge_channels: int = 128,
        distance_function: Literal["gaussian"] = "gaussian",
        num_distance_basis: int = 512,
        direct_forces: bool = True,
        regress_forces: bool = True,
        direct_stress: bool = False,
        regress_stress: bool = False,
        regress_hessian: bool = False,
        hessian_vmap: bool = True,
        # escnmd specific
        num_layers: int = 2,
        hidden_channels: int = 128,
        norm_type: str = "rms_norm_sh",
        act_type: str = "gate",
        ff_type: str = "grid",
        activation_checkpointing: bool = False,
        chg_spin_emb_type: Literal["pos_emb", "lin_emb", "rand_emb"] = "pos_emb",
        cs_emb_grad: bool = False,
        dataset_emb_grad: bool = False,
        dataset_list: (
            list[str] | None
        ) = None,  # deprecated, use dataset_mapping instead
        dataset_mapping: (
            dict[str, str] | None
        ) = None,  # mapping from config dataset name to dataset embedding name e.g. {"omol": "omol", "oc20": "oc20", "oc20_subset": "oc20"}, this allows multiple subsets to use the same dataset embedding.
        use_dataset_embedding: bool = True,
        use_cuda_graph_wigner: bool = False,
        use_quaternion_wigner: bool = True,
        radius_pbc_version: int = 2,
        always_use_pbc: bool = True,
        charge_balanced_channels: list[int] | None = None,
        spin_balanced_channels: list[int] | None = None,
        edge_chunk_size: int = 1,
        execution_mode: str = "general",
        neighbor_skin: float = 0.0,
        neighbor_cache_entries: int = 1,
        graph_search_method: str = "cell",
        graph_edge_order: str = "original",
        hessian_chunk_size: int = 64,
        requested_properties: tuple[str, ...] | None = None,
        neighbor_cache_max_bytes: int | None = None,
        compact_angular_weights: bool = False,
        radial_layer_group_size: int | None = None,
        activation_checkpoint_chunk_size: int | None = None,
    ) -> None:
        super().__init__()
        self.max_num_elements = max_num_elements
        self.lmax = lmax
        self.mmax = mmax
        self.sphere_channels = sphere_channels
        self.grid_resolution = grid_resolution
        self.num_sphere_samples = num_sphere_samples
        # set this True if we want to ALWAYS use pbc for internal graph gen
        # despite what's in the input data this only affects when otf_graph is True
        # in this mode, the user must be responsible for providing a large vacuum box
        # for aperiodic systems
        self.always_use_pbc = always_use_pbc

        # energy conservation related
        self.regress_config = GradRegressConfig(
            direct_forces=direct_forces,
            forces=regress_forces,
            stress=regress_stress,
            direct_stress=direct_stress,
            hessian=regress_hessian,
            hessian_vmap=hessian_vmap,
            hessian_chunk_size=hessian_chunk_size,
        )
        self.requested_properties = requested_properties

        # which channels to balance - validate contiguity and store slice indices
        charge_channels = (
            list(charge_balanced_channels) if charge_balanced_channels else []
        )
        spin_channels = list(spin_balanced_channels) if spin_balanced_channels else []

        self.charge_channel_start, self.charge_channel_end = (
            validate_contiguous_channels(charge_channels, "charge_balanced_channels")
        )
        self.spin_channel_start, self.spin_channel_end = validate_contiguous_channels(
            spin_channels, "spin_balanced_channels"
        )

        # NOTE: graph construction related, to remove, except for cutoff
        self.otf_graph = otf_graph
        self.max_neighbors = max_neighbors
        self.radius_pbc_version = radius_pbc_version
        self.use_quaternion_wigner = use_quaternion_wigner
        self.enforce_max_neighbors_strictly = False
        self.neighbor_skin = neighbor_skin
        self.neighbor_cache_entries = neighbor_cache_entries
        self.neighbor_cache_max_bytes = neighbor_cache_max_bytes
        self.compact_angular_weights = compact_angular_weights
        self.radial_layer_group_size = radial_layer_group_size
        self.graph_search_method = graph_search_method
        self.graph_edge_order = graph_edge_order
        self._neighbor_cache = None

        activation_checkpoint_chunk_size = validate_checkpoint_chunk_size(
            activation_checkpoint_chunk_size
        )
        if not activation_checkpointing:
            activation_checkpoint_chunk_size = None
        elif activation_checkpoint_chunk_size is None:
            activation_checkpoint_chunk_size = (
                ESCNMD_DEFAULT_EDGE_ACTIVATION_CHECKPOINT_CHUNK_SIZE
            )
        self.edge_chunk_size = edge_chunk_size

        self.backend = get_execution_backend(execution_mode)

        # related to charge spin dataset system embedding
        self.chg_spin_emb_type = chg_spin_emb_type
        self.cs_emb_grad = cs_emb_grad
        self.dataset_emb_grad = dataset_emb_grad
        self.dataset_mapping = dataset_mapping
        self.dataset_list = dataset_list
        self.use_dataset_embedding = use_dataset_embedding
        if self.use_dataset_embedding:
            self.dataset_mapping = resolve_dataset_mapping(
                self.dataset_list, dataset_mapping, "dataset_list"
            )
        # rotation utils
        Jd_list = torch.load(os.path.join(os.path.dirname(__file__), "Jd.pt"))
        for l in range(self.lmax + 1):
            self.register_buffer(f"Jd_{l}", Jd_list[l])

        # Precompute Wigner coefficients for quaternion path (like Jd for Euler path)
        if self.use_quaternion_wigner:
            # lmin=5 because l=0,1,2,3,4 use custom kernels in the hybrid method
            self.wigner_data = create_wigner_data_module(lmax=self.lmax, lmin=5)

        self.sph_feature_size = int((self.lmax + 1) ** 2)
        self.mappingReduced = CoefficientMapping(self.lmax, self.mmax)

        # lmax_lmax for node, lmax_mmax for edge
        self.SO3_grid = nn.ModuleDict()
        self.SO3_grid["lmax_lmax"] = SO3_Grid(
            self.lmax, self.lmax, resolution=grid_resolution, rescale=True
        )
        self.SO3_grid["lmax_mmax"] = SO3_Grid(
            self.lmax, self.mmax, resolution=grid_resolution, rescale=True
        )

        # atom embedding
        self.sphere_embedding = nn.Embedding(
            self.max_num_elements, self.sphere_channels
        )

        # charge / spin embedding
        self.charge_embedding = ChgSpinEmbedding(
            self.chg_spin_emb_type,
            "charge",
            self.sphere_channels,
            grad=self.cs_emb_grad,
        )
        self.spin_embedding = ChgSpinEmbedding(
            self.chg_spin_emb_type,
            "spin",
            self.sphere_channels,
            grad=self.cs_emb_grad,
        )

        # dataset embedding
        if self.use_dataset_embedding:
            self.dataset_embedding = DatasetEmbedding(
                self.sphere_channels,
                enable_grad=self.dataset_emb_grad,
                dataset_mapping=self.dataset_mapping,
            )
            # mix charge, spin, dataset embeddings
            self.mix_csd = nn.Linear(3 * self.sphere_channels, self.sphere_channels)
        else:
            # mix charge, spin
            self.mix_csd = nn.Linear(2 * self.sphere_channels, self.sphere_channels)

        # edge distance embedding
        self.cutoff = cutoff
        self.edge_channels = edge_channels
        self.distance_function = distance_function
        self.num_distance_basis = num_distance_basis

        if self.distance_function == "gaussian":
            self.distance_expansion = GaussianSmearing(
                0.0,
                self.cutoff,
                self.num_distance_basis,
                2.0,
            )
        else:
            raise ValueError("Unknown distance function")

        # equivariant initial embedding
        self.source_embedding = nn.Embedding(self.max_num_elements, self.edge_channels)
        self.target_embedding = nn.Embedding(self.max_num_elements, self.edge_channels)
        nn.init.uniform_(self.source_embedding.weight.data, -0.001, 0.001)
        nn.init.uniform_(self.target_embedding.weight.data, -0.001, 0.001)

        self.edge_channels_list = [
            self.num_distance_basis + 2 * self.edge_channels,
            self.edge_channels,
            self.edge_channels,
        ]

        self.edge_degree_embedding = EdgeDegreeEmbedding(
            sphere_channels=self.sphere_channels,
            lmax=self.lmax,
            mmax=self.mmax,
            edge_channels_list=self.edge_channels_list,
            rescale_factor=5.0,  # NOTE: sqrt avg degree
            mappingReduced=self.mappingReduced,
            activation_checkpoint_chunk_size=activation_checkpoint_chunk_size,
            backend=self.backend,
        )

        self.envelope = PolynomialEnvelope(exponent=5)

        self.num_layers = num_layers
        self.hidden_channels = hidden_channels
        self.norm_type = norm_type
        self.act_type = act_type
        self.ff_type = ff_type

        # Initialize the blocks for each layer
        self.blocks = nn.ModuleList()
        for _ in range(self.num_layers):
            block = eSCNMD_Block(
                self.sphere_channels,
                self.hidden_channels,
                self.lmax,
                self.mmax,
                self.mappingReduced,
                self.SO3_grid,
                self.edge_channels_list,
                self.cutoff,
                self.norm_type,
                self.act_type,
                self.ff_type,
                activation_checkpoint_chunk_size=activation_checkpoint_chunk_size,
                backend=self.backend,
            )
            self.blocks.append(block)

        self.norm = get_normalization_layer(
            self.norm_type,
            lmax=self.lmax,
            num_channels=self.sphere_channels,
        )

        if self.compact_angular_weights:
            for module in self.modules():
                if isinstance(module, SO3_Linear):
                    module.compact_weights = True

        coefficient_index = self.SO3_grid["lmax_lmax"].mapping.coefficient_idx(
            self.lmax, self.mmax
        )
        self.register_buffer("coefficient_index", coefficient_index, persistent=False)

    def balance_channels(
        self,
        x_message_prime: torch.Tensor,
        charge: torch.Tensor,
        spin: torch.Tensor,
        natoms: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        charge_slice = slice(self.charge_channel_start, self.charge_channel_end)
        spin_slice = slice(self.spin_channel_start, self.spin_channel_end)
        charge_width = charge_slice.stop - charge_slice.start
        spin_width = spin_slice.stop - spin_slice.start
        disjoint = (
            charge_slice.stop <= spin_slice.start
            or spin_slice.stop <= charge_slice.start
        )
        if charge_width and spin_width and disjoint:
            selected = torch.cat(
                (
                    x_message_prime[:, 0, charge_slice],
                    x_message_prime[:, 0, spin_slice],
                ),
                dim=-1,
            )
            targets = torch.cat(
                (
                    charge[:, None].expand(-1, charge_width),
                    (spin.double() - 1)[:, None].expand(-1, spin_width),
                ),
                dim=-1,
            )
            balanced = _balance_channel_values(selected, targets, natoms, batch)
            output = x_message_prime.clone()
            output[:, 0, charge_slice], output[:, 0, spin_slice] = balanced.split(
                (charge_width, spin_width), dim=-1
            )
            return output
        output = x_message_prime
        if self.charge_channel_end > self.charge_channel_start:
            output = balance_channels_batched(
                emb=x_message_prime,
                target=charge,
                natoms=natoms,
                batch=batch,
                start_idx=self.charge_channel_start,
                end_idx=self.charge_channel_end,
                target_offset=0.0,
            )
        if self.spin_channel_end > self.spin_channel_start:
            output = balance_channels_batched(
                emb=output,
                target=spin,
                natoms=natoms,
                batch=batch,
                start_idx=self.spin_channel_start,
                end_idx=self.spin_channel_end,
                target_offset=1.0,
                output=output if output is not x_message_prime else None,
            )
        return output

    def _get_rotmat_and_wigner(
        self, edge_distance_vecs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.use_quaternion_wigner:
            with record_function("obtain rotmat wigner quaternion"):
                wigner, wigner_inv = axis_angle_wigner_hybrid(
                    edge_distance_vecs,
                    self.lmax,
                    coeffs=self.wigner_data.coeffs,
                    U_blocks=self.wigner_data.U_blocks,
                    custom_kernels=self.wigner_data.custom_kernels,
                    compact_l2=getattr(self.backend, "supports_fused_edgewise", False),
                )
        else:
            Jd_buffers = [
                getattr(self, f"Jd_{l}").type(edge_distance_vecs.dtype)
                for l in range(self.lmax + 1)
            ]

            with record_function("obtain rotmat wigner original"):
                euler_angles = init_edge_rot_euler_angles(edge_distance_vecs)
                wigner = eulers_to_wigner(
                    euler_angles,
                    0,
                    self.lmax,
                    Jd_buffers,
                )
                wigner_inv = torch.transpose(wigner, 1, 2).contiguous()

        # Both Wigner implementations return contiguous matrices or blocks.
        return wigner, wigner_inv

    def _compute_geometry(
        self, edge_vectors, distance=None, fold_envelope=False, valid=None
    ):
        """
        Compute the differentiable radial and angular numerical core.
        """
        geometry = getattr(self.backend, "compute_geometry", None)
        if geometry is not None:
            result = geometry(
                edge_vectors,
                self,
                distance=distance,
                fold_envelope=fold_envelope,
                valid=valid,
            )
            if result is not None:
                return result
        if distance is None:
            distance = edge_vectors.norm(dim=-1)
        wigner, inverse = self._get_rotmat_and_wigner(edge_vectors)
        return (
            self.distance_expansion(distance),
            self.envelope(distance / self.cutoff).reshape(-1, 1),
            wigner,
            inverse,
        )

    def csd_embedding(self, charge, spin, dataset):
        with record_function("charge spin dataset embeddings"):
            # Add charge, spin, and dataset embeddings
            chg_emb = self.charge_embedding(charge)
            spin_emb = self.spin_embedding(spin)
            if self.use_dataset_embedding:
                assert dataset is not None
                dataset_emb = self.dataset_embedding(dataset)
                return torch.nn.SiLU()(
                    self.mix_csd(torch.cat((chg_emb, spin_emb, dataset_emb), dim=1))
                )
            return torch.nn.SiLU()(self.mix_csd(torch.cat((chg_emb, spin_emb), dim=1)))

    def _generate_graph(self, data_dict, *, geometry_only=False):
        node_partition = None
        rank_assignments = None
        if gp_utils.initialized():
            # create the partitions
            atomic_numbers_full = data_dict["atomic_numbers_full"]
            gp_config = gp_utils.get_gp_config()
            world_size = gp_utils.get_gp_world_size()
            if len(atomic_numbers_full) < world_size:
                raise ValueError(
                    f"Graph parallelism needs at least one atom per rank; "
                    f"got {len(atomic_numbers_full)} atoms for {world_size} ranks"
                )

            if gp_config.mode == "all_to_all":
                # All-to-all: compute rank_assignments FIRST, then derive
                # node_partition from them.  This ensures the
                # graph-generation partition and the GPContext partition
                # are identical, avoiding index mismatches that cause
                # OOB crashes.
                natoms = len(atomic_numbers_full)
                rank_assignments, node_partition = compute_a2a_partition(
                    pos=data_dict["pos"],
                    total_atoms=natoms,
                    device=atomic_numbers_full.device,
                    world_size=world_size,
                    rank=gp_utils.get_gp_rank(),
                    strategy=PartitionStrategy(gp_config.partition),
                )
            else:
                # All-gather: only supports contiguous (index_split)
                # partitioning. __init__ blocks spatial+allgather.
                node_partition = torch.tensor_split(
                    torch.arange(
                        len(atomic_numbers_full),
                        device=atomic_numbers_full.device,
                    ),
                    gp_utils.get_gp_world_size(),
                )[gp_utils.get_gp_rank()]

            assert (
                node_partition.numel() > 0
            ), "Looks like there are no atoms in this graph parallel partition. Cannot proceed"

        needs_strain = (
            "stress" in data_dict.get("_resolved_requested_properties", ())
            and not self.regress_config.direct_stress
        )
        stress_risk = None
        if self.otf_graph:
            pbc = None
            if self.always_use_pbc:
                pbc = torch.ones(
                    len(data_dict["natoms"]),
                    3,
                    dtype=torch.bool,
                    device=data_dict["pos"].device,
                )
            else:
                assert (
                    "pbc" in data_dict
                ), "Since always_use_pbc is False, pbc conditions must be supplied by the input data"
                pbc = data_dict["pbc"]

            if (
                getattr(self, "neighbor_skin", 0) > 0
                and getattr(self, "_neighbor_cache", None) is None
            ):
                from fairchem.core.graph.neighbor_cache import VerletNeighborCache

                self._neighbor_cache = VerletNeighborCache(
                    skin=self.neighbor_skin,
                    max_entries=self.neighbor_cache_entries,
                    max_bytes=getattr(self, "neighbor_cache_max_bytes", None),
                )
            graph_dict = generate_graph(
                data_dict,
                cutoff=self.cutoff,
                max_neighbors=self.max_neighbors,
                enforce_max_neighbors_strictly=(self.enforce_max_neighbors_strictly),
                radius_pbc_version=self.radius_pbc_version,
                geometry_only=geometry_only,
                pbc=pbc,
                node_partition=node_partition,
                neighbor_cache=getattr(self, "_neighbor_cache", None),
                graph_search_method=getattr(self, "graph_search_method", "cell"),
                # Random edge frames attach to edges in traversal order.
                # Preserve seeded upstream training on bounded, ordinary cells.
                preserve_cell_order=(
                    getattr(self, "training", False)
                    and torch.are_deterministic_algorithms_enabled()
                    and getattr(self, "graph_edge_order", "original") == "original"
                    and getattr(self, "graph_search_method", "cell") == "cell"
                    and getattr(self, "_neighbor_cache", None) is None
                ),
            )
        else:
            # this assume edge_index is provided
            assert (
                "edge_index" in data_dict
            ), "otf_graph is false, need to provide edge_index as input!"

            edges = data_dict["edge_index"]
            cells = data_dict["cell_offsets"]
            counts = data_dict["nedges"]
            if len(counts) > 1:
                # AtomicData tensors may have been edited after construction.
                # Keep system segments and image offsets aligned at consumption.
                edges, cells = canonicalize_external_edges(
                    data_dict["batch"], edges, cells, counts
                )
            if node_partition is not None:
                edges, cells, counts = filter_edges_by_node_partition(
                    node_partition, edges, cells, counts, len(data_dict["pos"])
                )
            wide_images = None
            if needs_strain and node_partition is None:
                wide_images, stress_risk = stress_geometry_risks(
                    data_dict["pos"],
                    data_dict["cell"],
                    data_dict["batch"],
                    edges,
                    cells,
                )
            vectors, _ = external_edge_geometry(
                data_dict["pos"],
                edges,
                data_dict["cell"],
                cells,
                counts,
                _wide_images=wide_images,
            )
            graph_dict = {
                "edge_index": edges,
                "edge_distance": vectors.norm(dim=-1),
                "edge_distance_vec": vectors,
            }

        if needs_strain:
            strain = edge_strain_for_stress(
                graph_dict,
                data_dict["pos"],
                data_dict["cell"],
                data_dict["batch"],
                cell_offsets=None if self.otf_graph else data_dict["cell_offsets"],
                stress_risk=stress_risk,
                selective=node_partition is None,
            )
            if strain is not None:
                graph_dict["edge_strain"] = strain

        if getattr(self, "graph_edge_order", "original") == "spatial":
            if gp_utils.initialized():
                raise ValueError("Spatial edge ordering requires a single-device graph")
            graph_dict = spatially_order_graph(data_dict, graph_dict)

        # Dummy-edge fixup for isolated systems (no neighbors within cutoff).
        # Downstream ops (SO2Conv, gemms) don't tolerate 0-edge inputs, so
        # inject a single fake self-loop.
        #
        # Under GP, we must pad BEFORE build_gp_context so gp_ctx.edge_index_local
        # picks up the fake edge, AND use a LOCAL atom on this rank as the
        # self-loop target so the edge is included in this rank's local view
        # (build_gp_context filters edges whose target isn't in node_partition).
        num_edges = graph_dict["edge_index"].shape[1]
        edge_chunk_size = getattr(self, "edge_chunk_size", 1)
        if edge_chunk_size > 1 and gp_utils.initialized():
            raise ValueError(
                "Edge bucketing is supported only without graph parallelism"
            )
        padded_edges = max(1, num_edges)
        if edge_chunk_size > 1:
            padded_edges = (
                (padded_edges + edge_chunk_size - 1) // edge_chunk_size
            ) * edge_chunk_size
        if padded_edges != num_edges:
            fake_atom_idx = (
                int(node_partition[0].item()) if node_partition is not None else 0
            )
            add_n_empty_edges(
                graph_dict,
                padded_edges - num_edges,
                self.cutoff,
                fake_atom_idx=fake_atom_idx,
            )

        if gp_utils.initialized():
            data_dict["atomic_numbers"] = data_dict["atomic_numbers_full"][
                node_partition
            ]
            data_dict["batch"] = data_dict["batch_full"][node_partition]

            # Build GPContext for all-to-all communication
            if gp_config.mode == "all_to_all":
                with record_function("a2a_build_gp_context"):
                    gp_ctx = build_gp_context(
                        edge_index=graph_dict["edge_index"],
                        rank_assignments=rank_assignments,
                        rank=gp_utils.get_gp_rank(),
                        world_size=gp_utils.get_gp_world_size(),
                        node_partition=node_partition,
                    )
                data_dict["gp_ctx"] = gp_ctx
                data_dict["scatter_target"] = gp_ctx.edge_index_local[1]
            else:
                # Allgather: pre-compute local target indices for scatter
                # operations. Maps global edge targets to 0-based local
                # partition indices. Works for both contiguous (index_split)
                # and non-contiguous (spatial) partitions.
                total_atoms = len(data_dict["atomic_numbers_full"])
                device = graph_dict["edge_index"].device
                global_to_local = torch.zeros(
                    total_atoms, dtype=torch.long, device=device
                )
                global_to_local[node_partition] = torch.arange(
                    len(node_partition), device=device
                )
                data_dict["scatter_target"] = global_to_local[
                    graph_dict["edge_index"][1]
                ]

        # No-GP fallback: when graph parallelism is not initialized the GP
        # branches above are skipped and no scatter_target was set. In that
        # case there is no partition remap to do, so the scatter target
        # into the node-embedding output is just the raw edge target
        # (edge_index[1]). This keeps downstream code (SO2Conv scatter,
        # edge-degree scatter, ForceHead reindex) uniform across GP and
        # non-GP paths.
        if not gp_utils.initialized():
            data_dict["scatter_target"] = graph_dict["edge_index"][1]

        return graph_dict

    @conditional_grad(torch.enable_grad())
    def forward(self, data_dict: AtomicData) -> dict[str, torch.Tensor]:
        requested = resolve_requested_properties(
            self.regress_config,
            data_dict.get("_requested_properties", self.requested_properties),
        )
        data_dict["_resolved_requested_properties"] = requested
        data_dict["atomic_numbers"] = data_dict["atomic_numbers"].long()
        data_dict["atomic_numbers_full"] = data_dict["atomic_numbers"]
        data_dict["batch_full"] = data_dict["batch"]

        csd_mixed_emb = self.csd_embedding(
            charge=data_dict["charge"],
            spin=data_dict["spin"],
            dataset=data_dict.get("dataset", default=None),
        )

        self.set_MOLE_coefficients(
            atomic_numbers_full=data_dict["atomic_numbers_full"],
            batch_full=data_dict["batch_full"],
            csd_mixed_emb=csd_mixed_emb,
        )

        # Enable gradients for autograd-based force/stress computation.
        # Must be set before graph generation so the computation graph
        # tracks positions and cell through edge distance calculations.
        if not self.regress_config.direct_forces:
            if (
                requested.intersection(
                    {"forces", "stress", "hessian", "hessian_vector_product"}
                )
                and not data_dict["pos"].requires_grad
            ):
                data_dict["pos"].requires_grad_(True)
            if "stress" in requested and not data_dict["cell"].requires_grad:
                data_dict["cell"].requires_grad_(True)

        with record_function("generate_graph"):
            graph_dict = self._generate_graph(data_dict, geometry_only=True)

        with record_function("obtain wigner"):
            folded_inverse = getattr(self, "_portable_geometry", None) is not None
            edge_distance_embedding, edge_envelope, wigner, wigner_inv = (
                self._compute_geometry(
                    graph_dict["edge_distance_vec"],
                    graph_dict["edge_distance"],
                    folded_inverse,
                    graph_dict.get("edge_valid"),
                )
            )
            coefficient_index = (
                self.coefficient_index if self.mmax != self.lmax else None
            )
            wigner, wigner_inv = self.backend.prepare_wigner(
                wigner,
                wigner_inv,
                self.mappingReduced,
                coefficient_index,
            )

        ###############################################################
        # Initialize node embeddings
        ###############################################################

        # Init per node representations using an atomic number based embedding
        with record_function("atom embedding"):
            x_message = torch.zeros(
                data_dict["atomic_numbers"].shape[0],
                self.sph_feature_size,
                self.sphere_channels,
                device=data_dict["pos"].device,
                dtype=data_dict["pos"].dtype,
            )
            x_message[:, 0, :] = self.sphere_embedding(data_dict["atomic_numbers"])

        sys_node_embedding = csd_mixed_emb[data_dict["batch"]]
        x_message[:, 0, :] = x_message[:, 0, :] + sys_node_embedding

        ###
        # Hook to allow MOLE
        ###
        self.set_MOLE_sizes(
            nsystems=csd_mixed_emb.shape[0],
            batch_full=data_dict["batch_full"],
            edge_index=graph_dict["edge_index"],
        )
        self.log_MOLE_stats()

        # Retrieve precomputed all-to-all context (needed for edge embedding
        # and message passing layers)
        gp_ctx: GPContext | None = data_dict.get("gp_ctx", None)

        # edge degree embedding
        with record_function("edge embedding"):
            if not folded_inverse and "edge_valid" in graph_dict:
                edge_envelope = torch.where(
                    graph_dict["edge_valid"].unsqueeze(-1), edge_envelope, 0
                )
            source_indices, target_indices = data_dict["atomic_numbers_full"][
                graph_dict["edge_index"]
            ].unbind(0)
            source_embedding = self.source_embedding(source_indices)
            target_embedding = self.target_embedding(target_indices)
            x_edge = torch.cat(
                (edge_distance_embedding, source_embedding, target_embedding),
                dim=1,
            )

            # Pre-fuse envelope into wigner_inv
            wigner_inv_envelope = wigner_inv
            if not folded_inverse:
                if wigner_inv.ndim == 3:
                    edge_envelope = edge_envelope.unsqueeze(-1)
                wigner_inv_envelope = wigner_inv * edge_envelope

            x_message = self.edge_degree_embedding(
                x_message,
                x_edge,
                data_dict["scatter_target"],
                wigner_inv_envelope,
            )

        ###############################################################
        # Update spherical node embeddings
        ###############################################################

        message_edges = graph_dict["edge_index"]
        message_target = data_dict["scatter_target"]
        if (
            message_edges.device.type == "xpu"
            and self.otf_graph
            and not self.training
            and not gp_utils.initialized()
            and getattr(self.backend, "supports_residual_scatter", False)
        ):
            from fairchem.core.models.uma.nn.wigner_topology import (
                _POLICY,
                prepare_topology,
            )

            policy = _POLICY.get()
            if policy is not None and policy[0] == "shared":
                from fairchem.core.models.uma.nn.portable_wigner import (
                    _compiled_wigner_enabled,
                )

                if _compiled_wigner_enabled(self.sphere_channels, x_message, wigner):
                    message_edges = prepare_topology(message_edges, x_message.shape[0])
                    # Inductor can recreate the row view with a different
                    # version counter even when it shares the same storage.
                    # Carry the same [2, E] tensor into both opaque operators
                    # and select row 1 inside scatter, including its adjoint.
                    message_target = (
                        message_edges
                        if torch.compiler.is_compiling()
                        else message_edges[1]
                    )

        # Get edge embeddings for each layer
        # General backend: raw x_edge (rad_func computed inside SO2_Convolution)
        # Fast backends: precomputed radials
        unified_radial = getattr(self, "_unified_radial_mlp", None)
        group_size = getattr(self, "radial_layer_group_size", None) or self.num_layers
        for i in range(self.num_layers):
            if unified_radial is None:
                layer_radial = x_edge
            else:
                if i % group_size == 0:
                    with record_function("layer_radial_emb"):
                        radial_group = self.backend.get_layer_radial_emb(
                            x_edge,
                            self,
                            edge_distance=graph_dict["edge_distance"],
                            distance_features=edge_distance_embedding,
                            source_indices=source_indices,
                            target_indices=target_indices,
                            source_embedding=self.source_embedding.weight,
                            target_embedding=self.target_embedding.weight,
                            first_layer=i,
                            end_layer=min(i + group_size, self.num_layers),
                        )
                layer_radial = radial_group[i % group_size]
            with record_function(f"message passing {i}"):
                x_message = self.blocks[i](
                    x_message,
                    layer_radial,
                    message_edges,
                    wigner,
                    wigner_inv_envelope,
                    total_atoms_across_gp_ranks=data_dict["atomic_numbers_full"].shape[
                        0
                    ],
                    sys_node_embedding=sys_node_embedding,
                    scatter_target=message_target,
                    gp_ctx=gp_ctx,
                )
                # balance any channels requested
                x_message = self.balance_channels(
                    x_message,
                    charge=data_dict["charge"],
                    spin=data_dict["spin"],
                    natoms=data_dict["natoms"],
                    batch=data_dict["batch"],
                )

        # Final layer norm
        x_message = self.norm(x_message)
        out = {
            "node_embedding": x_message,
            "batch": data_dict["batch"],
        }
        if "edge_strain" in graph_dict:
            out["edge_strain"] = graph_dict["edge_strain"]
        return out

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.jit.ignore
    def no_weight_decay(self) -> set:
        no_wd_list = []
        named_parameters_list = [name for name, _ in self.named_parameters()]
        for module_name, module in self.named_modules():
            if isinstance(
                module,
                (
                    torch.nn.Linear,
                    SO3_Linear,
                    torch.nn.LayerNorm,
                    EquivariantLayerNormArray,
                    EquivariantLayerNormArraySphericalHarmonics,
                    EquivariantRMSNormArraySphericalHarmonics,
                    EquivariantRMSNormArraySphericalHarmonicsV2,
                ),
            ):
                for parameter_name, _ in module.named_parameters():
                    if (
                        isinstance(module, (torch.nn.Linear, SO3_Linear))
                        and "weight" in parameter_name
                    ):
                        continue
                    global_parameter_name = module_name + "." + parameter_name
                    assert global_parameter_name in named_parameters_list
                    no_wd_list.append(global_parameter_name)

        return set(no_wd_list)

    @classmethod
    def build_inference_settings(cls, settings: InferenceSettings) -> dict:
        """Build backbone config overrides from inference settings."""
        overrides = {}

        # Always disable PBC wrapping for inference
        overrides["always_use_pbc"] = False

        if settings.activation_checkpointing is not None:
            overrides["activation_checkpointing"] = settings.activation_checkpointing
        if settings.activation_checkpoint_chunk_size is not None:
            overrides["activation_checkpoint_chunk_size"] = (
                settings.activation_checkpoint_chunk_size
            )
        if settings.edge_chunk_size is not None:
            overrides["edge_chunk_size"] = settings.edge_chunk_size
        if settings.external_graph_gen is not None:
            overrides["otf_graph"] = not settings.external_graph_gen
        if settings.internal_graph_gen_version is not None:
            overrides["radius_pbc_version"] = settings.internal_graph_gen_version
        if settings.use_quaternion_wigner is not None:
            overrides["use_quaternion_wigner"] = settings.use_quaternion_wigner
        if settings.hessian_vmap is not None:
            overrides["hessian_vmap"] = settings.hessian_vmap
        if settings.execution_mode is not None:
            overrides["execution_mode"] = settings.execution_mode
        for name in (
            "neighbor_skin",
            "neighbor_cache_entries",
            "neighbor_cache_max_bytes",
            "compact_angular_weights",
            "radial_layer_group_size",
            "graph_search_method",
            "graph_edge_order",
            "hessian_chunk_size",
            "requested_properties",
        ):
            if hasattr(settings, name):
                overrides[name] = getattr(settings, name)

        return overrides

    def get_default_untrained_tasks(
        self,
        checkpoint_tasks: dict[str, Task],
        inference_settings: InferenceSettings,
    ) -> list[Task]:
        """
        Return default untrained tasks for eSCNMDBackbone.

        For this backbone, we add stress tasks for all energy datasets
        that don't already have stress (either trained or explicitly requested).
        Stress can be computed via autograd from energy predictions.

        Returns empty list if the model uses direct forces, since autograd-based
        stress computation requires energy-conserving force computation.
        """
        # Direct force models can't compute stress via autograd
        if self.regress_config.direct_forces:
            return []

        tasks = []

        # Find datasets with energy but no stress
        energy_datasets = set()
        stress_datasets = set()
        energy_task_by_dataset = {}

        for task in checkpoint_tasks.values():
            if task.property == "energy":
                for dataset in task.datasets:
                    energy_datasets.add(dataset)
                    energy_task_by_dataset[dataset] = task
            elif task.property == "stress":
                stress_datasets.update(task.datasets)

        # Also exclude datasets already in predict_untrained_stress
        stress_datasets.update(inference_settings.predict_untrained_stress)

        # Create stress tasks for missing datasets
        missing_stress_datasets = energy_datasets - stress_datasets

        for dataset in missing_stress_datasets:
            energy_task = energy_task_by_dataset[dataset]
            # Infer task name prefix from energy task naming convention
            task_prefix = "" if energy_task.name == "energy" else f"{dataset}_"
            tasks.append(
                Task(
                    name=f"{task_prefix}stress",
                    level="system",
                    property="stress",
                    out_spec=OutputSpec(
                        dim=[1, 9], dtype=inference_settings.base_precision_dtype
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

        return tasks

    def validate_tasks(self, dataset_to_tasks: dict[str, list]) -> None:
        """
        Validate that task datasets are compatible with this backbone.
        """
        if self.use_dataset_embedding:
            assert set(dataset_to_tasks.keys()).issubset(
                set(self.dataset_mapping.keys())
            ), "Datasets in tasks is not a strict subset of datasets in backbone."

    def prepare_for_inference(self, data: AtomicData, settings: InferenceSettings):
        """
        Prepare model for inference. Called once on first prediction.
        """
        self._inference_settings = settings
        self.backend.validate(self.lmax, self.mmax, settings)
        self.backend.prepare_model_for_inference(self)
        return self

    def on_predict_check(self, data: AtomicData) -> None:
        """
        Called before each prediction.
        """

    def validate_atoms_data(self, atoms: Atoms, task_name: str) -> None:
        """
        UMA-specific validation: handle charge/spin for OMOL task.

        Uses the shared validation logic from the api.inference module.
        """
        validate_uma_atoms_data(atoms, task_name)


class MLP_EFS_Head(nn.Module, HeadInterface):
    """MLP head for predicting energy, forces, and stress using autograd derivatives.

    This head computes forces and stress by taking gradients of the energy with respect to
    atomic positions and cell displacement.
    """

    def __init__(
        self,
        backbone: eSCNMDBackbone,
        reduce: str = "sum",
        prefix: str | None = None,
        wrap_property: bool = True,
    ) -> None:
        super().__init__()

        self.reduce = reduce
        self.prefix = prefix
        self.wrap_property = wrap_property

        self.sphere_channels = backbone.sphere_channels
        self.hidden_channels = backbone.hidden_channels
        self.energy_block = nn.Sequential(
            nn.Linear(self.sphere_channels, self.hidden_channels, bias=True),
            nn.SiLU(),
            nn.Linear(self.hidden_channels, self.hidden_channels, bias=True),
            nn.SiLU(),
            nn.Linear(self.hidden_channels, 1, bias=True),
        )

        backbone.energy_block = None
        backbone.force_block = None
        self.regress_config = backbone.regress_config
        self.requested_properties = getattr(backbone, "requested_properties", None)

    @supports_graph_retention
    @conditional_grad(torch.enable_grad())
    def forward(
        self,
        data: AtomicData,
        emb: dict[str, torch.Tensor],
        *,
        retain_graph: bool = False,
    ) -> dict[str, torch.Tensor]:
        requested = resolve_requested_properties(
            self.regress_config,
            data.get("_requested_properties", self.requested_properties),
        )
        curvature = requested.intersection({"hessian", "hessian_vector_product"})
        if curvature and self.regress_config.direct_forces:
            raise ValueError("Hessian and HVP require energy-derived forces")
        if (
            "stress" in requested
            and self.regress_config.direct_forces
            and not self.regress_config.direct_stress
        ):
            raise ValueError("Energy-derived stress requires a conservative backbone")
        if "hessian" in requested and data["natoms"].numel() != 1:
            raise ValueError(
                "Hessian computation requires exactly 1 system in batch, "
                f"found {data['natoms'].numel()}"
            )
        outputs = {}

        def emit(name, value):
            key = f"{self.prefix}_{name}" if self.prefix else name
            outputs[key] = {name: value} if self.wrap_property else value

        if "embeddings" in requested and not gp_utils.initialized():
            embeddings = emb["node_embedding"].detach()
            # Keep the historical unprefixed embedding key.
            outputs["embeddings"] = (
                {"embeddings": embeddings} if self.wrap_property else embeddings
            )
        if requested <= {"embeddings"}:
            return outputs

        # Use shared energy computation from parent class
        energy, energy_part = compute_energy(
            emb,
            self.energy_block,
            data["batch"],
            len(data["natoms"]),
            natoms=data["natoms"],
            reduce=self.reduce,
        )

        if "energy" in requested:
            emit("energy", energy)

        # Determine if we need create_graph for higher-order derivatives
        # Hessian computation requires second derivatives, so we need create_graph=True
        create_graph = self.training or bool(curvature)

        if "stress" in requested and not self.regress_config.direct_stress:
            forces, stress = compute_forces_and_stress(
                energy_part,
                data["pos"],
                data["cell"],
                batch=data["batch_full"],  # use batch_full to work with GP reduction
                training=create_graph,
                retain_graph=retain_graph,
                edge_strain=emb.get("edge_strain"),
            )
            emit("stress", stress)
        elif (
            "forces" in requested or curvature
        ) and not self.regress_config.direct_forces:
            forces = compute_forces(
                energy_part,
                data["pos"],
                training=create_graph,
                retain_graph=retain_graph,
            )
        else:
            forces = None

        if "forces" in requested and forces is not None:
            emit("forces", forces)
        if "hessian_vector_product" in requested:
            if "hessian_vector" not in data:
                raise ValueError("HVP requires data['hessian_vector']")
            vector = data["hessian_vector"]
            if vector.numel() != data["pos"].numel():
                raise ValueError("Prediction HVP requires one vector with 3N elements")
            hvp = compute_hessian_vector_product(
                forces,
                data["pos"],
                vector.reshape_as(data["pos"]),
                training=self.training,
                retain_graph=retain_graph or self.training or "hessian" in requested,
            )
            emit("hessian_vector_product", hvp)
        if "hessian" in requested:
            hessian = compute_hessian(
                forces,
                data["pos"],
                vmap=self.regress_config.hessian_vmap,
                training=self.training,
                chunk_size=self.regress_config.hessian_chunk_size,
                retain_graph=retain_graph,
            )
            emit("hessian", hessian)

        return outputs


# Deprecate this head in favor of MLP_EFS_Head with a regress_config.forces=False and regress_config.stress=False.
class MLP_Energy_Head(MLP_EFS_Head):
    """MLP head for predicting energy."""

    def __init__(
        self,
        backbone: eSCNMDBackbone,
        reduce: str = "sum",
        prefix: str | None = None,
        wrap_property: bool = False,
    ) -> None:
        super().__init__(backbone, reduce, prefix, wrap_property)
        assert (
            backbone.regress_config.forces is False
            and backbone.regress_config.stress is False
        ) or (
            backbone.regress_config.direct_forces is True
            or backbone.regress_config.direct_stress is True
        ), (
            "regress_forces and regress_stress must be False or direct_forces must be True to use an MLP_Energy_Head. "
            "Use an MLP_EFS_Head if you want to predict gradient forces and stress."
        )


class Linear_Energy_Head(nn.Module, HeadInterface):
    def __init__(self, backbone: eSCNMDBackbone, reduce: str = "sum") -> None:
        super().__init__()
        self.reduce = reduce
        self.energy_block = nn.Linear(backbone.sphere_channels, 1, bias=True)

    def forward(
        self, data_dict: AtomicData, emb: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        energy, _ = compute_energy(
            emb,
            self.energy_block,
            data_dict["batch"],
            len(data_dict["natoms"]),
            natoms=data_dict["natoms"],
            reduce=self.reduce,
        )
        return {"energy": energy}


class Linear_Force_Head(nn.Module, HeadInterface):
    def __init__(self, backbone: eSCNMDBackbone) -> None:
        super().__init__()
        self.linear = SO3_Linear(backbone.sphere_channels, 1, lmax=1)

    def forward(self, data_dict: AtomicData, emb: dict[str, torch.Tensor]):
        # SO3_Linear with lmax=1 requires both L=0 and L=1 as input
        l0_l1_embedding = get_l_component_range(emb["node_embedding"], l_min=0, l_max=1)
        forces_output = self.linear(l0_l1_embedding)

        # Extract L=1 (vector) component from the output
        forces = get_l_component_range(forces_output, l_min=1, l_max=1)
        forces = forces.view(-1, 3).contiguous()

        if gp_utils.initialized():
            forces = gp_utils.gather_from_model_parallel_region(
                forces, data_dict["atomic_numbers_full"].shape[0]
            )
            # A2A spatial partitions are non-consecutive, so the
            # gathered forces are in partition-concatenated order
            # (NOT global index order). Reorder to match positions.
            if gp_utils.get_gp_config().mode == "all_to_all":
                gp_ctx = data_dict["gp_ctx"]
                ra = gp_ctx.rank_assignments
                ws = gp_utils.get_gp_world_size()
                perm = torch.cat(
                    [(ra == r).nonzero(as_tuple=True)[0] for r in range(ws)]
                )
                forces_ordered = torch.empty_like(forces)
                forces_ordered[perm] = forces
                forces = forces_ordered

        return {"forces": forces}


def compose_tensor(
    trace: torch.Tensor,
    l2_symmetric: torch.Tensor,
) -> torch.Tensor:
    """Re-compose a tensor from its decomposition

    Args:
        trace: a tensor with scalar part of the decomposition of r2 tensors in the batch
        l2_symmetric: tensor with the symmetric/traceless part of decomposition

    Returns:
        tensor: rank 2 tensor
    """

    if trace.shape[1] != 1:
        raise ValueError("batch of traces must be shape (batch size, 1)")

    if l2_symmetric.shape[1] != 5:
        raise ValueError("batch of l2_symmetric tensors must be shape (batch size, 5)")

    if trace.shape[0] != l2_symmetric.shape[0]:
        raise ValueError(
            "Shape mismatch between trace and l2_symmetric parts. The first dimension is the batch dimension"
        )

    batch_size = trace.shape[0]
    # Direct stress heads reduce in FP64. Preserve that precision through the
    # Cartesian reconstruction instead of copying into the default FP32 dtype.
    dtype = torch.promote_types(trace.dtype, l2_symmetric.dtype)
    decomposed_preds = torch.zeros(
        batch_size, irreps_sum(2), device=trace.device, dtype=dtype
    )  # rank 2
    decomposed_preds[:, : irreps_sum(0)] = trace
    decomposed_preds[:, irreps_sum(1) : irreps_sum(2)] = l2_symmetric

    r2_tensor = torch.einsum(
        "ba, cb->ca",
        cg_change_mat(2, device=trace.device, dtype=dtype),
        decomposed_preds,
    )
    return r2_tensor


class MLP_Stress_Head(nn.Module, HeadInterface):
    """MLP head for predicting the stress tensor.

    Predicts the isotropic (L=0) and anisotropic (L=2) parts of the stress tensor
    separately to ensure symmetry, then recomposes back to the full stress tensor.
    """

    def __init__(self, backbone: eSCNMDBackbone, reduce: str = "mean") -> None:
        super().__init__()
        self.reduce = reduce
        assert reduce in ["sum", "mean"]
        self.sphere_channels = backbone.sphere_channels
        self.hidden_channels = backbone.hidden_channels
        self.scalar_block = nn.Sequential(
            nn.Linear(self.sphere_channels, self.hidden_channels, bias=True),
            nn.SiLU(),
            nn.Linear(self.hidden_channels, self.hidden_channels, bias=True),
            nn.SiLU(),
            nn.Linear(self.hidden_channels, 1, bias=True),
        )

        self.l2_linear = SO3_Linear(backbone.sphere_channels, 1, lmax=2)

    def forward(
        self, data_dict: AtomicData, emb: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        num_systems = len(data_dict["natoms"])
        batch = data_dict["batch"]

        # Compute isotropic (L=0) part of stress using MLP on scalar embedding
        scalar_embedding = get_l_component_range(
            emb["node_embedding"], l_min=0, l_max=0
        ).squeeze(1)
        node_scalar = self.scalar_block(scalar_embedding).view(-1)
        iso_stress, _ = reduce_node_to_system(node_scalar, batch, num_systems)

        if self.reduce == "mean":
            iso_stress = iso_stress / data_dict["natoms"]

        # Compute anisotropic (L=2) part of stress using SO3_Linear
        l0l1l2_embedding = get_l_component_range(
            emb["node_embedding"], l_min=0, l_max=2
        )
        l2_output = self.l2_linear(l0l1l2_embedding)

        node_l2 = (
            get_l_component_range(l2_output, l_min=2, l_max=2).view(-1, 5).contiguous()
        )
        aniso_stress, _ = reduce_node_to_system(node_l2, batch, num_systems)

        if self.reduce == "mean":
            aniso_stress = aniso_stress / data_dict["natoms"].unsqueeze(1)

        # Recompose the full stress tensor from isotropic and anisotropic parts
        stress = compose_tensor(iso_stress.unsqueeze(1), aniso_stress)

        return {"stress": stress}
