"""Exercise nonzero global ranks, including one-way empty peer messages."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from fairchem.core.common import distutils, gp_utils
from fairchem.core.common.data_parallel import BalancedBatchSampler
from fairchem.core.common.parallelism.graph_parallel_a2a import _safe_all_to_all
from fairchem.core.datasets.base_dataset import BaseDataset
from fairchem.core.models.uma.escn_md import balance_channels_batched
from fairchem.core.modules.loss import DDPMTLoss, MSELoss


def _subgroup_worker(rank, rendezvous):
    timeout = timedelta(seconds=35)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timeout
    )
    try:
        group = dist.new_group([2, 3], backend="gloo", timeout=timeout)
        if rank in (2, 3):
            assert distutils.all_reduce(float(rank), group=group, average=True) == 2.5
            assert [
                int(t) for t in distutils.all_gather(torch.tensor(rank), group=group)
            ] == [2, 3]
            objects = distutils.gather_objects(rank, group=group)
            assert objects == ([2, 3] if rank == 2 else None)
            chunks = (
                [torch.tensor([20]), torch.tensor([21])]
                if rank == 2
                else [torch.empty(0, dtype=torch.long), torch.tensor([31])]
            )
            received = [
                torch.empty(n, dtype=torch.long)
                for n in ((1, 0) if rank == 2 else (1, 1))
            ]
            _safe_all_to_all(received, chunks, group)
            assert [t.tolist() for t in received] == (
                [[20], []] if rank == 2 else [[21], [31]]
            )
        for mode in ("sum", "mean", "per_valid_structure"):
            pred = torch.tensor([float("nan") if rank == 1 else 1.0])
            with pytest.raises(RuntimeError, match="Nonfinite"):
                DDPMTLoss(MSELoss(), reduction=mode)(
                    pred,
                    torch.zeros_like(pred),
                    torch.tensor([True]),
                    torch.tensor([1]),
                )
        gp_utils.setup_graph_parallel_groups(2, "gloo")
        try:
            # Each rank's two values lose a small summand if the local sum or
            # the collective is narrowed to FP32. Check the adjoint as well:
            # each local atom influences the correction on both ranks.
            local = gp_utils.get_gp_rank()
            values = torch.tensor([[1e8, 1.0], [-1e8, 5.0]])[local].requires_grad_()
            weights = torch.tensor([[1.0, 2.0], [5.0, 8.0]])[local]
            balanced = balance_channels_batched(
                values[:, None, None],
                torch.tensor([0]),
                torch.tensor([4]),
                torch.zeros(2, dtype=torch.long),
                0,
                1,
            ).flatten()
            torch.testing.assert_close(balanced, (values.double() - 1.5).float())
            (gradient,) = torch.autograd.grad((balanced * weights).sum(), values)
            torch.testing.assert_close(gradient, weights - 4.0)

            dataset = BaseDataset({})
            dataset.num_samples = 1
            dataset._metadata = {"natoms": np.array([3])}
            sampler = BalancedBatchSampler(
                dataset,
                batch_size=1,
                rank=gp_utils.get_dp_rank(),
                num_replicas=gp_utils.get_dp_world_size(),
                device="cpu",
                seed=0,
                shuffle=False,
            )
            # Each DP replica legitimately receives sample 0; each GP partner
            # must agree with its own replica even with the padding duplicate.
            assert [x.tolist() for x in sampler] == [[0]]
        finally:
            gp_utils.cleanup_gp()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_nonzero_subgroup_reductions_and_one_way_exchange(tmp_path):
    mp.spawn(
        _subgroup_worker,
        ((tmp_path / "store").as_uri(),),
        nprocs=4,
        join=True,
    )
