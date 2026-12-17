"""DINOv3's iBOT masks across ranks.

Each rank draws its masks from the generator the trainer seeds per data-parallel rank. Seeded
alike, or indexed by the GPU without the node, ranks would draw the same masks: at one crop per
rank, the same ratio and the same blocks on each of them.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.utils.data as data

import algorithms.dinov3_ssl as dinov3_ssl
import models.dinov3_vit3d  # noqa: F401  (registers the encoder)
from data.base import BaseDataset
from data.registry import DataRegistry
from distributed.parallel_dims import ParallelDims
from engine.config import TrainerConfig
from engine.run import build_trainer
from utils.config import ComponentConfig, RunConfig

STEPS = 3
PATCHES = 4**3  # a 16-voxel global view at patch 4


class _Volumes(data.Dataset):
    def __len__(self) -> int:
        return 8

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        generator = torch.Generator().manual_seed(index)
        return {"img": torch.rand(1, 1, 32, 32, 32, generator=generator)}


class _VolumeDataset(BaseDataset):
    def build_dataset(self) -> data.Dataset:
        return _Volumes()


def _masks_drawn_in_training(rank: int, world_size: int, output_dir: str) -> tuple[int, np.ndarray]:
    """This rank's data-parallel index and the masks its steps drew, (steps, views, patches)."""
    DataRegistry.register("volumes")(_VolumeDataset)
    config = RunConfig(
        experiment_name="masks",
        model=ComponentConfig(
            name="dinov3_vit3d",
            kwargs=dict(img_size=16, patch_size=4, in_chans=1, embed_dim=48, depth=1, num_heads=2,
                        pos_embed_rope_dtype="fp32"),
        ),
        algorithm=ComponentConfig(
            name="dinov3",
            kwargs=dict(input_axes="lcxyz", total_steps=100, global_crop_size=16,
                        local_crop_size=8, n_local_crops=2, head_n_prototypes=64,
                        head_hidden_dim=32, head_bottleneck_dim=16, warmup_teacher_temp_steps=10),
        ),
        data=ComponentConfig(name="volumes"),
        # One crop per rank, so one masked view per rank: its ratio is a single draw.
        trainer=TrainerConfig(max_steps=STEPS, batch_size=1, lr=1e-3, log_every=1000, seed=0,
                              measure_mfu=False),
        # Two nodes of two GPUs: the data-parallel index has to count the node as well.
        parallelism=ParallelDims(dp_replicate=2, dp_shard=2),
    )
    drawn: list[np.ndarray] = []
    block_mask = dinov3_ssl.block_mask

    def recording(*args: Any, **kwargs: Any) -> torch.Tensor:
        masks = block_mask(*args, **kwargs)
        drawn.append(masks.numpy().copy())
        return masks

    dinov3_ssl.block_mask = recording
    mesh = config.parallelism.build_mesh("cpu")
    build_trainer(config, Path(output_dir), mesh=mesh).train()
    return config.parallelism.dp_rank(mesh), np.stack(drawn)


@pytest.mark.cpu_dist
def test_every_rank_draws_its_own_masks(run_distributed):
    """Two nodes of two GPUs, one crop per rank. The four ranks hold four data-parallel indices,
    draw masks that differ from each other's, in their ratio and not only in their blocks, and
    draw the same ones again in a second run."""
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        first = run_distributed(_masks_drawn_in_training, world_size=4, args=(tmp,), timeout=180.0)
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        again = run_distributed(_masks_drawn_in_training, world_size=4, args=(tmp,), timeout=180.0)

    assert sorted(index for index, _ in first) == [0, 1, 2, 3]
    masks = [drawn for _, drawn in first]
    assert all(drawn.shape == (STEPS, 2, PATCHES) for drawn in masks)
    for a in range(4):
        for b in range(a + 1, 4):
            assert not np.array_equal(masks[a], masks[b]), f"ranks {a} and {b} drew the same masks"
    masked = np.stack([drawn.sum(axis=(1, 2)) for drawn in masks])  # (ranks, steps), in patches
    assert all(len(set(step)) > 1 for step in masked.T.tolist()), "one ratio on every rank"
    for rank in range(4):
        np.testing.assert_array_equal(masks[rank], again[rank][1])
