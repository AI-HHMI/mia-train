"""Flow matching under FSDP: the loss falls, the moving average is sharded and follows the trained
weights, and every rank draws its own noise."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch
import torch.utils.data as data

from algorithms.flow_matching import FlowMatching
from data.base import BaseDataset
from distributed.parallel_dims import ParallelDims
from engine.config import TrainerConfig
from engine.trainer import Trainer
from models.base import BaseModel
from models.dinov3_vit3d import DinoVisionTransformer3D
from models.vit import ViT3D

DECAY = 0.5


class _Volumes(data.Dataset):
    """Volumes in [0, 1], one level and one channel each: axis order "lcxyz"."""

    def __init__(self, n: int = 16) -> None:
        generator = torch.Generator().manual_seed(0)
        self._items = [torch.rand(1, 1, 16, 16, 16, generator=generator) for _ in range(n)]

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"img": self._items[index]}


class _VolumeDataset(BaseDataset):
    @property
    def sample_axes(self) -> str | None:
        return "lcxyz"

    def build_dataset(self) -> data.Dataset:
        return _Volumes()


def _encoder(kind: str) -> BaseModel:
    if kind == "vit3d":
        return ViT3D(img_size=(16, 16, 16), patch_size=(8, 8, 8), in_channels=1, embed_dim=32,
                     depth=2, num_heads=4)
    return DinoVisionTransformer3D(img_size=16, patch_size=8, in_chans=1, embed_dim=48, depth=2,
                                   num_heads=2, n_storage_tokens=2, pos_embed_rope_dtype="fp32")


def _build(output_dir: str, world_size: int, max_steps: int, kind: str) -> Trainer:
    dataset = _VolumeDataset()
    # input_axes deliberately omitted: it comes from the dataset.
    algorithm = FlowMatching(_encoder(kind), dataset, ema_decay=DECAY)
    dims = ParallelDims(dp_shard=world_size)
    return Trainer(
        algorithm=algorithm,
        train_dataset=dataset,
        config=TrainerConfig(max_steps=max_steps, batch_size=2, lr=1e-3, log_every=1000, seed=0),
        output_dir=Path(output_dir),
        dims=dims,
        mesh=dims.build_mesh("cpu"),
    )


def _fixed_noise_error(trainer: Trainer, batch: dict[str, torch.Tensor]) -> float:
    """The validation error of one batch: the same noise at every call, so two calls compare."""
    trainer.algorithm.eval()
    with torch.no_grad():
        error = trainer.algorithm.validation_step(batch)["mse"].item()
    trainer.algorithm.train()
    return error


def _error_falls(rank: int, world_size: int, output_dir: str, kind: str) -> tuple[float, float]:
    trainer = _build(output_dir, world_size, 30, kind)
    batch = next(iter(trainer.train_loader))
    before = _fixed_noise_error(trainer, batch)
    trainer.train()
    return before, _fixed_noise_error(trainer, batch)


def _unsharded_parameter_names(rank: int, world_size: int, output_dir: str) -> list[str]:
    from torch.distributed.tensor import DTensor

    trainer = _build(output_dir, world_size, 1, "dinov3")
    return [
        name
        for name, param in trainer.algorithm.named_parameters()
        if not isinstance(param, DTensor)
    ]


def _average_error_after_one_step(rank: int, world_size: int, output_dir: str) -> float:
    """Largest deviation of the average from `DECAY * before + (1 - DECAY) * trained`."""
    trainer = _build(output_dir, world_size, 1, "dinov3")
    algorithm = trainer.algorithm
    assert isinstance(algorithm, FlowMatching)

    def whole(parameters: list[torch.Tensor]) -> list[torch.Tensor]:
        return [p.full_tensor().detach().clone() for p in parameters]  # type: ignore[attr-defined]

    before = whole(list(algorithm.ema.parameters()))
    trainer.train()
    trained = whole([*algorithm.model.parameters(), *algorithm.head.parameters()])
    average = whole(list(algorithm.ema.parameters()))
    return max(
        (now - (DECAY * old + (1 - DECAY) * new)).abs().max().item()
        for now, old, new in zip(average, before, trained, strict=True)
    )


def _first_noise_levels(rank: int, world_size: int, output_dir: str) -> list[float]:
    trainer = _build(output_dir, world_size, 1, "dinov3")
    algorithm = trainer.algorithm
    assert isinstance(algorithm, FlowMatching)
    return algorithm._noise_levels(4, torch.device("cpu")).tolist()


@pytest.mark.cpu_dist
@pytest.mark.parametrize("kind", ["dinov3", "vit3d"])
def test_the_denoising_error_falls_under_fsdp(run_distributed, kind):
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        results = run_distributed(_error_falls, world_size=2, args=(tmp, kind))
    for before, after in results:
        assert after < before


@pytest.mark.cpu_dist
def test_the_average_is_sharded_along_with_the_rest(run_distributed):
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        results = run_distributed(_unsharded_parameter_names, world_size=2, args=(tmp,))
    assert results == [[], []]


@pytest.mark.cpu_dist
def test_the_sharded_average_follows_the_trained_weights(run_distributed):
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        results = run_distributed(_average_error_after_one_step, world_size=2, args=(tmp,))
    assert max(results) < 1e-6


@pytest.mark.cpu_dist
def test_every_rank_draws_its_own_noise(run_distributed):
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        first, second = run_distributed(_first_noise_levels, world_size=2, args=(tmp,))
    assert first != second
