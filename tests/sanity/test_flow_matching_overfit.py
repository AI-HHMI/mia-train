"""Training and sampling agree end to end: a model trained on two images samples those two."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.utils.data as data

from algorithms.flow_matching import FlowMatching
from data.base import BaseDataset
from engine.config import TrainerConfig
from engine.trainer import Trainer
from models.dinov3_vit import DinoVisionTransformer


def _two_images() -> torch.Tensor:
    """(2, 16, 16): bright left half, and bright top half."""
    images = torch.full((2, 16, 16), 0.1)
    images[0, :, :8] = 0.9
    images[1, :8, :] = 0.9
    return images


class _TwoImages(data.Dataset):
    def __len__(self) -> int:
        return 64

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"img": _two_images()[index % 2].reshape(1, 1, 16, 16)}


class _TwoImageDataset(BaseDataset):
    @property
    def sample_axes(self) -> str | None:
        return "lcxy"

    def build_dataset(self) -> data.Dataset:
        return _TwoImages()


@pytest.mark.slow
def test_a_model_trained_on_two_images_samples_those_two(tmp_path: Path):
    torch.manual_seed(0)
    encoder = DinoVisionTransformer(
        img_size=16, patch_size=4, in_chans=1, embed_dim=64, depth=3, num_heads=4,
        pos_embed_rope_dtype="fp32",
    )
    dataset = _TwoImageDataset()
    algorithm = FlowMatching(encoder, dataset, ema_decay=0.98)
    Trainer(
        algorithm=algorithm,
        train_dataset=dataset,
        config=TrainerConfig(max_steps=1500, batch_size=32, lr=1e-3, log_every=500, seed=0),
        output_dir=tmp_path,
    ).train()

    algorithm.eval()
    noise = algorithm.initial_noise(32, torch.Generator().manual_seed(0))
    samples = algorithm.sample(noise, steps=50)[:, 0]

    # Root mean squared distance of every sample to each of the two images.
    distance = (samples[:, None] - _two_images()[None]).pow(2).mean(dim=(2, 3)).sqrt()
    nearest = distance.min(dim=1)
    assert nearest.values.max().item() < 0.1, f"a sample is neither image: {nearest.values}"
    assert set(nearest.indices.tolist()) == {0, 1}, "both images should come up in 32 samples"
