"""Unit tests for how `engine.run` wires a run together from its config."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.utils.data as data

from algorithms.base import BaseAlgorithm
from algorithms.registry import AlgorithmRegistry
from data.augment import blur, spatial_dims
from data.base import BaseDataset
from data.registry import DataRegistry
from distributed.parallel_dims import ParallelDims
from engine.config import AugmentConfig, TrainerConfig
from engine.run import build_trainer
from models.base import BaseModel
from models.registry import ModelRegistry
from utils.config import ComponentConfig, RunConfig


class _Model(BaseModel):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def flops(self, input_shape: tuple[int, ...]) -> int:
        return 0


class _Algorithm(BaseAlgorithm):
    def training_step(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"loss": self.model(batch).pow(2).mean()}

    def validation_step(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"loss": self.model(batch).pow(2).mean()}


class _Data(BaseDataset):
    """Declares the layout its `axes` kwarg names, as miao's `output_axes` does."""

    def __init__(self, axes: str | None = None) -> None:
        super().__init__()
        self._axes = axes

    @property
    def sample_axes(self) -> str | None:
        return self._axes

    def build_dataset(self) -> data.Dataset:
        return data.TensorDataset(torch.zeros(8, 4))


def _build(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, train_axes: Any, val_axes: Any):
    # Through `monkeypatch.setitem`, not `register`, which has no inverse: tests that sweep the
    # whole registry would trip over entries left behind.
    monkeypatch.setitem(ModelRegistry._registry, "_run_probe_model", _Model)
    monkeypatch.setitem(AlgorithmRegistry._registry, "_run_probe_algorithm", _Algorithm)
    monkeypatch.setitem(DataRegistry._registry, "_run_probe_data", _Data)
    config = RunConfig(
        experiment_name="run_probe",
        model=ComponentConfig(name="_run_probe_model"),
        algorithm=ComponentConfig(name="_run_probe_algorithm"),
        data=ComponentConfig(name="_run_probe_data", kwargs={"axes": train_axes}),
        val_data=ComponentConfig(name="_run_probe_data", kwargs={"axes": val_axes}),
        trainer=TrainerConfig(max_steps=1, batch_size=2, measure_mfu=False),
        parallelism=ParallelDims(),
    )
    return build_trainer(config, tmp_path)


@pytest.mark.unit
@pytest.mark.parametrize("val_axes", ["lczyx", "lcyxz", "lxyz"])
def test_val_data_laid_out_unlike_the_training_data_is_refused(tmp_path, monkeypatch, val_axes):
    """The algorithm takes `[data]`'s layout and reads validation batches in it too, so a
    `[val_data]` in z, y, x -- as mia-evals' task YAMLs are -- would be validated transposed, the
    superposition depth gate and the inflated stem acting along x, with no error."""
    with pytest.raises(ValueError, match=r"\[val_data\] gives samples as"):
        _build(tmp_path, monkeypatch, "lcxyz", val_axes)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("train_axes", "val_axes"), [("lcxyz", "lcxyz"), ("lcxyz", None), (None, "lczyx")]
)
def test_val_data_in_the_same_or_an_undeclared_layout_builds(
    tmp_path, monkeypatch, train_axes, val_axes
):
    """A dataset that declares no layout makes no promise to check against."""
    trainer = _build(tmp_path, monkeypatch, train_axes, val_axes)
    assert trainer.val_loader is not None


class _VolumeSamples(data.Dataset):
    """Four fixed "lcxyz" volumes under the key augmentation reads."""

    def __init__(self) -> None:
        self.images = torch.rand(4, 1, 1, 8, 8, 8, generator=torch.Generator().manual_seed(0))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"img": self.images[index]}


class _Volumes(BaseDataset):
    @property
    def sample_axes(self) -> str | None:
        return "lcxyz"

    def build_dataset(self) -> data.Dataset:
        return _VolumeSamples()


class _Recorder(BaseAlgorithm):
    """Keeps every image it is handed, by the kind of step that received it."""

    def __init__(self, model: nn.Module, dataset: BaseDataset | None = None) -> None:
        super().__init__(model, dataset)
        self.seen: dict[str, list[torch.Tensor]] = {"train": [], "val": []}

    def _step(self, batch: dict[str, torch.Tensor], kind: str) -> dict[str, torch.Tensor]:
        self.seen[kind].append(batch["img"].clone())
        return {"loss": self.model(batch["img"].flatten(1)[:, :4]).pow(2).mean()}

    def training_step(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self._step(batch, "train")

    def validation_step(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self._step(batch, "val")


@pytest.mark.unit
@pytest.mark.parametrize(("section", "filtered"), [("augment", "train"), ("val_augment", "val")])
def test_an_augmentation_section_reaches_its_own_dataset_alone(
    tmp_path, monkeypatch, section, filtered
):
    """`[augment]` filters the training batches and `[val_augment]` the validation batches.

    Through a training step and a validation pass rather than by inspecting the trainer, since the
    device's half is applied inside those loops: each must see its own section and not the other's.
    """
    monkeypatch.setitem(ModelRegistry._registry, "_run_probe_model", _Model)
    monkeypatch.setitem(AlgorithmRegistry._registry, "_run_probe_recorder", _Recorder)
    monkeypatch.setitem(DataRegistry._registry, "_run_probe_volumes", _Volumes)
    config = RunConfig(
        experiment_name="run_probe",
        model=ComponentConfig(name="_run_probe_model"),
        algorithm=ComponentConfig(name="_run_probe_recorder"),
        data=ComponentConfig(name="_run_probe_volumes"),
        val_data=ComponentConfig(name="_run_probe_volumes"),
        trainer=TrainerConfig(max_steps=1, batch_size=2, measure_mfu=False, log_every=1000),
        parallelism=ParallelDims(),
        **{section: AugmentConfig(blur_sigma=1.0)},
    )
    trainer = build_trainer(config, tmp_path)
    trainer.train()
    trainer.validate()

    images = _VolumeSamples().images
    versions = {True: blur(images, spatial_dims("lcxyz"), 1.0), False: images}

    def all_among(batches: list[torch.Tensor], candidates: torch.Tensor) -> bool:
        return all(
            any(torch.allclose(image, candidate, atol=1e-6) for candidate in candidates)
            for image in torch.cat(batches)
        )

    seen = trainer.algorithm.seen
    assert len(seen["train"]) == 1 and len(seen["val"]) == 2
    assert all_among(seen["train"], versions[filtered == "train"])
    assert all_among(seen["val"], versions[filtered == "val"])
