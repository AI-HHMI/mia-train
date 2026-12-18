"""`src/sample.py`: from a flow-matching run directory to OME-Zarr samples."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.utils.data as data
import zarr

import sample
from algorithms.flow_matching import FlowMatching
from data.base import BaseDataset
from engine.config import TrainerConfig
from engine.trainer import Trainer
from models.dinov3_vit3d import DinoVisionTransformer3D

MODEL: dict[str, Any] = dict(img_size=16, patch_size=8, in_chans=1, embed_dim=96, depth=2,
                             num_heads=4, pos_embed_rope_dtype="fp32")
ALGORITHM: dict[str, Any] = dict(ema_decay=0.9)
CPU = torch.device("cpu")


class _Volumes(data.Dataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        generator = torch.Generator().manual_seed(index)
        return {"img": torch.rand(1, 1, 16, 16, 16, generator=generator)}


class _VolumeDataset(BaseDataset):
    def build_dataset(self) -> data.Dataset:
        return _Volumes()


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A run directory as training leaves it: a checkpoint at step 2 and the resolved settings."""
    path = tmp_path_factory.mktemp("run")
    torch.manual_seed(0)
    algorithm = FlowMatching(DinoVisionTransformer3D(**MODEL), input_axes="lcxyz", **ALGORITHM)
    Trainer(
        algorithm=algorithm,
        train_dataset=_VolumeDataset(),
        config=TrainerConfig(max_steps=2, batch_size=2, lr=1e-2, log_every=1000, seed=0,
                             checkpoint_every=2),
        output_dir=path,
    ).train()
    resolved = {
        "model": {"name": "dinov3_vit3d", "kwargs": MODEL},
        "algorithm": {"name": "flow_matching", "kwargs": ALGORITHM},
        "data": {"name": "miao_volumes",
                 "kwargs": {"output_axes": "lcxyz", "resolutions": [[8.0, 8.0, 8.0]]}},
    }
    (path / "resolved_config.json").write_text(json.dumps(resolved), encoding="utf-8")
    return path


def _stored(path: Path) -> np.ndarray:
    return np.asarray(zarr.open_group(str(path), mode="r")["s0"][:])


@pytest.mark.unit
def test_samples_are_written_as_ome_zarr_with_their_provenance(run_dir, tmp_path):
    paths = sample.generate(run_dir, tmp_path, num_samples=3, batch_size=2, steps=2, seed=5,
                            device=CPU)
    assert [path.name for path in paths] == [f"sample_5_{index:04d}.zarr" for index in range(3)]

    for index, path in enumerate(paths):
        group = zarr.open_group(str(path), mode="r")
        array = group["s0"]
        assert array.shape == (16, 16, 16) and array.dtype == np.uint8
        attrs = dict(group.attrs)
        assert attrs["kind"] == "sample" and attrs["run"] == run_dir.name
        assert (attrs["step"], attrs["weights"]) == (2, "ema")
        assert (attrs["seed"], attrs["index"]) == (5, index)
        assert (attrs["steps"], attrs["network_passes"]) == (2, 3)
        assert attrs["noise_seed"] == sample.noise_seed(5, index)
        level = attrs["ome"]["multiscales"][0]
        assert [axis["name"] for axis in level["axes"]] == ["x", "y", "z"]
        assert level["datasets"][0]["coordinateTransformations"][0]["scale"] == [8.0, 8.0, 8.0]


@pytest.mark.unit
def test_a_sample_depends_on_its_seed_and_index_not_on_the_batch(run_dir, tmp_path):
    together = sample.generate(run_dir, tmp_path / "a", num_samples=3, batch_size=3, steps=2,
                               seed=5, device=CPU)
    again = sample.generate(run_dir, tmp_path / "b", num_samples=3, batch_size=3, steps=2,
                            seed=5, device=CPU)
    alone = sample.generate(run_dir, tmp_path / "c", num_samples=2, batch_size=1, steps=2,
                            seed=5, device=CPU)
    other = sample.generate(run_dir, tmp_path / "d", num_samples=1, batch_size=1, steps=2,
                            seed=6, device=CPU)

    for first, second in zip(together, again, strict=True):
        assert np.array_equal(_stored(first), _stored(second))
    # Batched with others or alone: the same volume, up to rounding at a gray-level boundary.
    for index in range(2):
        difference = _stored(together[index]).astype(int) - _stored(alone[index]).astype(int)
        assert np.abs(difference).max() <= 1
    assert not np.array_equal(_stored(together[0]), _stored(together[1]))
    assert not np.array_equal(_stored(together[0]), _stored(other[0]))


@pytest.mark.unit
def test_the_trained_weights_can_be_sampled_instead_of_their_average(run_dir, tmp_path):
    average = sample.generate(run_dir, tmp_path / "ema", num_samples=1, steps=2, device=CPU)
    trained = sample.generate(run_dir, tmp_path / "online", num_samples=1, steps=2,
                              weights="online", device=CPU)
    assert not np.array_equal(_stored(average[0]), _stored(trained[0]))
    assert zarr.open_group(str(trained[0]), mode="r").attrs["weights"] == "online"


@pytest.mark.unit
def test_the_command_line_reaches_generate(run_dir, tmp_path):
    sample.main([str(run_dir), "--out", str(tmp_path), "--num-samples", "1", "--steps", "1",
                 "--seed", "3", "--step", "2"])
    assert (tmp_path / "sample_3_0000.zarr").is_dir()


@pytest.mark.unit
def test_a_run_without_a_sampler_is_refused(run_dir, tmp_path, monkeypatch):
    resolved = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    resolved["algorithm"]["name"] = "simmim"
    monkeypatch.setattr(sample, "load_algorithm", lambda *args: (torch.nn.Identity(), 2, resolved))
    with pytest.raises(SystemExit, match="no sampler"):
        sample.generate(run_dir, tmp_path, device=CPU)


@pytest.mark.unit
def test_every_sample_has_its_own_noise_seed():
    seeds = {sample.noise_seed(seed, index) for seed in range(4) for index in range(100)}
    assert len(seeds) == 400
    with pytest.raises(ValueError, match="sample index"):
        sample.noise_seed(0, sample.SAMPLES_PER_SEED)


@pytest.mark.unit
def test_geometry_comes_from_the_data_the_run_trained_on():
    def resolved(**kwargs: Any) -> dict[str, Any]:
        return {"data": {"kwargs": kwargs}}

    assert sample.geometry(resolved(output_axes="lczyx", resolutions=[[40, 4, 4]])) == (
        "zyx", [40.0, 4.0, 4.0]
    )
    # Trained at each volume's own resolution: no single voxel size to give.
    assert sample.geometry(resolved(output_axes="lcxy", resolutions=None)) == ("xy", [1.0, 1.0])
