from __future__ import annotations

from typing import cast

import pytest
import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.parallel import ColwiseParallel, ParallelStyle, RowwiseParallel

from algorithms.base import BaseAlgorithm
from distributed.parallel_dims import ParallelDims
from distributed.parallelize import parallelize_algorithm, parallelize_model
from models.base import BaseModel


class _ToyModel(BaseModel):
    def __init__(self) -> None:
        super().__init__()
        self.w1 = nn.Linear(8, 16)
        self.w2 = nn.Linear(16, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.w1(x))

    def flops(self, input_shape: tuple[int, ...]) -> int:
        return 0

    def tensor_parallel_plan(self) -> dict[str, ParallelStyle]:
        return {"w1": ColwiseParallel(), "w2": RowwiseParallel()}


class _MethodEntryModel(BaseModel):
    """Used through `encode` rather than `forward`, the way MAE drives a ViT3D."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 8)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x)

    def flops(self, input_shape: tuple[int, ...]) -> int:
        return 0

    def extra_forward_methods(self) -> tuple[str, ...]:
        return ("encode",)


class _NoPlanModel(BaseModel):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

    def flops(self, input_shape: tuple[int, ...]) -> int:
        return 0


def _has_grad_after_forward_backward(model: nn.Module, param_name: str) -> bool:
    x = torch.randn(2, 8)
    loss = model(x).sum()
    loss.backward()
    return dict(model.named_parameters())[param_name].grad is not None


def _ddp_worker(rank: int, world_size: int) -> bool:
    dims = ParallelDims(dp_replicate=world_size)
    mesh = dims.build_mesh("cpu")
    model = _ToyModel()
    parallelize_model(model, mesh, dims)
    return _has_grad_after_forward_backward(model, "w1.weight")


def _fsdp_worker(rank: int, world_size: int) -> bool:
    dims = ParallelDims(dp_shard=world_size)
    mesh = dims.build_mesh("cpu")
    model = _ToyModel()
    parallelize_model(model, mesh, dims)
    ok = _has_grad_after_forward_backward(model, "w1.weight")
    return ok and isinstance(model.w1.weight, DTensor)


def _hsdp_worker(rank: int, world_size: int) -> bool:
    dims = ParallelDims(dp_replicate=2, dp_shard=2)
    mesh = dims.build_mesh("cpu")
    model = _ToyModel()
    parallelize_model(model, mesh, dims)
    return _has_grad_after_forward_backward(model, "w1.weight")


def _tp_plus_fsdp_worker(rank: int, world_size: int) -> bool:
    dims = ParallelDims(dp_shard=2, tp=2)
    mesh = dims.build_mesh("cpu")
    model = _ToyModel()
    parallelize_model(model, mesh, dims)
    return _has_grad_after_forward_backward(model, "w1.weight")


def _declared_forward_method_worker(rank: int, world_size: int) -> bool:
    dims = ParallelDims(dp_shard=world_size)
    mesh = dims.build_mesh("cpu")
    model = _MethodEntryModel()
    parallelize_model(model, mesh, dims)
    assert isinstance(model.proj.weight, DTensor)  # sharded before anything is called
    model.encode(torch.randn(2, 8)).sum().backward()  # never goes through forward()
    return model.proj.weight.grad is not None


def _replicate_rejects_method_entry_worker(rank: int, world_size: int) -> bool:
    dims = ParallelDims(dp_replicate=world_size)
    mesh = dims.build_mesh("cpu")
    try:
        parallelize_model(_MethodEntryModel(), mesh, dims)
    except ValueError as error:
        return "dp_replicate" in str(error)
    return False


def _tp_without_plan_raises_worker(rank: int, world_size: int) -> bool:
    dims = ParallelDims(tp=world_size)
    mesh = dims.build_mesh("cpu")
    model = _NoPlanModel()
    try:
        parallelize_model(model, mesh, dims)
    except ValueError:
        return True
    return False


@pytest.mark.cpu_dist
def test_ddp_replicates_and_produces_gradients(run_distributed):
    assert all(run_distributed(_ddp_worker, world_size=2))


@pytest.mark.cpu_dist
def test_fsdp_shards_parameters(run_distributed):
    assert all(run_distributed(_fsdp_worker, world_size=2))


@pytest.mark.cpu_dist
def test_hsdp_shards_and_replicates(run_distributed):
    assert all(run_distributed(_hsdp_worker, world_size=4))


@pytest.mark.cpu_dist
def test_tp_plus_fsdp_composes(run_distributed):
    assert all(run_distributed(_tp_plus_fsdp_worker, world_size=4))


@pytest.mark.cpu_dist
def test_fsdp_wraps_the_forward_methods_a_model_declares(run_distributed):
    # FSDP2 all-gathers around `forward` only. A model an algorithm calls into by another name
    # would otherwise still hold sharded DTensors, and the op would reject the plain input.
    assert all(run_distributed(_declared_forward_method_worker, world_size=2))


@pytest.mark.cpu_dist
def test_replicate_rejects_a_model_used_outside_forward(run_distributed):
    # `replicate` syncs gradients from forward hooks, so it cannot cover such calls; failing
    # loudly beats silently averaging nothing.
    assert all(run_distributed(_replicate_rejects_method_entry_worker, world_size=2))


@pytest.mark.cpu_dist
def test_tp_without_plan_raises(run_distributed):
    assert all(run_distributed(_tp_without_plan_raises_worker, world_size=2))



class _ReadsLayers(BaseAlgorithm):
    """Reads its model's intermediate layers, as a UNETR head does, and owns a head of its own."""

    def __init__(self, model: BaseModel) -> None:
        super().__init__(model, None)
        self.head = nn.Linear(32, 1)

    def training_step(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        model = cast(BaseModel, self.model)  # `nn.Module` attribute lookups are untyped
        layers, _ = model.layer_patch_features(batch["img"], [0, 2, 3])
        return {"loss": torch.stack([self.head(layer).pow(2).mean() for layer in layers]).sum()}

    def validation_step(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self.training_step(batch)


def _vit_layer_features_worker(rank: int, world_size: int) -> tuple[bool, bool]:
    """A ViT3D sharded inside an algorithm, read through `layer_patch_features`."""
    import copy

    from models.vit import ViT3D

    torch.manual_seed(0)
    model = ViT3D(
        img_size=(16, 16, 16), patch_size=(8, 8, 8), in_channels=1,
        embed_dim=32, depth=4, num_heads=4,
    )
    algorithm = _ReadsLayers(model)
    batch = {"img": torch.randn(2, 1, 16, 16, 16)}
    expected = float(copy.deepcopy(algorithm).training_step(batch)["loss"])

    dims = ParallelDims(dp_shard=world_size)
    parallelize_algorithm(algorithm, dims.build_mesh("cpu"), dims)
    assert isinstance(model.norm.weight, DTensor)  # sharded before anything is called
    loss = algorithm(batch)["loss"]
    same = abs(float(loss) - expected) < 1e-5
    loss.backward()
    trained = all(
        dict(model.named_parameters())[name].grad is not None
        for name in ("patch_embed.weight", "blocks.0.attn.qkv.weight", "norm.weight")
    )
    return same, trained


@pytest.mark.cpu_dist
def test_a_sharded_vit_gives_the_layer_features_an_unsharded_one_gives(run_distributed):
    # Inside an algorithm the model is a nested FSDP unit, which frees its gathered weights
    # whenever one of its entry points returns. `layer_patch_features` runs the blocks and the
    # final norm itself, so it must hold the weights until it is done.
    results = run_distributed(_vit_layer_features_worker, world_size=2)
    assert all(same and trained for same, trained in results)


def _muvit2_semantic_seg_worker(rank: int, world_size: int) -> tuple[bool, bool]:
    """A two-level muvit2 encoder sharded inside `semantic_seg`, read by its UNETR head."""
    import copy

    from algorithms.semantic_seg import SemanticSegmentation
    from models.muvit2 import MuViT2Encoder3D

    torch.manual_seed(0)
    model = MuViT2Encoder3D(
        voxel_sizes=[[1.0] * 3, [4.0] * 3], rotary_lambda_min=2.0, rotary_lambda_max=512.0,
        patch_size=8, in_chans=1, embed_dim=64, depth=4, num_heads=2,
    )
    algorithm = SemanticSegmentation(
        model, input_axes="lczyx", num_classes=3, decoder="unetr", decoder_widths=(3, 4, 6),
        decoder_zero_init_output=False,
    )
    batch = {
        "img": torch.rand(2, 2, 1, 48, 48, 48),
        "label": torch.randint(0, 3, (2, 2, 48, 48, 48)),
    }
    expected = float(copy.deepcopy(algorithm).training_step(batch)["loss"])

    dims = ParallelDims(dp_shard=world_size)
    parallelize_algorithm(algorithm, dims.build_mesh("cpu"), dims)
    assert isinstance(model.patch_embed[0].weight, DTensor)  # sharded before anything is called
    loss = algorithm(batch)["loss"]
    same = abs(float(loss) - expected) < 1e-5
    loss.backward()
    parameters = dict(model.named_parameters())
    trained = all(
        parameters[name].grad is not None
        for name in (
            "patch_embed.0.weight", "level_embed.mlp.0.weight", "blocks.0.attn.to_q.weight",
            "blocks.0.attn.rope.inv_freqs.0",
        )
    )
    return same, trained


@pytest.mark.cpu_dist
def test_a_sharded_muvit2_gives_semantic_seg_the_loss_an_unsharded_one_gives(run_distributed):
    # `encode` is muvit2's one entry point: the heads' `layer_patch_features` only slices its
    # result. Every block holds the same rotary module, whose frequencies must train once.
    results = run_distributed(_muvit2_semantic_seg_worker, world_size=2)
    assert all(same and trained for same, trained in results)


def _muvit2_mae_worker(rank: int, world_size: int) -> tuple[bool, bool]:
    """`muvit2_mae` with its encoder sharded inside it: the masked step of an unsharded copy."""
    import copy

    from algorithms.muvit2_mae import MuViT2MAE
    from models.muvit2 import MuViT2Encoder3D

    torch.manual_seed(0)
    model = MuViT2Encoder3D(
        voxel_sizes=[[1.0] * 3, [4.0] * 3], rotary_lambda_min=2.0, rotary_lambda_max=512.0,
        patch_size=8, in_chans=1, embed_dim=64, depth=2, num_heads=2,
    )
    algorithm = MuViT2MAE(
        model, input_axes="lczyx", decoder_embed_dim=64, decoder_depth=1, decoder_num_heads=2
    )
    batch = {"img": torch.rand(2, 2, 1, 32, 32, 32)}
    torch.manual_seed(1)                                    # the masks are drawn inside the step
    expected = float(copy.deepcopy(algorithm).training_step(batch)["loss"])

    dims = ParallelDims(dp_shard=world_size)
    parallelize_algorithm(algorithm, dims.build_mesh("cpu"), dims)
    assert isinstance(model.patch_embed[0].weight, DTensor)  # sharded before anything is called
    torch.manual_seed(1)
    loss = algorithm(batch)["loss"]
    same = abs(float(loss) - expected) < 1e-5
    loss.backward()
    parameters = dict(algorithm.named_parameters())
    trained = all(
        parameters[name].grad is not None
        for name in (
            "model.patch_embed.0.weight", "model.blocks.0.attn.to_q.weight",
            "model.blocks.0.attn.rope.inv_freqs.0", "mask_token", "decoder_head.weight",
        )
    )
    return same, trained


@pytest.mark.cpu_dist
def test_a_sharded_muvit2_gives_muvit2_mae_the_loss_an_unsharded_one_gives(run_distributed):
    # The step reaches the encoder's weights through `encode` alone, with the visible tokens'
    # indices; the patches, their coordinates and the voxel sizes need none.
    results = run_distributed(_muvit2_mae_worker, world_size=2)
    assert all(same and trained for same, trained in results)
